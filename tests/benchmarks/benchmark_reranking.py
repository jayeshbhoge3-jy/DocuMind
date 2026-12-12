"""Phase 5 Dual Benchmark: 505-doc Infra Latency/Memory + 60-Query Multi-Graded Relevance Eval.

Runs against isolated `documind_test` and live ChromaDB 0.5.23 (zero dev DB changes,
zero paid OpenAI API calls). Explicitly separates offline FakeReranker infrastructure metrics
from real ONNX Cross-Encoder (Xenova/ms-marco-MiniLM-L-6-v2) relevance metrics.
Usage: python -m tests.benchmarks.benchmark_reranking --docs 505 --real-model
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import statistics
import time
import tracemalloc
from datetime import UTC, datetime
from uuid import UUID, uuid4

from alembic import command
from alembic.config import Config
from sqlalchemy import text
from tests.benchmarks.data.rerank_eval_corpus import EvalQuerySpec, build_eval_corpus
from tests.integration.conftest import _get_test_db_url, _recreate_test_database

from documind.core.settings import get_settings
from documind.domain.fakes import FakeReranker
from documind.domain.ports import Passage, VectorItem
from documind.ingestion.embedder import build_embedder, make_embedding_model_id
from documind.retrieval.lexical import BM25LexicalIndex
from documind.retrieval.reranker import FastEmbedReranker
from documind.retrieval.rrf import reciprocal_rank_fusion
from documind.retrieval.vector_store import ChromaVectorStore, make_collection_name
from documind.services.retrieval_service import RetrievalService
from documind.storage.database import close_db, get_session_factory, init_db
from documind.storage.models import ChunkModel, DocumentModel, UserModel, WorkspaceModel


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * pct)))
    return round(ordered[idx], 2)


def _get_process_rss_mb() -> float | None:
    """Read current process RSS in MB portably on Windows or Linux without extra deps."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.kernel32.K32GetProcessMemoryInfo(
            handle, ctypes.byref(counters), counters.cb
        ):
            return round(counters.WorkingSetSize / (1024 * 1024), 2)
        return None
    proc_status = "/proc/self/status"
    if os.path.exists(proc_status):
        with open(proc_status, encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return round(kb / 1024.0, 2)
    return None


def _recall_at_k(ranked_keys: list[str], judgments: dict[str, int], k: int) -> float:
    relevant = {key for key, grade in judgments.items() if grade > 0}
    if not relevant:
        return 0.0
    hits = sum(1 for key in ranked_keys[:k] if key in relevant)
    return hits / len(relevant)


def _reciprocal_rank(ranked_keys: list[str], judgments: dict[str, int]) -> float:
    for rank, key in enumerate(ranked_keys, start=1):
        if judgments.get(key, 0) > 0:
            return 1.0 / rank
    return 0.0


def _ndcg_at_k(ranked_keys: list[str], judgments: dict[str, int], k: int) -> float:
    ideal_grades = sorted((g for g in judgments.values() if g > 0), reverse=True)[:k]
    idcg = sum(((2**g) - 1) / math.log2(rank + 1) for rank, g in enumerate(ideal_grades, start=1))
    if idcg == 0.0:
        return 0.0
    dcg = 0.0
    for rank, key in enumerate(ranked_keys[:k], start=1):
        g = judgments.get(key, 0)
        if g > 0:
            dcg += ((2**g) - 1) / math.log2(rank + 1)
    return dcg / idcg


async def _run_infra_benchmark(
    *,
    num_docs: int,
    run_real_model: bool,
    model_name: str,
) -> dict[str, object]:
    """Mode A: 505-doc latency, memory, and deleted-doc isolation benchmark."""
    from documind.retrieval.hybrid import HybridRetriever

    settings = get_settings().model_copy(
        update={
            "embedding_provider": "fake",
            "embedding_model": "text-embedding-3-small",
            "embedding_model_version": "v1",
            "embedding_dim": 64,
        }
    )
    embedder = build_embedder(settings)
    model_id = make_embedding_model_id("fake", settings.embedding_model, "v1")
    vector_store = ChromaVectorStore(base_url=settings.chroma_base_url, timeout_seconds=30.0)
    factory = get_session_factory()

    ws_id = uuid4()
    collection_name = make_collection_name(ws_id, model_id=model_id, dim=settings.embedding_dim)
    tracemalloc.start()

    try:
        queries: list[str] = []
        deleted_queries: list[tuple[str, UUID]] = []
        chunks_to_embed: list[ChunkModel] = []

        async with factory() as s:
            user = UserModel(email=f"p5infra_{uuid4().hex[:6]}@example.com", password_hash="h")
            s.add(user)
            await s.flush()
            ws = WorkspaceModel(
                id=ws_id,
                owner_id=user.id,
                name="Phase5Infra505WS",
                active_embedding_model=model_id,
                active_embedding_version="v1",
                active_embedding_dim=settings.embedding_dim,
                index_version=1,
            )
            s.add(ws)
            await s.flush()

            deleted_count = 5
            chunker_ver = f"rc-{settings.chunk_size}-{settings.chunk_overlap}-v1"
            docs_batch: list[tuple[DocumentModel, int, bool]] = []
            for doc_idx in range(num_docs + deleted_count):
                is_deleted = doc_idx >= num_docs
                doc_id = uuid4()
                doc = DocumentModel(
                    id=doc_id,
                    workspace_id=ws_id,
                    uploader_id=user.id,
                    filename=f"doc_{doc_idx:04d}.pdf",
                    kind="pdf",
                    size_bytes=2048,
                    sha256=hashlib.sha256(f"p5infra-{doc_idx}".encode()).hexdigest(),
                    storage_key=f"workspaces/{ws_id}/{doc_id}/original",
                    status="deleting" if is_deleted else "indexed",
                    deleted_at=datetime.now(UTC) if is_deleted else None,
                )
                s.add(doc)
                docs_batch.append((doc, doc_idx, is_deleted))
            await s.flush()

            for doc, doc_idx, is_deleted in docs_batch:
                for part in range(2):
                    cid = uuid4()
                    if is_deleted and part == 0:
                        del_tok = f"DEL-P5-{doc_idx:04d}"
                        body = f"Confidential archived section {del_tok} awaiting cleanup."
                        deleted_queries.append((del_tok, doc.id))
                    elif doc_idx < 20 and part == 0:
                        q_text = (
                            f"What is the runbook limit for cluster incident "
                            f"code ERR-P5-{doc_idx:03d}?"
                        )
                        body = (
                            f"Runbook incident ERR-P5-{doc_idx:03d}: throttling limit on node "
                            f"partition {doc_idx} caps retries to 5 attempts with backoff."
                        )
                        queries.append(q_text)
                    else:
                        body = (
                            f"Operational baseline document {doc_idx}-{part} detailing backup "
                            "schedules, worker leases, quota monitoring, and retention rules."
                        )
                    ch = ChunkModel(
                        id=cid,
                        document_id=doc.id,
                        workspace_id=ws_id,
                        chunk_index=part,
                        content=body,
                        page=part + 1,
                        heading=f"Section {part + 1}",
                        token_count=len(body.split()),
                        content_hash=hashlib.sha256(body.encode()).hexdigest(),
                        chunker_version=chunker_ver,
                        embedding_model=model_id,
                        embedding_dim=settings.embedding_dim,
                    )
                    s.add(ch)
                    chunks_to_embed.append(ch)
            await s.commit()

        batch_size = 100
        for start in range(0, len(chunks_to_embed), batch_size):
            batch = chunks_to_embed[start : start + batch_size]
            vectors = await embedder.embed([c.content for c in batch])
            items = [
                VectorItem(
                    id=str(c.id),
                    embedding=vec,
                    metadata={"workspace_id": str(ws_id), "document_id": str(c.document_id)},
                )
                for c, vec in zip(batch, vectors, strict=True)
            ]
            await vector_store.upsert(
                str(ws_id),
                items,
                collection_name=collection_name,
                expected_dim=settings.embedding_dim,
                embedding_model=model_id,
            )

        lexical_index = BM25LexicalIndex(session_factory=factory)
        hybrid = HybridRetriever(
            session_factory=factory,
            embedder=embedder,
            vector_store=vector_store,
            lexical_index=lexical_index,
        )
        # Warm BM25 index outside timing loop
        _ = await lexical_index.search(str(ws_id), queries[0], top_k=30)

        fake_svc = RetrievalService(
            hybrid_retriever=hybrid,
            reranker=FakeReranker(),
            reranker_model_name="fake",
            rerank_in=30,
            context_k=8,
        )
        fake_total_ms: list[float] = []
        for q in queries:
            res = await fake_svc.retrieve_and_rerank(workspace_id=ws_id, query=q, rerank=True)
            fake_total_ms.append(res.latency_ms)

        result: dict[str, object] = {
            "num_active_docs": num_docs,
            "query_count": len(queries),
            "fake_reranker_total_p50_ms": _percentile(fake_total_ms, 0.50),
            "fake_reranker_total_p95_ms": _percentile(fake_total_ms, 0.95),
        }

        if run_real_model:
            real_reranker = FastEmbedReranker(
                model_name=model_name,
                batch_size=settings.reranker_batch_size,
                threads=settings.reranker_threads,
                max_concurrency=settings.reranker_max_concurrency,
                max_queued=settings.reranker_max_queued,
                timeout_seconds=15.0,
            )
            t_load = time.perf_counter()
            await (await real_reranker.start_preload())
            cold_load_ms = round((time.perf_counter() - t_load) * 1000.0, 2)
            assert real_reranker.state == "ready"

            real_svc = RetrievalService(
                hybrid_retriever=hybrid,
                reranker=real_reranker,
                reranker_model_name=model_name,
                rerank_in=30,
                context_k=8,
            )
            rerank_only_ms: list[float] = []
            real_total_ms: list[float] = []
            for q in queries:
                res = await real_svc.retrieve_and_rerank(workspace_id=ws_id, query=q, rerank=True)
                assert res.reranked is True
                rerank_only_ms.append(res.rerank_latency_ms)
                real_total_ms.append(res.latency_ms)

            deleted_leaks = 0
            for del_tok, del_doc_id in deleted_queries:
                del_res = await real_svc.retrieve_and_rerank(
                    workspace_id=ws_id, query=del_tok, rerank=True
                )
                for h in del_res.hits:
                    if h.chunk.document_id == del_doc_id:
                        deleted_leaks += 1

            await real_reranker.aclose()
            result.update(
                {
                    "real_model": model_name,
                    "real_cold_load_ms": cold_load_ms,
                    "real_rerank_only_p50_ms": _percentile(rerank_only_ms, 0.50),
                    "real_rerank_only_p95_ms": _percentile(rerank_only_ms, 0.95),
                    "real_total_p50_ms": _percentile(real_total_ms, 0.50),
                    "real_total_p95_ms": _percentile(real_total_ms, 0.95),
                    "deleted_doc_leaks": deleted_leaks,
                }
            )

        _cur, peak = tracemalloc.get_traced_memory()
        result["peak_traced_mb"] = round(peak / (1024 * 1024), 2)
        result["process_rss_mb"] = _get_process_rss_mb()
        return result
    finally:
        tracemalloc.stop()
        await vector_store.delete_collection(collection_name)
        await vector_store.aclose()


async def _run_relevance_eval(*, model_name: str) -> dict[str, object]:
    """Mode B: 60 answered + 15 OOD NL queries across separate Calibration and Evaluation splits.

    Uses BM25 + RRF first stage (explicitly avoiding FakeEmbedder random noise) against a graded
    corpus containing keyword-overlap hard negatives, comparing Before vs After real Cross-Encoder.
    """
    settings = get_settings()
    factory = get_session_factory()
    queries, graded_passages = build_eval_corpus()

    ws_id = uuid4()
    key_by_cid: dict[str, str] = {}
    text_by_key: dict[str, str] = {}

    async with factory() as s:
        user = UserModel(email=f"p5eval_{uuid4().hex[:6]}@example.com", password_hash="h")
        s.add(user)
        await s.flush()
        ws = WorkspaceModel(id=ws_id, owner_id=user.id, name="Phase5GradedEvalWS", index_version=1)
        s.add(ws)
        await s.flush()

        # Group passages into documents cleanly (1 doc per topic/chunk to preserve PG integrity)
        doc_records: list[tuple[DocumentModel, str, str, str]] = []
        for idx, gp in enumerate(graded_passages):
            doc_id = uuid4()
            doc = DocumentModel(
                id=doc_id,
                workspace_id=ws_id,
                uploader_id=user.id,
                filename=f"{gp.key}.pdf",
                kind="pdf",
                size_bytes=len(gp.text),
                sha256=hashlib.sha256(f"{gp.key}-{idx}".encode()).hexdigest(),
                storage_key=f"workspaces/{ws_id}/{doc_id}/original",
                status="indexed",
            )
            s.add(doc)
            doc_records.append((doc, gp.key, gp.title, gp.text))
        await s.flush()

        for doc, gkey, gtitle, gtext in doc_records:
            cid = uuid4()
            key_by_cid[str(cid)] = gkey
            text_by_key[gkey] = gtext
            s.add(
                ChunkModel(
                    id=cid,
                    document_id=doc.id,
                    workspace_id=ws_id,
                    chunk_index=0,
                    content=gtext,
                    page=1,
                    heading=gtitle,
                    token_count=len(gtext.split()),
                    content_hash=hashlib.sha256(gtext.encode()).hexdigest(),
                    chunker_version="rc-512-64-v1",
                    embedding_model="bm25-eval-only",
                    embedding_dim=0,
                )
            )
        await s.commit()

    lexical = BM25LexicalIndex(session_factory=factory)
    reranker = FastEmbedReranker(
        model_name=model_name,
        batch_size=settings.reranker_batch_size,
        threads=settings.reranker_threads,
        max_concurrency=settings.reranker_max_concurrency,
        max_queued=settings.reranker_max_queued,
        timeout_seconds=15.0,
    )
    await (await reranker.start_preload())
    assert reranker.state == "ready"

    async def _score_split(
        split_name: str, split_queries: list[EvalQuerySpec]
    ) -> dict[str, object]:
        answered = [q for q in split_queries if q.judgments]
        ood = [q for q in split_queries if not q.judgments]

        before_recall8: list[float] = []
        before_mrr: list[float] = []
        before_ndcg8: list[float] = []

        after_recall8: list[float] = []
        after_mrr: list[float] = []
        after_ndcg8: list[float] = []
        rerank_ms: list[float] = []

        raw_scores_by_grade: dict[str, list[float]] = {
            "grade_2": [],
            "grade_1": [],
            "grade_0": [],
            "ood_top1": [],
        }
        answered_top1_scores: list[float] = []
        ood_top1_scores: list[float] = []

        for q in answered:
            bm25_hits = await lexical.search(str(ws_id), q.query, top_k=30)
            # First-stage baseline uses RRF wrapper identically over single active branch
            fused_before = reciprocal_rank_fusion(bm25_hits, [], k=60, top_k=30)
            before_keys = [key_by_cid[str(h.chunk_id)] for h in fused_before]

            before_recall8.append(_recall_at_k(before_keys, q.judgments, 8))
            before_mrr.append(_reciprocal_rank(before_keys, q.judgments))
            before_ndcg8.append(_ndcg_at_k(before_keys, q.judgments, 8))

            passages = [
                Passage(
                    chunk_id=str(h.chunk_id),
                    text=text_by_key[key_by_cid[str(h.chunk_id)]],
                )
                for h in fused_before
            ]
            t0 = time.perf_counter()
            reranked = await reranker.rerank(q.query, passages, top_n=len(passages))
            rerank_ms.append((time.perf_counter() - t0) * 1000.0)

            after_keys = [key_by_cid[p.chunk_id] for p in reranked]
            after_recall8.append(_recall_at_k(after_keys, q.judgments, 8))
            after_mrr.append(_reciprocal_rank(after_keys, q.judgments))
            after_ndcg8.append(_ndcg_at_k(after_keys, q.judgments, 8))

            if reranked:
                answered_top1_scores.append(reranked[0].score)
            for p in reranked:
                k_name = key_by_cid[p.chunk_id]
                g = q.judgments.get(k_name, 0)
                raw_scores_by_grade[f"grade_{g}"].append(p.score)

        for q in ood:
            bm25_hits = await lexical.search(str(ws_id), q.query, top_k=30)
            fused = reciprocal_rank_fusion(bm25_hits, [], k=60, top_k=30)
            if not fused:
                ood_top1_scores.append(-99.0)
                continue
            passages = [
                Passage(
                    chunk_id=str(h.chunk_id),
                    text=text_by_key[key_by_cid[str(h.chunk_id)]],
                )
                for h in fused
            ]
            reranked = await reranker.rerank(q.query, passages, top_n=len(passages))
            if reranked:
                raw_scores_by_grade["ood_top1"].append(reranked[0].score)
                ood_top1_scores.append(reranked[0].score)

        def _summary(vals: list[float]) -> dict[str, float]:
            if not vals:
                return {}
            return {
                "count": len(vals),
                "min": round(min(vals), 4),
                "median": round(statistics.median(vals), 4),
                "max": round(max(vals), 4),
            }

        def _mean(xs: list[float]) -> float:
            return round(statistics.mean(xs), 4) if xs else 0.0

        b_r8, a_r8 = _mean(before_recall8), _mean(after_recall8)
        b_mrr, a_mrr = _mean(before_mrr), _mean(after_mrr)
        b_ndcg, a_ndcg = _mean(before_ndcg8), _mean(after_ndcg8)

        return {
            "split": split_name,
            "answered_queries": len(answered),
            "ood_queries": len(ood),
            "before_bm25_rrf": {"recall_at_8": b_r8, "mrr": b_mrr, "ndcg_at_8": b_ndcg},
            "after_cross_encoder": {"recall_at_8": a_r8, "mrr": a_mrr, "ndcg_at_8": a_ndcg},
            "delta": {
                "recall_at_8": round(a_r8 - b_r8, 4),
                "mrr": round(a_mrr - b_mrr, 4),
                "ndcg_at_8": round(a_ndcg - b_ndcg, 4),
            },
            "rerank_p50_ms": _percentile(rerank_ms, 0.50),
            "rerank_p95_ms": _percentile(rerank_ms, 0.95),
            "raw_logit_distributions": {
                k: _summary(v) for k, v in raw_scores_by_grade.items() if v
            },
            "answered_top1_scores": answered_top1_scores,
            "ood_top1_scores": ood_top1_scores,
        }

    try:
        cal_queries = [q for q in queries if q.split == "calibration"]
        eval_queries = [q for q in queries if q.split == "eval"]

        cal_report = await _score_split("calibration", cal_queries)
        eval_report = await _score_split("eval", eval_queries)

        # Tune candidate raw-logit threshold strictly on calibration split (never on eval split!)
        cal_pos: list[float] = cal_report.pop("answered_top1_scores")  # type: ignore[assignment]
        cal_ood: list[float] = cal_report.pop("ood_top1_scores")  # type: ignore[assignment]
        eval_pos: list[float] = eval_report.pop("answered_top1_scores")  # type: ignore[assignment]
        eval_ood: list[float] = eval_report.pop("ood_top1_scores")  # type: ignore[assignment]

        candidate_thresholds = [-4.0, -2.0, -1.0, 0.0, 1.0, 2.0]
        cal_sweep = []
        best_thresh = None
        best_score = -1.0
        for th in candidate_thresholds:
            tp_rate = sum(1 for s in cal_pos if s >= th) / len(cal_pos)
            tn_rate = sum(1 for s in cal_ood if s < th) / len(cal_ood)
            balanced_acc = (tp_rate + tn_rate) / 2.0
            cal_sweep.append(
                {
                    "threshold_raw_logit": th,
                    "cal_answered_pass_rate": round(tp_rate, 4),
                    "cal_ood_reject_rate": round(tn_rate, 4),
                    "balanced_accuracy": round(balanced_acc, 4),
                }
            )
            if balanced_acc > best_score:
                best_score = balanced_acc
                best_thresh = th

        assert best_thresh is not None
        eval_gate_result = {
            "selected_threshold_from_calibration": best_thresh,
            "eval_answered_pass_rate": round(
                sum(1 for s in eval_pos if s >= best_thresh) / len(eval_pos), 4
            ),
            "eval_ood_reject_rate": round(
                sum(1 for s in eval_ood if s < best_thresh) / len(eval_ood), 4
            ),
        }

        async with factory() as s:
            chunk_count = int(
                (
                    await s.execute(
                        text("SELECT count(*) FROM chunks WHERE workspace_id = :ws"),
                        {"ws": str(ws_id)},
                    )
                ).scalar_one()
            )

        return {
            "model": model_name,
            "first_stage_note": (
                "Evaluated with BM25+RRF first stage (top 30) to avoid FakeEmbedder random noise."
            ),
            "corpus_chunks": chunk_count,
            "calibration": cal_report,
            "calibration_threshold_sweep": cal_sweep,
            "frozen_eval": eval_report,
            "frozen_eval_selected_threshold": eval_gate_result,
        }
    finally:
        await reranker.aclose()


async def main_async(*, num_docs: int, run_real_model: bool) -> dict[str, object]:
    test_url = _get_test_db_url()
    db_name = test_url.rsplit("/", 1)[-1]
    assert db_name != "documind", "Benchmark must run against isolated test database"
    os.environ["DATABASE_URL"] = test_url
    get_settings.cache_clear()

    await _recreate_test_database(test_url, db_name)
    cfg = Config("alembic.ini")
    cfg.set_main_option("script_location", "migrations")
    cfg.set_main_option("sqlalchemy.url", test_url)
    cfg.attributes["sqlalchemy.url"] = test_url
    await asyncio.to_thread(command.upgrade, cfg, "head")

    await init_db(test_url)
    settings = get_settings()
    model_name = settings.reranker_model or "Xenova/ms-marco-MiniLM-L-6-v2"

    try:
        infra = await _run_infra_benchmark(
            num_docs=num_docs, run_real_model=run_real_model, model_name=model_name
        )
        relevance = await _run_relevance_eval(model_name=model_name) if run_real_model else None
        return {
            "mode_a_infra_505_docs": infra,
            "mode_b_graded_nl_relevance": relevance,
        }
    finally:
        await close_db()


def main() -> None:
    parser = argparse.ArgumentParser(description="DocuMind Phase 5 dual reranking benchmark")
    parser.add_argument("--docs", type=int, default=505)
    parser.add_argument("--real-model", action="store_true")
    args = parser.parse_args()
    summary = asyncio.run(main_async(num_docs=args.docs, run_real_model=args.real_model))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
