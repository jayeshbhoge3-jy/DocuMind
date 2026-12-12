"""PostgreSQL Conversation and Message repository (Phase 6 §4.1, §5)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal
from uuid import UUID, uuid4

from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.core.errors import LeaseLostError, NotFoundError
from documind.domain.models import (
    CitationDTO,
    ConversationMessageDTO,
    ConversationSummaryDTO,
    FeedbackDTO,
)
from documind.rag.prompts import MAX_HISTORY_BYTES, MAX_HISTORY_MESSAGES, truncate_utf8_bytes
from documind.storage.feedback_repository import FeedbackRepository
from documind.storage.models import ConversationModel, MembershipModel, MessageModel


def _deserialize_citations(raw: Any) -> list[CitationDTO]:
    if not isinstance(raw, list):
        return []
    result: list[CitationDTO] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        result.append(
            CitationDTO(
                citation_index=int(item["citation_index"]),
                chunk_id=UUID(str(item["chunk_id"])),
                document_id=UUID(str(item["document_id"])),
                filename=item.get("filename"),
                source_url=item.get("source_url"),
                page=item.get("page"),
                heading=item.get("heading"),
            )
        )
    return result


def _serialize_citations(citations: Sequence[CitationDTO]) -> list[dict[str, Any]]:
    return [
        {
            "citation_index": c.citation_index,
            "chunk_id": str(c.chunk_id),
            "document_id": str(c.document_id),
            "filename": c.filename,
            "source_url": c.source_url,
            "page": c.page,
            "heading": c.heading,
        }
        for c in citations
    ]


def _to_message_dto(
    row: MessageModel,
    *,
    feedback: FeedbackDTO | None = None,
) -> ConversationMessageDTO:
    role: Literal["user", "assistant"] = "user" if row.role == "user" else "assistant"
    return ConversationMessageDTO(
        id=row.id,
        conversation_id=row.conversation_id,
        seq=row.seq,
        role=role,
        content=row.content,
        citations=_deserialize_citations(row.citations),
        prompt_tokens=row.prompt_tokens,
        completion_tokens=row.completion_tokens,
        trace_id=row.trace_id,
        prompt_version=row.prompt_version,
        pipeline_version=row.pipeline_version,
        created_at=row.created_at,
        feedback=feedback,
    )


def _trim_history_dto_bytes(
    messages_asc: list[ConversationMessageDTO],
    *,
    max_history_bytes: int,
) -> list[ConversationMessageDTO]:
    if max_history_bytes <= 0 or not messages_asc:
        return []
    kept: list[ConversationMessageDTO] = []
    used_bytes = 0
    for msg in reversed(messages_asc):
        msg_bytes = len(msg.content.encode("utf-8"))
        if used_bytes + msg_bytes <= max_history_bytes:
            kept.append(msg)
            used_bytes += msg_bytes
        elif not kept:
            truncated = truncate_utf8_bytes(msg.content, max_history_bytes)
            if truncated:
                kept.append(
                    ConversationMessageDTO(
                        id=msg.id,
                        conversation_id=msg.conversation_id,
                        seq=msg.seq,
                        role=msg.role,
                        content=truncated,
                        citations=msg.citations,
                        prompt_tokens=msg.prompt_tokens,
                        completion_tokens=msg.completion_tokens,
                        prompt_version=msg.prompt_version,
                        pipeline_version=msg.pipeline_version,
                        created_at=msg.created_at,
                    )
                )
            break
        else:
            break
    kept.reverse()
    return kept


class ConversationRepository:
    """Atomic, tenant-scoped PostgreSQL persistence for conversations and ordered turns."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    @staticmethod
    async def _require_workspace_membership(
        session: AsyncSession,
        *,
        workspace_id: UUID,
        user_id: UUID,
    ) -> None:
        stmt = select(MembershipModel.user_id).where(
            MembershipModel.workspace_id == workspace_id,
            MembershipModel.user_id == user_id,
        )
        member = (await session.execute(stmt)).scalar_one_or_none()
        if member is None:
            raise NotFoundError("Workspace not found.")

    async def load_snapshot(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        conversation_id: UUID | None,
        max_history_messages: int = MAX_HISTORY_MESSAGES,
        max_history_bytes: int = MAX_HISTORY_BYTES,
    ) -> tuple[list[ConversationMessageDTO], int]:
        """Read committed conversation history snapshot without holding DB write locks."""
        async with self._session_factory() as session:
            await self._require_workspace_membership(
                session,
                workspace_id=workspace_id,
                user_id=user_id,
            )
            if conversation_id is None:
                return [], 0

            conv_stmt = select(ConversationModel.id).where(
                ConversationModel.id == conversation_id,
                ConversationModel.workspace_id == workspace_id,
                ConversationModel.user_id == user_id,
            )
            conv = (await session.execute(conv_stmt)).scalar_one_or_none()
            if conv is None:
                raise NotFoundError("Conversation not found.")

            max_seq_stmt = select(func.coalesce(func.max(MessageModel.seq), 0)).where(
                MessageModel.conversation_id == conversation_id
            )
            snapshot_max_seq = int((await session.execute(max_seq_stmt)).scalar_one())

            if max_history_messages <= 0:
                return [], snapshot_max_seq

            hist_stmt = (
                select(MessageModel)
                .where(MessageModel.conversation_id == conversation_id)
                .order_by(MessageModel.seq.desc())
                .limit(max_history_messages)
            )
            rows_desc = (await session.execute(hist_stmt)).scalars().all()
            dtos_asc = [_to_message_dto(row) for row in reversed(rows_desc)]
            return _trim_history_dto_bytes(
                dtos_asc, max_history_bytes=max_history_bytes
            ), snapshot_max_seq

    async def persist_turn(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        conversation_id: UUID | None,
        question: str,
        answer: str,
        citations: Sequence[CitationDTO],
        prompt_tokens: int | None,
        completion_tokens: int | None,
        prompt_version: str,
        pipeline_version: str,
        trace_id: str | None = None,
        title: str | None = None,
        http_claim_proof: tuple[
            UUID,
            UUID,
            int,
            Callable[[UUID, UUID], dict[str, Any]],
        ]
        | None = None,
    ) -> tuple[UUID, UUID, UUID, int]:
        """Atomically persist user + assistant messages (and optional HTTP claim completion).

        Acquires row lock ``SELECT ... FROM conversations ... FOR UPDATE`` to assign
        strictly monotonic ``(seq, seq+1)`` pairs and rolls back the entire transaction
        if HTTP claim ownership cannot be proven before commit.
        """
        user_msg_id = uuid4()
        assistant_msg_id = uuid4()

        async with self._session_factory() as session, session.begin():
            await self._require_workspace_membership(
                session,
                workspace_id=workspace_id,
                user_id=user_id,
            )

            if conversation_id is None:
                conv_id = uuid4()
                conv = ConversationModel(
                    id=conv_id,
                    workspace_id=workspace_id,
                    user_id=user_id,
                    title=(title or question.strip()[:80]) or "New chat",
                )
                session.add(conv)
                await session.flush()
                # Lock newly created row cleanly inside same transaction
                await session.execute(
                    select(ConversationModel.id)
                    .where(ConversationModel.id == conv_id)
                    .with_for_update()
                )
                current_max_seq = 0
            else:
                lock_stmt = (
                    select(ConversationModel)
                    .where(
                        ConversationModel.id == conversation_id,
                        ConversationModel.workspace_id == workspace_id,
                        ConversationModel.user_id == user_id,
                    )
                    .with_for_update()
                )
                locked_conv = (await session.execute(lock_stmt)).scalar_one_or_none()
                if locked_conv is None:
                    raise NotFoundError("Conversation not found.")
                conv_id = locked_conv.id
                max_seq_stmt = select(func.coalesce(func.max(MessageModel.seq), 0)).where(
                    MessageModel.conversation_id == conv_id
                )
                current_max_seq = int((await session.execute(max_seq_stmt)).scalar_one())
                locked_conv.updated_at = func.now()

            next_seq = current_max_seq + 1
            user_row = MessageModel(
                id=user_msg_id,
                conversation_id=conv_id,
                seq=next_seq,
                role="user",
                content=question,
                citations=None,
                prompt_tokens=None,
                completion_tokens=None,
                prompt_version=prompt_version,
                pipeline_version=pipeline_version,
            )
            assistant_row = MessageModel(
                id=assistant_msg_id,
                conversation_id=conv_id,
                seq=next_seq + 1,
                role="assistant",
                content=answer,
                citations=_serialize_citations(citations),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                trace_id=trace_id,
                prompt_version=prompt_version,
                pipeline_version=pipeline_version,
            )
            session.add(user_row)
            session.add(assistant_row)
            await session.flush()

            if http_claim_proof is not None:
                claim_id, lease_token, lease_generation, body_builder = http_claim_proof
                response_body = body_builder(conv_id, assistant_msg_id)
                import json

                proof_stmt = text(
                    """
                    UPDATE http_idempotency_keys
                    SET status = 'completed',
                        response_status = 200,
                        response_body = CAST(:response_body AS jsonb),
                        updated_at = now()
                    WHERE id = :hk_id
                      AND status = 'in_progress'
                      AND lease_token = :lease_token
                      AND lease_generation = :lease_generation
                      AND lease_expires_at > now()
                    RETURNING id
                    """
                )
                updated_id = (
                    await session.execute(
                        proof_stmt,
                        {
                            "hk_id": claim_id,
                            "lease_token": lease_token,
                            "lease_generation": lease_generation,
                            "response_body": json.dumps(response_body),
                        },
                    )
                ).scalar_one_or_none()
                if updated_id is None:
                    raise LeaseLostError(
                        "HTTP idempotency claim ownership lost before turn commit."
                    )

        return conv_id, user_msg_id, assistant_msg_id, next_seq + 1

    async def list_conversations(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
    ) -> list[ConversationSummaryDTO]:
        """List workspace conversations owned by user_id."""
        items, _total = await self.list_conversations_page(
            workspace_id=workspace_id,
            user_id=user_id,
            limit=1000,
            offset=0,
        )
        return items

    async def list_conversations_page(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[ConversationSummaryDTO], int]:
        """List one paginated slice of workspace conversations owned by user_id."""
        async with self._session_factory() as session:
            await self._require_workspace_membership(
                session,
                workspace_id=workspace_id,
                user_id=user_id,
            )
            count_stmt = (
                select(func.count())
                .select_from(ConversationModel)
                .where(
                    ConversationModel.workspace_id == workspace_id,
                    ConversationModel.user_id == user_id,
                )
            )
            total = int((await session.execute(count_stmt)).scalar_one())

            stmt = (
                select(
                    ConversationModel,
                    func.count(MessageModel.id).label("message_count"),
                    func.coalesce(func.max(MessageModel.seq), 0).label("snapshot_max_seq"),
                )
                .outerjoin(MessageModel, MessageModel.conversation_id == ConversationModel.id)
                .where(
                    ConversationModel.workspace_id == workspace_id,
                    ConversationModel.user_id == user_id,
                )
                .group_by(ConversationModel.id)
                .order_by(ConversationModel.updated_at.desc(), ConversationModel.id.desc())
                .limit(limit)
                .offset(offset)
            )
            rows = (await session.execute(stmt)).all()
            items = [
                ConversationSummaryDTO(
                    id=conv.id,
                    workspace_id=conv.workspace_id,
                    user_id=conv.user_id,
                    title=conv.title,
                    message_count=int(msg_count),
                    snapshot_max_seq=int(max_seq),
                    created_at=conv.created_at,
                    updated_at=conv.updated_at,
                )
                for conv, msg_count, max_seq in rows
            ]
            return items, total

    async def get_conversation_detail(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        conversation_id: UUID,
    ) -> tuple[ConversationSummaryDTO, list[ConversationMessageDTO]]:
        """Fetch an authorized conversation and all committed messages in seq ASC order."""
        async with self._session_factory() as session:
            await self._require_workspace_membership(
                session,
                workspace_id=workspace_id,
                user_id=user_id,
            )
            conv_stmt = select(ConversationModel).where(
                ConversationModel.id == conversation_id,
                ConversationModel.workspace_id == workspace_id,
                ConversationModel.user_id == user_id,
            )
            conv = (await session.execute(conv_stmt)).scalar_one_or_none()
            if conv is None:
                raise NotFoundError("Conversation not found.")

            msg_stmt = (
                select(MessageModel)
                .where(MessageModel.conversation_id == conversation_id)
                .order_by(MessageModel.seq.asc())
            )
            rows = (await session.execute(msg_stmt)).scalars().all()
            assistant_ids = [row.id for row in rows if row.role == "assistant"]
            feedback_by_message = await FeedbackRepository.fetch_feedback_map_in_session(
                session,
                user_id=user_id,
                message_ids=assistant_ids,
            )
            msgs = [
                _to_message_dto(
                    m,
                    feedback=(feedback_by_message.get(m.id) if m.role == "assistant" else None),
                )
                for m in rows
            ]
            max_seq = msgs[-1].seq if msgs else 0
            summary = ConversationSummaryDTO(
                id=conv.id,
                workspace_id=conv.workspace_id,
                user_id=conv.user_id,
                title=conv.title,
                message_count=len(msgs),
                snapshot_max_seq=max_seq,
                created_at=conv.created_at,
                updated_at=conv.updated_at,
            )
            return summary, msgs
