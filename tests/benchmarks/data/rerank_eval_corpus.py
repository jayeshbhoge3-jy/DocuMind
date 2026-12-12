"""Multi-graded (0/1/2) natural-language evaluation dataset with keyword-overlap hard negatives.

Contains strictly partitioned sets:
- Calibration split: 20 answered NL queries + 5 unanswerable OOD queries (for threshold inspection)
- Evaluation split: 40 answered NL queries + 10 unanswerable OOD queries (frozen held-out scoring)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GradedPassageSpec:
    """Single passage candidate linked to a topic with ground-truth grade 0, 1, or 2."""

    key: str
    grade: int  # 2 = direct answer, 1 = partial/supporting, 0 = hard negative / irrelevant
    title: str
    text: str


@dataclass(frozen=True)
class EvalQuerySpec:
    """Natural-language benchmark query with fixed split and per-key relevance grades."""

    query_id: str
    split: str  # "calibration" or "eval"
    query: str
    judgments: dict[str, int]  # passage key -> grade (only keys > 0 needed; default 0)


def _topic_entry(
    idx: int,
    split: str,
    domain: str,
    question: str,
    answer: str,
    partial: str,
    trap_a: str,
    trap_b: str,
) -> tuple[EvalQuerySpec, list[GradedPassageSpec]]:
    prefix = f"t{idx:02d}"
    passages = [
        # Keyword traps placed intentionally BEFORE direct answer so tie-breaking never helps answer
        GradedPassageSpec(
            key=f"{prefix}_trap_a",
            grade=0,
            title=f"{domain} Deprecated Notice",
            text=trap_a,
        ),
        GradedPassageSpec(
            key=f"{prefix}_trap_b",
            grade=0,
            title=f"{domain} Exclusion Policy",
            text=trap_b,
        ),
        GradedPassageSpec(
            key=f"{prefix}_partial",
            grade=1,
            title=f"{domain} General Overview",
            text=partial,
        ),
        GradedPassageSpec(
            key=f"{prefix}_answer",
            grade=2,
            title=f"{domain} Official Rule",
            text=answer,
        ),
    ]
    q = EvalQuerySpec(
        query_id=f"{split}_{idx:02d}",
        split=split,
        query=question,
        judgments={
            f"{prefix}_answer": 2,
            f"{prefix}_partial": 1,
        },
    )
    return q, passages


_RAW_SCENARIOS: list[tuple[str, str, str, str, str, str, str]] = [
    # --- 20 Calibration Split Scenarios ---
    (
        "calibration",
        "Travel Reimbursement",
        "What is the maximum daily hotel and meal reimbursement for business travel?",
        "Domestic business travel expenses are reimbursed up to 220 USD per night for hotel "
        "lodging and 65 USD per day for meals when receipts are uploaded.",
        "Employees traveling on company business must book standard refundable rooms and keep "
        "itemized receipts for expense reconciliation.",
        "Deprecated 2021 notice regarding maximum daily hotel and meal reimbursement for business "
        "travel: this circular is superseded and contains no active allowance figures.",
        "Relocation benefits cover temporary apartment leases, not the maximum daily hotel and "
        "meal reimbursement for short-term business travel.",
    ),
    (
        "calibration",
        "Parental Leave",
        "How many weeks of paid parental leave do full-time parents receive?",
        "Eligible full-time employees receive 16 weeks of 100 percent paid parental leave within "
        "the first twelve months following birth or adoption.",
        "Parental leave requests should be coordinated with HR at least 30 days ahead of the "
        "expected start date whenever feasible.",
        "Unpaid sabbatical policies differ from paid parental leave and do not define how many "
        "weeks full-time parents receive after birth.",
        "Contractor handbook: independent vendors are excluded from paid parental leave weeks "
        "and receive no full-time family benefits.",
    ),
    (
        "calibration",
        "JWT Rotation",
        "How often must production JWT signing keys be rotated?",
        "Security operations must rotate production JWT signing keys every 90 days using zero "
        "downtime dual-key verification windows.",
        "JWT access tokens carry short expiration claims and must be signed using HS256 or RS256 "
        "secrets stored outside source repositories.",
        "Staging sandbox environments never rotate JWT signing keys automatically, unlike the "
        "cadence asking how often production JWT signing keys rotate.",
        "API OAuth refresh tokens expire separately and should not be confused with production JWT "
        "signing keys or how often they rotate.",
    ),
    (
        "calibration",
        "PostgreSQL Backups",
        "What is the retention window for automated nightly PostgreSQL snapshots?",
        "Automated nightly PostgreSQL database snapshots are retained in encrypted cold storage "
        "for 35 days with point-in-time WAL recovery enabled.",
        "Database backups run daily during off-peak UTC windows and are tested monthly through "
        "isolated restore drills.",
        "Local developer PostgreSQL containers use ephemeral volumes without automated nightly "
        "snapshots or any long retention window.",
        "Temporary analytics export CSVs are deleted every 48 hours and do not govern automated "
        "nightly PostgreSQL snapshots retention window.",
    ),
    (
        "calibration",
        "SLA Severity 1",
        "How fast must SRE engineers acknowledge a Severity 1 production outage?",
        "On-call SRE engineers must acknowledge Severity 1 production outage pages within 10 "
        "minutes and open an incident bridge immediately.",
        "Severity 1 incidents impact multi-tenant availability or data integrity and require "
        "hourly"
        "executive status updates until mitigated.",
        "Severity 4 cosmetic UI tickets have a five business day backlog SLA rather than how fast "
        "SRE engineers acknowledge Severity 1 outages.",
        "Pager routing configuration instructions explain escalation trees without stating how "
        "fast SRE engineers acknowledge a Severity 1 production outage.",
    ),
    (
        "calibration",
        "Vacation Carryover",
        "How many unused annual vacation days can carry over into the next year?",
        "Full-time staff may carry over a maximum of 5 unused annual vacation days into Q1 of the "
        "following calendar year.",
        "Accrued annual vacation balances should be reviewed with line managers prior to the "
        "December freeze deadline.",
        "Unlimited PTO plans in region-B have zero accrual and therefore do not track unused "
        "annual vacation days to carry over.",
        "Sick leave balances reset differently and must not be added when computing unused annual "
        "vacation days that carry over into next year.",
    ),
    (
        "calibration",
        "Password Policy",
        "What minimum password length and hashing algorithm does authentication require?",
        "User passwords require a minimum length of 12 characters and are salted and hashed using "
        "Argon2id before persistence.",
        "Authentication endpoints rate-limit repeated failed sign-ins and prohibit transmitting "
        "plaintext secrets in logs.",
        "Legacy 2019 migration notes rejected MD5 hashes and weak 8-character passwords that are "
        "no"
        "longer compliant authentication requirements.",
        "API webhook HMAC signatures use SHA-256 verification instead of the user password minimum "
        "length and Argon2id hashing algorithm.",
    ),
    (
        "calibration",
        "Home Office Stipend",
        "What amount is allocated to new hires for home office equipment setup?",
        "New remote employees receive a one-time 1000 USD home office equipment stipend for "
        "ergonomic chairs, monitors, or desks within 90 days.",
        "Home office equipment purchases above normal thresholds require manager sign-off inside "
        "the procurement portal.",
        "Summer interns do not qualify for the new hire home office equipment stipend and receive "
        "loaner laptops only.",
        "Monthly coworking desk passes are billed separately and exclude one-time home office "
        "equipment setup purchases.",
    ),
    (
        "calibration",
        "Upload Size Limit",
        "What is the per-file and per-request upload limit for PDF and DOCX ingestion?",
        "Each uploaded PDF or DOCX file is capped at 25 MB, while a single multi-file upload "
        "request cannot exceed 50 MB total.",
        "Multi-file uploads perform streaming size validation prior to committing any document "
        "rows"
        "into PostgreSQL.",
        "Object storage bucket quotas allow multi-gigabyte archives internally, unrelated to HTTP "
        "per-file and per-request PDF upload limits.",
        "Scanned PDFs above 500 pages are rejected for page count even when smaller than per-file "
        "or per-request upload limits.",
    ),
    (
        "calibration",
        "Rate Limit Chat",
        "What rate limit applies per user to RAG question answering requests?",
        "Authenticated workspace members are limited to 20 chat requests per minute alongside a "
        "daily cap of 100,000 generation tokens.",
        "Excessive chat bursts receive HTTP 429 with retry-after headers so upstream LLM costs "
        "stay"
        "predictable.",
        "Public health endpoints have no 20-request rate limit and are excluded from RAG chat "
        "user question answering quotas.",
        "Document upload concurrency allows 4 simultaneous streams per user rather than the RAG "
        "question answering chat rate limit.",
    ),
    (
        "calibration",
        "CORS Policy",
        "What protection blocks cross-site mutations on cookie-authenticated endpoints?",
        "State-changing routes enforce Origin and Referer header checks against ALLOWED_ORIGINS "
        "combined with SameSite=Lax httpOnly session cookies.",
        "Authentication cookies omit JavaScript access via HttpOnly flags across development and "
        "production deployments.",
        "Browser CORS preflight OPTIONS caching headers do not alone stop forged cross-site POST "
        "mutations on cookie endpoints.",
        "Static CDN asset endpoints ignore Origin checks completely unlike authenticated state- "
        "changing"
        "cookie endpoints.",
    ),
    (
        "calibration",
        "Chroma Isolation",
        "How does DocuMind isolate ChromaDB vector embeddings between workspaces?",
        "Each workspace uses dedicated versioned Chroma collections named by workspace UUID and "
        "embedding tag, paired with metadata filtering and PostgreSQL truth checks.",
        "Background workers write vector batches via Chroma HTTP client-server mode rather than "
        "embedded SQLite persistence.",
        "Global shared BM25 dictionaries are forbidden; workspace isolation applies identically "
        "across"
        "lexical and vector stores.",
        "S3 storage keys include document UUID prefixes, whereas ChromaDB isolation relies on per "
        "workspace collection partitioning.",
    ),
    (
        "calibration",
        "DOCX XXE Defense",
        "How are malicious XML external entities blocked during DOCX parsing?",
        "Uploaded DOCX packages enforce decompressed XML size bounds against zip bombs and are "
        "parsed exclusively with defusedxml to block XXE and entity expansion.",
        "DOCX extraction preserves heading hierarchy and tables cleanly in document order before "
        "deterministic text chunking.",
        "Plain ZIP archive uploads without WordprocessingML content are rejected early as "
        "unsupported media types before XML parsing.",
        "PDF text extraction relies on pypdf streams instead of XML parsers or XXE external entity "
        "blocking for DOCX files.",
    ),
    (
        "calibration",
        "Worker Lease Reaper",
        "How does the worker queue prevent losing jobs if a worker crashes mid-ingestion?",
        "Workers acquire leases with periodic heartbeats, and the reaper re-queues expired running "
        "jobs up to max attempts before marking them dead.",
        "Concurrent background workers claim queued jobs atomically via PostgreSQL SELECT FOR "
        "UPDATE SKIP LOCKED.",
        "Long-running jobs must renew leases so the reaper does not mistakenly reclaim active work "
        "after a fixed timer.",
        "Soft-delete cleanup runs asynchronously without needing lease renewal explanations for "
        "crashed mid-ingestion recovery.",
    ),
    (
        "calibration",
        "Scanned PDF Handling",
        "What happens when a user uploads a scanned PDF containing no extractable text layer?",
        "Ingestion detects insufficient extracted characters, records permanent failure status "
        "with"
        "error code NO_TEXT_LAYER, and avoids futile automatic retries.",
        "Failed documents remain visible in workspace listings so users can inspect error codes "
        "and remove or replace invalid files.",
        "Transient ChromaDB network timeouts trigger exponential backoff retries unlike scanned "
        "PDF uploads missing a text layer.",
        "OCR preprocessing pipelines are scheduled outside MVP scope and are not triggered when a "
        "scanned PDF lacks extractable text.",
    ),
    (
        "calibration",
        "Tenant 404 Rule",
        "What HTTP status code must unauthorized cross-workspace requests return?",
        "Unauthorized workspace or document access attempts must return HTTP 404 NOT_FOUND rather "
        "than 403 so resource existence is never leaked.",
        "Workspace membership dependencies resolve user identity strictly from verified session "
        "cookies instead of request JSON fields.",
        "Invalid CSRF Origin headers return HTTP 403 FORBIDDEN rather than the 404 rule used for "
        "unauthorized cross-workspace access.",
        "Missing JWT session cookies return HTTP 401 UNAUTHORIZED prior to checking cross- "
        "workspace"
        "membership.",
    ),
    (
        "calibration",
        "Chunker Versioning",
        "How are text chunks generated deterministically during ingestion?",
        "Extracted page or heading sections are split using recursive character boundaries around "
        "512 tokens with 64-token overlap and tagged by chunker_version.",
        "Deterministic UUIDv5 chunk identifiers enable safe idempotent retries without duplicating "
        "rows in PostgreSQL or ChromaDB.",
        "Token estimation for LLM daily caps differs from recursive 512-token text splitting and "
        "chunker_version tracking.",
        "Re-ranking context windows read pre-split chunks without modifying chunk size or overlap "
        "parameters.",
    ),
    (
        "calibration",
        "Disaster Recovery RTO",
        "What are the target recovery time and recovery point objectives after database loss?",
        "Production disaster recovery targets an RTO of 2 hours for service restoration and an RPO "
        "of 15 minutes using continuous WAL archiving.",
        "Runbooks require periodic failover rehearsals in isolated staging clusters every quarter.",
        "Planned maintenance banners announce zero-data-loss blue-green rollouts rather than "
        "emergency"
        "disaster recovery RTO or RPO targets.",
        "Browser retry jitter smooths transient 503 responses independently from database recovery "
        "time and recovery point objectives.",
    ),
    (
        "calibration",
        "Deduplication Policy",
        "How does DocuMind prevent storing identical files twice in the same workspace?",
        "Upload preflight computes SHA-256 over uploaded bytes and rejects active workspace "
        "duplicates cleanly with HTTP 409 conflict.",
        "Cross-workspace uploads of identical documents remain isolated and receive separate keys, "
        "rows, and vector collections.",
        "Soft-deleted files no longer block re-uploading an identical SHA-256 file in the same "
        "workspace.",
        "Chunk-level content hashing helps idempotency inside workers rather than rejecting file "
        "level SHA-256 duplicates on upload.",
    ),
    (
        "calibration",
        "Presigned URLs",
        "How do browsers securely download original documents from private object storage?",
        "The download endpoint authorizes membership in PostgreSQL and returns a short-lived "
        "300-second pre-signed S3 URL with Content-Disposition attachment.",
        "Public object store endpoints separate internal Docker container routing from browser- "
        "facing"
        "hostname signatures.",
        "Direct anonymous public MinIO bucket policies are strictly disabled; browsers never read "
        "private S3 credentials directly.",
        "Inline HTML rendering from user uploads is blocked via attachment disposition headers "
        "instead"
        "of expiring pre-signed URLs alone.",
    ),
    # --- 40 Frozen Held-Out Evaluation Scenarios ---
    (
        "eval",
        "Bereavement Leave",
        "How many days of paid bereavement leave are granted for immediate family members?",
        "Full-time team members are granted 10 business days of paid bereavement leave following "
        "the loss of an immediate family member.",
        "Managers approve flexible return schedules and refer employees to confidential support "
        "programs during bereavement.",
        "Jury duty leave covers civic court summonses and does not specify paid bereavement leave "
        "days for immediate family members.",
        "Holiday office closure calendars list public holidays separately from paid bereavement "
        "leave granted for immediate family loss.",
    ),
    (
        "eval",
        "Code Review SLA",
        "Within how many business hours must pull requests receive an initial peer review?",
        "Engineering teams commit to providing an initial peer review on ready pull requests "
        "within 24 business hours of assignment.",
        "Small focused pull requests with passing CI checks reduce reviewer turnaround time across "
        "repositories.",
        "Production hotfixes bypass standard waiting periods under incident lead approval rather "
        "than normal 24-hour code review SLAs.",
        "Automated linter checks run in seconds on push and are distinct from human initial peer "
        "review turnaround expectations.",
    ),
    (
        "eval",
        "Bug Bounty",
        "What is the maximum reward payout for a critical remote code execution vulnerability?",
        "Verified critical remote code execution vulnerabilities reported responsibly under the "
        "security program earn up to 15,000 USD.",
        "Researchers must submit reproducible proof-of-concept steps without accessing or copying "
        "real customer tenant data.",
        "Out-of-scope spam reports or missing TLS ciphers on static blogs receive zero payout "
        "under"
        "critical vulnerability reward rules.",
        "Internal employee phishing training bonuses are unrelated to external responsible "
        "disclosure critical bug bounty payouts.",
    ),
    (
        "eval",
        "Sabbatical Policy",
        "After how many years of continuous service do employees qualify for a paid sabbatical?",
        "Employees become eligible for a 4-week paid sabbatical after completing 5 consecutive "
        "years of full-time service.",
        "Sabbatical dates must be planned six months ahead to maintain adequate project staffing.",
        "Unpaid personal leaves of absence do not require five years of service and differ from "
        "the"
        "paid sabbatical qualification milestone.",
        "Stock option vesting cliffs follow a 1-year initial schedule rather than paid sabbatical "
        "continuous service tenure rules.",
    ),
    (
        "eval",
        "DB Connection Pool",
        "What pool size and overflow limits govern API database connections?",
        "SQLAlchemy async engines initialize with pool_size 5, max_overflow 10, pre-ping checks, "
        "and recycle lifetimes of 1800 seconds.",
        "Independent retrieval branches obtain separate sessions from the shared async session "
        "factory to avoid concurrency conflicts.",
        "PostgreSQL max_connections must exceed combined worker and API totals rather than setting "
        "client pool_size to 100 blindly.",
        "Read-only snapshot isolation applies per transaction inside BM25 rebuilds instead of "
        "altering SQLAlchemy pool overflow settings.",
    ),
    (
        "eval",
        "Audit Log Retention",
        "How long are immutable security audit logs stored before cold deletion?",
        "Append-only security and authentication audit logs are retained immutably for 7 years to "
        "satisfy compliance obligations.",
        "Log streams strip raw request payloads, passwords, and API credentials prior to "
        "structured"
        "ingestion.",
        "Ephemeral debug stdout logs rotate every 7 days in development and do not fulfill 7-year "
        "immutable security audit log retention.",
        "Workspace deletion jobs purge user documents immediately without erasing legal security "
        "audit log entries.",
    ),
    (
        "eval",
        "On-Call Compensation",
        "How are engineers compensated for weekend primary on-call rotation shifts?",
        "Engineers covering a weekend primary on-call shift receive a flat 400 USD stipend plus "
        "a compensatory day off following active pages.",
        "On-call schedules rotate fairly across backend and infrastructure teams on a "
        "weekly basis.",
        "Weekday business-hours triage shifts are covered under base salary without weekend "
        "primary"
        "on-call rotation stipends.",
        "Annual performance bonuses reward project delivery rather than compensating weekend "
        "primary on-call rotation coverage.",
    ),
    (
        "eval",
        "Overtime Approval",
        "Who must pre-approve overtime hours for non-exempt employees?",
        "Non-exempt employees must obtain written pre-approval from their direct supervisor in the "
        "timekeeping system before working overtime.",
        "Approved overtime is compensated at statutory rates on the next biweekly payroll cycle.",
        "Salaried exempt roles receive no overtime pay and therefore do not submit supervisor "
        "overtime pre-approval forms.",
        "Retroactive timesheet corrections require payroll audit review when employees forget to "
        "log"
        "pre-approved overtime hours.",
    ),
    (
        "eval",
        "GDPR Erasure",
        "Within how many days must verified GDPR right-to-erasure user requests complete?",
        "Privacy operations must fulfill verified GDPR right-to-erasure deletion requests across "
        "primary databases and backups within 30 calendar days.",
        "Requesters receive confirmation once personal identifiers and tenant artifacts "
        "are removed.",
        "Cookie consent banners allow instant preference toggles on browsers without invoking "
        "30-day"
        "GDPR right-to-erasure deletion workflows.",
        "Workspace soft-deletion clears operational search results immediately rather than waiting "
        "for full 30-day GDPR backup aging.",
    ),
    (
        "eval",
        "Conference Budget",
        "What annual allowance covers technical conferences, workshops, and training?",
        "Every full-time engineer receives an annual learning and development budget of 2,500 USD "
        "for conferences, certifications, or workshops.",
        "Unused annual conference allowances expire on December 31 and do not roll into next year.",
        "Mandatory compliance security training is company-sponsored and does not deduct from "
        "annual conference and workshop allowances.",
        "Team offsite dinners fall under departmental social budgets rather than personal "
        "technical"
        "conference and training allowances.",
    ),
    (
        "eval",
        "API Versioning",
        "How long are deprecated v1 API routes supported after a v2 major release?",
        "Deprecated REST API endpoints remain supported for 6 months after v2 release with Sunset "
        "headers announcing retirement dates.",
        "Breaking response field removals require announcing a major version bump in "
        "release notes.",
        "Additive optional fields like rerank metadata preserve backward compatibility without "
        "needing"
        "a 6-month v2 API deprecation period.",
        "Internal health probes never carry Sunset deprecation headers across API major upgrades.",
    ),
    (
        "eval",
        "MFA Recovery",
        "What procedure resets multi-factor authentication when an employee loses their phone?",
        "Lost MFA devices require live video identity verification with IT security and two peer "
        "sponsor approvals before issuing temporary recovery codes.",
        "Users should store printed backup recovery codes securely upon initial MFA enrollment.",
        "Self-service password reset email links do not bypass or reset lost hardware or phone "
        "multi-factor authentication tokens.",
        "VPN certificate expiration triggers automated renewal alerts unrelated to lost-phone MFA "
        "recovery verification steps.",
    ),
    (
        "eval",
        "Release Freeze",
        "When does the year-end production deployment freeze take effect?",
        "The annual production release freeze runs from December 20 through January 3, permitting "
        "only Severity 1 security or outage hotfixes.",
        "Teams finalize database migrations at least five days before the holiday freeze window.",
        "Feature flag percentage toggles can still disable broken UI widgets without lifting the "
        "holiday production deployment freeze.",
        "Continuous staging deployments remain open during December 20 to January 3 unlike the "
        "production release freeze.",
    ),
    (
        "eval",
        "Vendor Security Review",
        "What documentation must third-party SaaS vendors provide before storing customer data?",
        "New SaaS vendors handling customer data must hold a current SOC 2 Type II report and pass "
        "a Data Processing Addendum security review.",
        "Procurement blocks contract execution until information security signs off on "
        "vendor risk.",
        "Free open-source MIT CLI developer tools run locally without SaaS vendor SOC 2 Type II or "
        "DPA security approvals.",
        "Marketing brochure websites without customer data integrations are exempt from full SaaS "
        "vendor security documentation reviews.",
    ),
    (
        "eval",
        "S3 Lifecycle",
        "When do unreferenced temporary upload staging objects expire in object storage?",
        "Bucket lifecycle rules automatically purge orphaned multipart and staging objects older "
        "than 7 days in S3 storage.",
        "Failed ingestion documents retain their original file in S3 until explicitly deleted by "
        "a workspace member.",
        "Versioning rules on production configuration buckets differ from 7-day temporary staging "
        "object expiration lifecycles.",
        "Signed attachment download URLs expire after 300 seconds independently of object storage "
        "bucket lifecycle expiration.",
    ),
    (
        "eval",
        "Pod Memory Limits",
        "What happens if a Kubernetes API container exceeds its configured memory limit?",
        "Kubernetes immediately terminates a container exceeding its memory limit with OOMKilled "
        "and restarts it according to the pod restart policy.",
        "Horizontal pod autoscalers scale replicas on CPU and memory utilization thresholds.",
        "Requests failing CPU throttling slow down inference latency without causing immediate "
        "OOMKilled container termination.",
        "Bounded LRU workspace caches prevent Python memory growth well below Kubernetes pod "
        "memory limits.",
    ),
    (
        "eval",
        "Invoice Disputes",
        "How many days do enterprise clients have to formally dispute a billing invoice?",
        "Enterprise agreements grant clients 30 days from the invoice issue date to submit written "
        "billing discrepancy notices.",
        "Undisputed invoice portions remain payable under standard Net-30 settlement terms.",
        "Late payment interest penalties accrue after 45 days rather than defining the 30-day "
        "window to dispute billing errors.",
        "Automatic credit card receipts for self-serve tiers lack enterprise written invoice "
        "dispute extensions.",
    ),
    (
        "eval",
        "Code Formatting Gate",
        "Which automated checks must pass in CI before any pull request can merge?",
        "CI requires passing ruff lint, ruff format check, strict mypy type checking, pytest "
        "tests,"
        "pip-audit, and gitleaks secret scanning.",
        "Pre-commit hooks run fast formatting checks locally prior to pushing branches.",
        "Manual release tag approvals happen after merge rather than replacing CI ruff, mypy, "
        "and pytest merge gates.",
        "Documentation typo fixes still run automated formatting and secret scans before merging "
        "to main.",
    ),
    (
        "eval",
        "VPN Split Tunneling",
        "Why is corporate VPN configured with split tunneling disabled for engineering traffic?",
        "Full-tunnel VPN routing forces all traffic through inspecting corporate egress gateways "
        "so"
        "zero-trust ACLs can verify source identity.",
        "Remote engineers authenticate VPN sessions daily with hardware-backed SSO credentials.",
        "Home guest Wi-Fi routers never use corporate split tunneling rules and lack internal VPC "
        "access completely.",
        "Public cloud CDN edge nodes terminate external visitor HTTPS traffic outside corporate "
        "VPN full-tunnel routing.",
    ),
    (
        "eval",
        "SSE Keepalive",
        "How does streaming chat avoid proxy idle timeouts during slow model generation?",
        "The SSE endpoint emits periodic heartbeat comments every 15 seconds alongside headers "
        "disabling nginx and proxy response buffering.",
        "Clients consume streaming POST responses using fetch ReadableStream instead of "
        "EventSource.",
        "Database keepalive idle timers tune PostgreSQL sockets separately from HTTP SSE response "
        "proxy buffering timeouts.",
        "Batch document embedding requests run asynchronously in background workers without "
        "needing"
        "SSE HTTP keepalive streams.",
    ),
    (
        "eval",
        "Currency Conversion",
        "Which exchange rate source is used for multi-currency employee expense claims?",
        "Foreign currency expense receipts are converted into USD using the corporate accounting "
        "mid-market rate on the transaction settlement date.",
        "Credit card foreign transaction fees billed directly on corporate cards are reimbursed in "
        "full with bank statements.",
        "Cryptocurrency volatility notices prohibit crypto reimbursements entirely rather than "
        "converting foreign fiat currency receipts.",
        "Annual salary bands adjust once per year and do not use daily transaction-date expense "
        "exchange rates.",
    ),
    (
        "eval",
        "Citation Validation",
        "What verifies that LLM-generated inline citations never reference unauthorized chunks?",
        "A deterministic citation validator checks every [n] marker against the exact PG-verified "
        "context map before sending the final citations event.",
        "When a citation index does not exist in retrieved context, invalid markers are stripped "
        "with a logged warning.",
        "Markdown link formatting checks verify valid syntax only rather than validating retrieved "
        "citation authorization against PostgreSQL.",
        "Cross-encoder scores rank context relevance prior to generation without directly acting "
        "as a post-generation citation validator.",
    ),
    (
        "eval",
        "Hardware Laptop Refresh",
        "How frequently are company-issued engineering laptops eligible for hardware refresh?",
        "Company-issued developer laptops are eligible for full hardware replacement every 36 "
        "months upon IT asset request.",
        "Damaged or malfunctioning hardware outside warranty qualifies for expedited swap repairs.",
        "Keyboard and mouse peripherals fall under annual accessory budgets rather than 36-month "
        "full laptop hardware refresh cycles.",
        "Returning departing employees ship laptops back within 14 days instead of triggering "
        "scheduled 3-year hardware refreshes.",
    ),
    (
        "eval",
        "Token Daily Cap",
        "What enforces LLM token cost protection against compromised or abusive accounts?",
        "Redis or PostgreSQL usage counters combine per-minute request limits with a hard 100,000 "
        "daily token ceiling per user.",
        "Rejected over-quota requests return structured error envelopes including reset timing.",
        "Embedding batch token limits split ingestion payloads safely without enforcing user daily "
        "chat token caps.",
        "Fake test providers incur zero API charges locally while keeping rate and token limiters "
        "exercised in integration tests.",
    ),
    (
        "eval",
        "BM25 Sync",
        "How does the API know when its in-memory BM25 index is stale after worker ingestion?",
        "Workers increment workspaces.index_version inside PostgreSQL upon indexing or deleting; "
        "API queries compare versions and rebuild inside REPEATABLE READ snapshots.",
        "Per-workspace asyncio locks prevent duplicate concurrent rebuilds on cold cache misses.",
        "ChromaDB collection cleanup retries run on background deletes without modifying BM25 "
        "postings in worker processes.",
        "LRU eviction removes idle workspaces when memory capacity hits 128 without needing worker "
        "IPC calls.",
    ),
    (
        "eval",
        "Data Classification",
        "How should documents containing customer PII be tagged under data classification?",
        "Any record containing customer names, emails, or billing details is classified "
        "Confidential and must never appear in plaintext logs or public buckets.",
        "Public marketing whitepapers carry Public classification and may be cached on edge CDNs.",
        "Temporary benchmark synthetic strings contain zero real PII unlike Confidential "
        "customer billing records.",
        "Internal hackathon slide decks stay Internal Only unless customer PII elevates them to "
        "Confidential handling.",
    ),
    (
        "eval",
        "Docker Non-Root",
        "Why do DocuMind API and worker Dockerfiles create and switch to appuser?",
        "Running containers as non-root appuser limits blast radius under privilege escalation "
        "exploits while owning writable cache directories.",
        "Multi-stage Docker builds exclude build compilers and pip caches from final "
        "runtime layers.",
        "MinIO Compose configuration uses development root permissions explicitly for local disk "
        "testing, unlike hardened app images.",
        "Docker Desktop on Windows exposes localhost ports cleanly independently of container "
        "non-root Linux UIDs.",
    ),
    (
        "eval",
        "RRF Parameter k",
        "Why does Reciprocal Rank Fusion default to k=60 instead of summing raw retrieval scores?",
        "Dense cosine distances and unbounded BM25 scores live on incompatible scales, whereas "
        "1/(60 + rank) rewards consensus without high-variance outliers dominating.",
        "Candidate deduplication within each retrieval branch guarantees a chunk cannot inflate "
        "its score via duplicate IDs.",
        "BM25 k1=1.5 controls term frequency saturation inside lexical scoring rather than the RRF "
        "rank smoothing denominator k=60.",
        "Cross-encoder logits later replace RRF ordering without changing first-stage RRF fusion "
        "parameters.",
    ),
    (
        "eval",
        "SSRF URL Fetching",
        "What network checks block SSRF attacks during web page URL ingestion?",
        "Every fetch and redirect hop resolves DNS and blocks private, loopback, link-local, "
        "reserved, and cloud metadata IP ranges with redirects disabled.",
        "URL ingestion restricts accepted MIME types strictly to text/html within bounded size and "
        "10-second timeouts.",
        "Presigned S3 client downloads target internal minio endpoints safely without user- "
        "supplied"
        "arbitrary web redirect URLs.",
        "CORS allowed_origins protects browser cookies instead of blocking outbound server-side "
        "DNS rebinding SSRF.",
    ),
    (
        "eval",
        "Reconciliation Worker",
        "What repairs drift between PostgreSQL chunk rows and ChromaDB vector collections?",
        "Workspace reconciliation compares PG indexed chunk IDs against active Chroma collections, "
        "deletes orphaned vectors, and re-queues missing documents.",
        "Two-phase reindexing retires old model collections only after atomically updating active "
        "workspace embedding metadata.",
        "Lease expiration reapers recover crashed workers rather than reconciling orphaned vector "
        "IDs inside ChromaDB.",
        "Alembic database migrations evolve table schemas cleanly without synchronizing ChromaDB "
        "vector entries.",
    ),
    (
        "eval",
        "Graceful Shutdown",
        "What occurs when the API receives SIGTERM during active cross-encoder reranking?",
        "The reranker stops admitting new requests, cancels queued unstarted work, and grants "
        "running ONNX threads up to 5 seconds to complete safely before closing DB pools.",
        "FastAPI lifespan closes HTTPX clients cleanly inside finally teardown blocks.",
        "Kubernetes immediately sends SIGKILL only if graceful shutdown fails past "
        "terminationGracePeriod"
        "limits, unlike cooperative executor draining.",
        "Cancelled asyncio coroutines wait gracefully instead of claiming C++ runtime threads "
        "stop instantaneously mid-matrix multiplication.",
    ),
    (
        "eval",
        "Onboarding Mentor",
        "How long is each new engineer paired with a dedicated onboarding buddy?",
        "Every newly hired engineer is assigned a dedicated onboarding mentor from their squad for "
        "their first 60 days to guide codebase setup.",
        "First-week tasks include shipping one documented bugfix with CI passing end-to-end.",
        "Quarterly 360 performance reviews occur twice yearly for all staff rather than pairing "
        "new"
        "engineers with a 60-day onboarding buddy.",
        "Campus internship recruiters coordinate university interviews before full-time onboarding "
        "buddy assignments begin.",
    ),
    (
        "eval",
        "Incident Postmortem",
        "Within how many days after resolving a major incident must a blameless "
        "postmortem publish?",
        "Engineering leads must publish a written blameless postmortem with tracked preventive "
        "action"
        "items within 3 business days of Severity 1 or 2 resolution.",
        "Postmortem reviews focus on systemic reliability gaps and missing automated checks rather "
        "than individual fault.",
        "Real-time Slack incident channels capture raw timeline notes live instead of serving as "
        "the finalized 3-day blameless postmortem report.",
        "Quarterly uptime summaries aggregate SLA percentages without detailing individual "
        "incident root-cause action items.",
    ),
    (
        "eval",
        "Open Source License",
        "Why was PyMuPDF rejected in favor of pypdf for PDF text extraction?",
        "PyMuPDF uses AGPL licensing that restricts proprietary commercial SaaS distribution, "
        "whereas pypdf uses a permissive BSD license.",
        "Both libraries extract page-by-page text from standard searchable PDF streams.",
        "Apache-2.0 licenses on Xenova MiniLM models allow commercial usage cleanly without "
        "triggering"
        "PyMuPDF AGPL copyleft obligations.",
        "PDF page count limits protect memory during pypdf extraction independently from open "
        "source"
        "license compatibility.",
    ),
    (
        "eval",
        "Staging Data Isolation",
        "Can engineers copy production PostgreSQL user data directly into staging for debugging?",
        "Copying raw production customer data or documents into staging or development "
        "environments"
        "is strictly forbidden; teams must use synthetic anonymized datasets.",
        "Automated integration suites provision fresh disposable test databases per run.",
        "Read-only production telemetry dashboards mask PII fields rather than copying customer "
        "rows into local developer laptops.",
        "Development backups protect local schema tests rather than replicating production tenant "
        "rows into staging.",
    ),
    (
        "eval",
        "TLS Minimum Version",
        "What minimum TLS protocol versions are permitted on public load balancers?",
        "External ingress load balancers must enforce TLS 1.2 or TLS 1.3 exclusively and redirect "
        "plain HTTP requests to HTTPS.",
        "Modern browser cipher suites prefer forward-secret ECDHE handshakes across API routes.",
        "Internal container-to-container Docker compose links use isolated bridge networks in dev "
        "rather than public load balancer TLS 1.2+ ingress.",
        "Expired development self-signed certificates trigger client warnings rather than "
        "downgrading"
        "public TLS versions to 1.0.",
    ),
    (
        "eval",
        "Table Extraction",
        "How does DocuMind preserve tabular information extracted from DOCX files?",
        "DOCX extraction converts table rows into readable structured lines inline under their "
        "parent heading path so chunk text retains cell relationships.",
        "Scanned images embedded inside Word documents are not OCR-parsed in MVP.",
        "Markdown API response schemas validate JSON fields rather than parsing Microsoft Word XML "
        "table elements.",
        "PDF columnar layouts rely on spatial reading order heuristics rather than DOCX XML table "
        "row serialization.",
    ),
    (
        "eval",
        "Dependency Auditing",
        "How does the repository detect known CVEs and prevent supply-chain drift in Docker?",
        "Dependencies are hash-pinned inside requirements.lock via uv export, installed with "
        "--require-hashes, and audited in CI using pip-audit.",
        "Gitleaks scans repository contents continuously to catch accidental secret commits.",
        "Pytest unit runs validate code behavior rather than inspecting cryptographic SHA-256 "
        "package"
        "hashes or NVD CVE feeds.",
        "Ruff static rules check Python formatting cleanly instead of auditing third-party PyPI "
        "vulnerability advisories.",
    ),
    (
        "eval",
        "Hybrid Fallback Rule",
        "What happens if ChromaDB fails during a query while BM25 remains healthy?",
        "HybridRetriever logs dense branch degradation, preserves surviving BM25 candidates "
        "through"
        "RRF and PG verification, and marks degraded_branches=['dense'].",
        "When both dense and BM25 branches fail simultaneously, the API returns HTTP 503.",
        "Empty workspaces cleanly return zero hits with HTTP 200 rather than flagging ChromaDB "
        "branch degradation.",
        "Timeout on cross-encoder reranking falls back to RRF order with "
        "degraded_branches=['reranker']"
        "rather than failing dense retrieval.",
    ),
    (
        "eval",
        "Two-Phase Reindex",
        "How does workspace embedding migration avoid breaking search during active re-indexing?",
        "Reindexing writes new vectors to a new collection first, atomically updates active "
        "workspace model metadata, and deletes the retired collection afterward.",
        "Background workers compute chunk hashes so unchanged text still re-embeds cleanly for the "
        "new vector dimension.",
        "Single-document retry re-uses existing workspace active collection instead of running a "
        "full"
        "two-phase embedding migration.",
        "BM25 lexical postings remain valid across vector collection rotations unless chunk size "
        "or"
        "overlap settings also changed.",
    ),
]


OOD_NEGATIVE_QUERIES: list[tuple[str, str]] = [
    # 5 calibration OOD unanswerable queries
    ("calibration_ood_01", "What is the cafeteria lunch menu for Tuesday in the Tokyo office?"),
    ("calibration_ood_02", "How do employees reserve company electric bicycles in Amsterdam?"),
    ("calibration_ood_03", "What is the dental orthodontic coverage cap for dependents in Brazil?"),
    ("calibration_ood_04", "Which flight airline status tier unlocks lounge passes for interns?"),
    ("calibration_ood_05", "How do retail cashiers balance register drawers at shift close?"),
    # 10 held-out eval OOD unanswerable queries
    ("eval_ood_01", "What temperature must warehouse cold-chain vaccines maintain during transit?"),
    ("eval_ood_02", "How does the manufacturing plant calibrate CNC laser cutting tolerances?"),
    ("eval_ood_03", "What pet insurance deductible applies to veterinary surgery claims?"),
    ("eval_ood_04", "How many parking spots are reserved for visitor motorcycles in Garage B?"),
    ("eval_ood_05", "What dress code colors are banned during client trade show booths?"),
    ("eval_ood_06", "How do ship captains log maritime ballast water exchange coordinates?"),
    ("eval_ood_07", "Which fertilizer ratio is recommended for greenhouse hydroponic tomatoes?"),
    ("eval_ood_08", "What tuition discount applies to undergraduate evening pottery classes?"),
    ("eval_ood_09", "How often must forklift hydraulic brakes undergo pressure inspection?"),
    ("eval_ood_10", "What royalty percentage do textbook authors earn on hardcover reprints?"),
]


def build_eval_corpus() -> tuple[list[EvalQuerySpec], list[GradedPassageSpec]]:
    """Build deterministic partitioned corpus (60 answered + 15 OOD unanswerable = 75 queries)."""
    queries: list[EvalQuerySpec] = []
    passages: list[GradedPassageSpec] = []

    for idx, (split, domain, question, answer, partial, trap_a, trap_b) in enumerate(
        _RAW_SCENARIOS
    ):
        q, p_list = _topic_entry(idx, split, domain, question, answer, partial, trap_a, trap_b)
        queries.append(q)
        passages.extend(p_list)

    for qid, qtext in OOD_NEGATIVE_QUERIES:
        split = "calibration" if qid.startswith("calibration") else "eval"
        queries.append(EvalQuerySpec(query_id=qid, split=split, query=qtext, judgments={}))

    return queries, passages
