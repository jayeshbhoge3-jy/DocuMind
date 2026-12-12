"""PostgreSQL tenant-isolated Feedback repository (Phase 8, Slice 8.3.1)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.core.errors import NotFoundError, ValidationError
from documind.domain.models import (
    DeletedFeedbackDTO,
    FeedbackDTO,
    FeedbackRating,
    FeedbackSubmissionDTO,
)
from documind.storage.models import ConversationModel, FeedbackModel, MembershipModel, MessageModel


@dataclass(frozen=True)
class _AuthorizedMessageTarget:
    id: UUID
    conversation_id: UUID
    role: str
    trace_id: str | None


class FeedbackRepository:
    """Atomic, tenant-scoped PostgreSQL persistence for assistant message feedback."""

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

    @staticmethod
    async def _require_assistant_message_target(
        session: AsyncSession,
        *,
        workspace_id: UUID,
        user_id: UUID,
        message_id: UUID,
    ) -> _AuthorizedMessageTarget:
        stmt = (
            select(
                MessageModel.id,
                MessageModel.conversation_id,
                MessageModel.role,
                MessageModel.trace_id,
            )
            .join(ConversationModel, ConversationModel.id == MessageModel.conversation_id)
            .where(
                MessageModel.id == message_id,
                ConversationModel.workspace_id == workspace_id,
                ConversationModel.user_id == user_id,
            )
            .with_for_update(read=True, of=MessageModel)
        )
        row = (await session.execute(stmt)).one_or_none()
        if row is None:
            raise NotFoundError("Message not found.")
        target = _AuthorizedMessageTarget(
            id=row.id,
            conversation_id=row.conversation_id,
            role=row.role,
            trace_id=row.trace_id,
        )
        # Validate assistant role strictly after workspace + conversation ownership pass
        if target.role != "assistant":
            raise ValidationError(
                "INVALID_FEEDBACK_TARGET",
                "Feedback can only be submitted for assistant messages.",
            )
        return target

    @staticmethod
    async def fetch_feedback_map_in_session(
        session: AsyncSession,
        *,
        user_id: UUID,
        message_ids: Sequence[UUID],
    ) -> dict[UUID, FeedbackDTO]:
        """Batch-load feedback rows for a list of authorized assistant messages."""
        unique_ids = list(dict.fromkeys(message_ids))
        if not unique_ids:
            return {}
        stmt = select(
            FeedbackModel.id,
            FeedbackModel.message_id,
            FeedbackModel.rating,
            FeedbackModel.reason,
            FeedbackModel.created_at,
        ).where(
            FeedbackModel.user_id == user_id,
            FeedbackModel.message_id.in_(unique_ids),
        )
        rows = (await session.execute(stmt)).all()
        return {
            row.message_id: FeedbackDTO(
                id=row.id,
                message_id=row.message_id,
                rating=cast(FeedbackRating, row.rating),
                reason=row.reason,
                created_at=row.created_at,
            )
            for row in rows
        }

    async def upsert_feedback(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        message_id: UUID,
        rating: FeedbackRating,
        reason: str | None = None,
    ) -> FeedbackSubmissionDTO:
        """Atomically create or update feedback for an owned assistant message."""
        async with self._session_factory() as session, session.begin():
            await self._require_workspace_membership(
                session,
                workspace_id=workspace_id,
                user_id=user_id,
            )
            target = await self._require_assistant_message_target(
                session,
                workspace_id=workspace_id,
                user_id=user_id,
                message_id=message_id,
            )

            insert_stmt = postgresql.insert(FeedbackModel).values(
                message_id=target.id,
                user_id=user_id,
                rating=rating,
                reason=reason,
            )
            upsert_stmt = insert_stmt.on_conflict_do_update(
                constraint="uq_feedback_message_user",
                set_={
                    "rating": insert_stmt.excluded.rating,
                    "reason": insert_stmt.excluded.reason,
                },
            ).returning(
                FeedbackModel.id,
                FeedbackModel.message_id,
                FeedbackModel.rating,
                FeedbackModel.reason,
                FeedbackModel.created_at,
            )
            saved = (await session.execute(upsert_stmt)).one()

        return FeedbackSubmissionDTO(
            feedback=FeedbackDTO(
                id=saved.id,
                message_id=saved.message_id,
                rating=cast(FeedbackRating, saved.rating),
                reason=saved.reason,
                created_at=saved.created_at,
            ),
            conversation_id=target.conversation_id,
            trace_id=target.trace_id,
        )

    async def delete_feedback(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        message_id: UUID,
    ) -> DeletedFeedbackDTO | None:
        """Delete user's feedback on an owned assistant message, returning prior metadata."""
        async with self._session_factory() as session, session.begin():
            await self._require_workspace_membership(
                session,
                workspace_id=workspace_id,
                user_id=user_id,
            )
            target = await self._require_assistant_message_target(
                session,
                workspace_id=workspace_id,
                user_id=user_id,
                message_id=message_id,
            )

            del_stmt = (
                delete(FeedbackModel)
                .where(
                    FeedbackModel.message_id == target.id,
                    FeedbackModel.user_id == user_id,
                )
                .returning(
                    FeedbackModel.id,
                    FeedbackModel.message_id,
                    FeedbackModel.created_at,
                )
            )
            deleted = (await session.execute(del_stmt)).one_or_none()
            if deleted is None:
                return None

        return DeletedFeedbackDTO(
            id=deleted.id,
            message_id=deleted.message_id,
            conversation_id=target.conversation_id,
            created_at=deleted.created_at,
            trace_id=target.trace_id,
        )

    async def get_feedback_map_for_messages(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        message_ids: Sequence[UUID],
    ) -> dict[UUID, FeedbackDTO]:
        """Batch-load feedback scoped strictly to an authorized workspace and caller."""
        unique_ids = list(dict.fromkeys(message_ids))
        if not unique_ids:
            return {}
        async with self._session_factory() as session:
            await self._require_workspace_membership(
                session,
                workspace_id=workspace_id,
                user_id=user_id,
            )
            stmt = (
                select(
                    FeedbackModel.id,
                    FeedbackModel.message_id,
                    FeedbackModel.rating,
                    FeedbackModel.reason,
                    FeedbackModel.created_at,
                )
                .join(MessageModel, MessageModel.id == FeedbackModel.message_id)
                .join(ConversationModel, ConversationModel.id == MessageModel.conversation_id)
                .where(
                    FeedbackModel.user_id == user_id,
                    FeedbackModel.message_id.in_(unique_ids),
                    ConversationModel.workspace_id == workspace_id,
                    ConversationModel.user_id == user_id,
                    MessageModel.role == "assistant",
                )
            )
            rows = (await session.execute(stmt)).all()
            return {
                row.message_id: FeedbackDTO(
                    id=row.id,
                    message_id=row.message_id,
                    rating=cast(FeedbackRating, row.rating),
                    reason=row.reason,
                    created_at=row.created_at,
                )
                for row in rows
            }
