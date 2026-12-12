"""Workspace routes: create, list, and fetch with 404 tenant isolation."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status

from documind.api.deps import ActiveWorkspace, CurrentUser, DbSession, verify_csrf_origin
from documind.api.schemas import CreateWorkspaceRequest, WorkspaceResponse
from documind.domain.models import WorkspaceDTO
from documind.services.workspace_service import WorkspaceService
from documind.storage.repositories import WorkspaceRepository

router = APIRouter(prefix="/workspaces", tags=["workspaces"])


def _to_workspace_response(ws: WorkspaceDTO) -> WorkspaceResponse:
    return WorkspaceResponse(
        id=ws.id,
        owner_id=ws.owner_id,
        name=ws.name,
        index_version=ws.index_version,
        role=ws.role,
        created_at=ws.created_at,
    )


@router.post(
    "",
    response_model=WorkspaceResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(verify_csrf_origin)],
)
async def create_workspace(
    body: CreateWorkspaceRequest,
    current_user: CurrentUser,
    session: DbSession,
) -> WorkspaceResponse:
    """Create a workspace owned by the authenticated user."""
    service = WorkspaceService(WorkspaceRepository(session))
    ws = await service.create_workspace(owner_id=current_user.id, name=body.name)
    return _to_workspace_response(ws)


@router.get("", response_model=list[WorkspaceResponse])
async def list_workspaces(
    current_user: CurrentUser,
    session: DbSession,
) -> list[WorkspaceResponse]:
    """List workspaces where the authenticated user is a member."""
    service = WorkspaceService(WorkspaceRepository(session))
    workspaces = await service.list_workspaces(user_id=current_user.id)
    return [_to_workspace_response(ws) for ws in workspaces]


@router.get("/{workspace_id}", response_model=WorkspaceResponse)
async def get_workspace(
    workspace: ActiveWorkspace,
) -> WorkspaceResponse:
    """Fetch a workspace by ID; returns 404 if absent or not a member."""
    return _to_workspace_response(workspace)
