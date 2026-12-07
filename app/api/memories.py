"""What a user can see and delete. Every query is scoped to the user in the path."""

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.orm import Session

from app.db.repository import MemoryRepository
from app.db.session import get_session
from app.models import Memory
from app.schemas.api import MemoriesDeleted
from app.schemas.memory import MemoryOut

router = APIRouter(prefix="/users/{user_id}/memories", tags=["memories"])


@router.get("", response_model=list[MemoryOut])
def list_memories(user_id: str, session: Session = Depends(get_session)) -> list[Memory]:
    """Everything stored about the user, including memories that have expired."""
    return MemoryRepository(session).list_for_user(user_id)


@router.delete("/{memory_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_memory(user_id: str, memory_id: int, session: Session = Depends(get_session)) -> Response:
    # Another user's memory id gives the same 404 as a missing one: nothing leaks.
    if not MemoryRepository(session).delete(user_id, memory_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Memory not found")
    session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete("", response_model=MemoriesDeleted)
def delete_all_memories(user_id: str, session: Session = Depends(get_session)) -> MemoriesDeleted:
    deleted = MemoryRepository(session).delete_all(user_id)
    session.commit()
    return MemoriesDeleted(deleted=deleted)
