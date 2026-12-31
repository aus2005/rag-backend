from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.dependencies import get_booking_repository
from app.repositories.bookings import BookingRepository
from app.schemas.chat import BookingResponse

router = APIRouter(prefix="/bookings", tags=["bookings"])


@router.get("", response_model=list[BookingResponse])
async def list_bookings(
    repository: Annotated[BookingRepository, Depends(get_booking_repository)],
    session_id: str | None = None,
) -> list[BookingResponse]:
    bookings = await repository.list(session_id)
    return [BookingResponse.model_validate(booking) for booking in bookings]
