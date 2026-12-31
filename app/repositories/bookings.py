import uuid
from datetime import date, time

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Booking


class BookingRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        *,
        session_id: str,
        name: str,
        email: str,
        interview_date: date,
        interview_time: time,
    ) -> Booking:
        booking = Booking(
            session_id=session_id,
            name=name,
            email=email,
            interview_date=interview_date,
            interview_time=interview_time,
        )
        self._session.add(booking)
        await self._session.flush()
        await self._session.commit()
        return booking

    async def list(self, session_id: str | None = None) -> list[Booking]:
        stmt = select(Booking).order_by(Booking.created_at.desc())
        if session_id is not None:
            stmt = stmt.where(Booking.session_id == session_id)
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def get(self, booking_id: uuid.UUID) -> Booking | None:
        result = await self._session.execute(select(Booking).where(Booking.id == booking_id))
        return result.scalar_one_or_none()
