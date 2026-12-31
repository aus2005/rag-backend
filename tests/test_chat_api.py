import json
from datetime import date, timedelta

from tests.conftest import Harness

POLICY_TEXT = (
    "The refund policy is thirty days. Customers can request a refund "
    "within thirty days of purchase."
)


def _upload_policy(harness: Harness) -> str:
    response = harness.client.post(
        "/documents",
        files={"file": ("policy.txt", POLICY_TEXT.encode(), "text/plain")},
    )
    assert response.status_code == 201
    document_id: str = response.json()["id"]
    return document_id


def _queue_chat(harness: Harness, reply: str) -> None:
    harness.llm.extraction_responses.append('{"is_booking": false}')
    harness.llm.responses.append(reply)


def test_chat_answers_from_uploaded_document(harness: Harness) -> None:
    document_id = _upload_policy(harness)
    _queue_chat(harness, "The refund policy is thirty days.")

    response = harness.client.post("/chat", json={"message": "What is the refund policy?"})

    assert response.status_code == 200
    body = response.json()
    assert body["reply"] == "The refund policy is thirty days."
    assert body["intent"] == "chat"
    assert body["booking"] is None
    assert body["sources"]
    assert body["sources"][0]["document_id"] == document_id
    assert body["sources"][0]["filename"] == "policy.txt"


def test_chat_keeps_multi_turn_history(harness: Harness) -> None:
    _queue_chat(harness, "The refund policy is thirty days.")
    first = harness.client.post("/chat", json={"message": "What is the refund policy?"})
    session_id = first.json()["session_id"]

    _queue_chat(harness, "You have thirty days to request one.")
    second = harness.client.post(
        "/chat",
        json={"session_id": session_id, "message": "How long do I have to request a refund?"},
    )

    assert second.status_code == 200
    assert second.json()["reply"] == "You have thirty days to request one."
    assert harness.embeddings.queries[-1] == (
        "What is the refund policy? How long do I have to request a refund?"
    )
    history = harness.memory.store[session_id]
    assert [(message.role, message.content) for message in history] == [
        ("user", "What is the refund policy?"),
        ("assistant", "The refund policy is thirty days."),
        ("user", "How long do I have to request a refund?"),
        ("assistant", "You have thirty days to request one."),
    ]

    completion_calls = [
        call
        for call in harness.llm.calls
        if not any("extract interview booking" in message.content for message in call)
    ]
    assert [(message.role, message.content) for message in completion_calls[1]] == [
        ("system", completion_calls[1][0].content),
        ("user", "What is the refund policy?"),
        ("assistant", "The refund policy is thirty days."),
        ("user", "How long do I have to request a refund?"),
    ]


def test_booking_completed_in_single_message(harness: Harness) -> None:
    interview_date = (date.today() + timedelta(days=7)).isoformat()
    harness.llm.extraction_responses.append(
        json.dumps(
            {
                "is_booking": True,
                "name": "Asha Rai",
                "email": "asha@example.com",
                "date": interview_date,
                "time": "10:00",
            }
        )
    )

    response = harness.client.post(
        "/chat",
        json={
            "message": (
                f"I would like to book an interview. I am Asha Rai, "
                f"email asha@example.com, on {interview_date} at 10:00."
            )
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["intent"] == "booking"
    assert body["booking"] == {
        "name": "Asha Rai",
        "email": "asha@example.com",
        "date": interview_date,
        "time": "10:00:00",
    }

    bookings = harness.client.get("/bookings").json()
    assert len(bookings) == 1
    assert bookings[0]["session_id"] == body["session_id"]
    assert bookings[0]["name"] == "Asha Rai"
    assert bookings[0]["email"] == "asha@example.com"
    assert bookings[0]["date"] == interview_date
    assert bookings[0]["time"] == "10:00:00"


def test_booking_details_gathered_across_turns(harness: Harness) -> None:
    interview_date = (date.today() + timedelta(days=3)).isoformat()
    harness.llm.extraction_responses.append(
        json.dumps(
            {
                "is_booking": True,
                "name": "Asha Rai",
                "email": None,
                "date": None,
                "time": None,
            }
        )
    )
    first = harness.client.post(
        "/chat", json={"message": "I want to book an interview. My name is Asha Rai."}
    )

    assert first.json()["intent"] == "booking_incomplete"
    assert "email" in first.json()["reply"]
    assert harness.client.get("/bookings").json() == []

    harness.llm.extraction_responses.append(
        json.dumps(
            {
                "is_booking": True,
                "name": "Asha Rai",
                "email": "asha@example.com",
                "date": interview_date,
                "time": "14:30",
            }
        )
    )
    second = harness.client.post(
        "/chat",
        json={
            "session_id": first.json()["session_id"],
            "message": f"asha@example.com, {interview_date} at 14:30",
        },
    )

    assert second.json()["intent"] == "booking"
    bookings = harness.client.get("/bookings").json()
    assert len(bookings) == 1
    assert bookings[0]["time"] == "14:30:00"


def test_booking_with_invalid_email_is_not_saved(harness: Harness) -> None:
    interview_date = (date.today() + timedelta(days=7)).isoformat()
    harness.llm.extraction_responses.append(
        json.dumps(
            {
                "is_booking": True,
                "name": "Asha Rai",
                "email": "not-an-email",
                "date": interview_date,
                "time": "10:00",
            }
        )
    )

    response = harness.client.post("/chat", json={"message": "Book an interview for Asha Rai"})

    assert response.json()["intent"] == "booking_incomplete"
    assert "email" in response.json()["reply"]
    assert harness.client.get("/bookings").json() == []


def test_booking_with_past_date_is_not_saved(harness: Harness) -> None:
    past_date = (date.today() - timedelta(days=1)).isoformat()
    harness.llm.extraction_responses.append(
        json.dumps(
            {
                "is_booking": True,
                "name": "Asha Rai",
                "email": "asha@example.com",
                "date": past_date,
                "time": "10:00",
            }
        )
    )

    response = harness.client.post("/chat", json={"message": "Book an interview"})

    assert response.json()["intent"] == "booking_incomplete"
    assert "date" in response.json()["reply"]
    assert harness.client.get("/bookings").json() == []


def test_clear_chat_session(harness: Harness) -> None:
    _queue_chat(harness, "Hello, how can I help?")
    created = harness.client.post("/chat", json={"message": "Hi"})
    session_id = created.json()["session_id"]
    assert harness.memory.store[session_id]

    cleared = harness.client.delete(f"/chat/{session_id}")

    assert cleared.status_code == 204
    assert session_id not in harness.memory.store


def test_blank_message_is_rejected(harness: Harness) -> None:
    response = harness.client.post("/chat", json={"message": "   "})

    assert response.status_code == 422
