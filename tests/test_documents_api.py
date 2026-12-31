import uuid

from tests.conftest import Harness


def test_upload_txt_document(harness: Harness) -> None:
    response = harness.client.post(
        "/documents",
        files={"file": ("notes.txt", b"First sentence. Second sentence.", "text/plain")},
    )

    assert response.status_code == 201
    body = response.json()
    assert body["filename"] == "notes.txt"
    assert body["chunking_strategy"] == "sentence"
    assert body["chunk_count"] >= 1
    assert len(harness.vectors.chunks) == body["chunk_count"]

    listed = harness.client.get("/documents")
    assert listed.status_code == 200
    assert [document["id"] for document in listed.json()] == [body["id"]]

    fetched = harness.client.get(f"/documents/{body['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["filename"] == "notes.txt"


def test_upload_with_fixed_strategy(harness: Harness) -> None:
    response = harness.client.post(
        "/documents",
        files={"file": ("data.txt", b"a" * 120, "text/plain")},
        data={"strategy": "fixed", "chunk_size": 50, "chunk_overlap": 10},
    )

    assert response.status_code == 201
    assert response.json()["chunking_strategy"] == "fixed"
    assert response.json()["chunk_count"] == 3


def test_upload_rejects_tiny_chunk_size(harness: Harness) -> None:
    response = harness.client.post(
        "/documents",
        files={"file": ("data.txt", b"Some document text.", "text/plain")},
        data={"strategy": "fixed", "chunk_size": 1, "chunk_overlap": 0},
    )

    assert response.status_code == 422
    assert harness.client.get("/documents").json() == []


def test_upload_rejects_too_many_chunks(harness: Harness) -> None:
    response = harness.client.post(
        "/documents",
        files={"file": ("data.txt", b"word " * 100, "text/plain")},
        data={"strategy": "fixed", "chunk_size": 50, "chunk_overlap": 0},
    )

    assert response.status_code == 422
    assert "chunks" in response.json()["detail"]
    assert harness.client.get("/documents").json() == []


def test_upload_rejects_unsupported_extension(harness: Harness) -> None:
    response = harness.client.post(
        "/documents",
        files={"file": ("notes.md", b"# Notes", "text/markdown")},
    )

    assert response.status_code == 422


def test_upload_rejects_empty_file(harness: Harness) -> None:
    response = harness.client.post(
        "/documents",
        files={"file": ("empty.txt", b"", "text/plain")},
    )

    assert response.status_code == 422


def test_upload_rejects_textless_file(harness: Harness) -> None:
    response = harness.client.post(
        "/documents",
        files={"file": ("blank.txt", b"  \n\n  ", "text/plain")},
    )

    assert response.status_code == 422


def test_upload_rejects_oversized_file(harness: Harness) -> None:
    response = harness.client.post(
        "/documents",
        files={"file": ("big.txt", b"x" * 2048, "text/plain")},
    )

    assert response.status_code == 413


def test_get_missing_document_returns_404(harness: Harness) -> None:
    response = harness.client.get(f"/documents/{uuid.uuid4()}")

    assert response.status_code == 404


def test_delete_document_removes_vectors(harness: Harness) -> None:
    uploaded = harness.client.post(
        "/documents",
        files={"file": ("notes.txt", b"Some text worth storing.", "text/plain")},
    )
    document_id = uploaded.json()["id"]
    assert len(harness.vectors.chunks) == 1

    deleted = harness.client.delete(f"/documents/{document_id}")

    assert deleted.status_code == 204
    assert harness.vectors.chunks == {}
    assert harness.client.get(f"/documents/{document_id}").status_code == 404
    assert harness.client.get("/documents").json() == []
