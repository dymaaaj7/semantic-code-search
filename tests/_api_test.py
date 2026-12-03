from collections.abc import Iterator
from http import HTTPStatus
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from .conftest import SAMPLE_FILES
from semantic_code_search import CodeIndex, create_app


@pytest.fixture
def client(code_index: CodeIndex, repo: Path) -> Iterator[TestClient]:
    with TestClient(create_app(code_index, default_repo=repo)) as c:
        yield c


def test_health_before_indexing(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["entities"] == 0


def test_index_then_search(client: TestClient) -> None:
    stats = client.post("/index", json={}).json()
    assert stats["files_indexed"] == SAMPLE_FILES

    response = client.post("/search", json={"query": "verify password"})
    assert response.status_code == HTTPStatus.OK
    results = response.json()["results"]
    assert results[0]["entity"]["qualified_name"] == "verify_password"
    assert "code" in results[0]["entity"]
    assert -1 <= results[0]["score"] <= 1


def test_search_filters(client: TestClient) -> None:
    client.post("/index", json={})
    results = client.post(
        "/search",
        json={"query": "cart", "kind": "class", "limit": 10},
    ).json()["results"]
    assert {r["entity"]["kind"] for r in results} == {"class"}


def test_search_validation(client: TestClient) -> None:
    for body in [
        {"query": ""},
        {"query": "x", "limit": 0},
        {"query": "x", "kind": "x"},
    ]:
        response = client.post("/search", json=body)
        assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY, body


def test_get_and_find_entities(client: TestClient) -> None:
    client.post("/index", json={})
    [cart] = client.get("/entities", params={"name": "Cart"}).json()
    entity = client.get(f"/entities/{cart['id']}").json()
    assert entity["signature"] == "class Cart"
    assert client.get("/entities/999999").status_code == HTTPStatus.NOT_FOUND


def test_index_bad_path(client: TestClient, tmp_path: Path) -> None:
    response = client.post(
        "/index",
        json={"repo_path": str(tmp_path / "missing")},
    )
    assert response.status_code == HTTPStatus.BAD_REQUEST


def test_index_without_any_repo(code_index: CodeIndex) -> None:
    with TestClient(create_app(code_index)) as c:
        assert c.post("/index", json={}).status_code == HTTPStatus.BAD_REQUEST
