from datetime import UTC, datetime, timedelta

import jwt
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.ml.topics import TOPICS

MUSIC = (
    "В 1901 году в Большом зале консерватории прошёл первый симфонический концерт. "
    "Здесь выступали Рахманинов и Скрябин, а оркестром дирижировал Сафонов."
)
SPORT = "На стадионе прошёл финал чемпионата по футболу, матч смотрели семьдесят тысяч болельщиков."


def forward(client, text):
    response = client.post("/forward", json={"text": text})
    assert response.status_code == 200
    return response.json()


def test_info(client):
    response = client.get("/info")
    assert response.status_code == 200
    body = response.json()
    assert "AI-гид" in body["name"]
    assert body["description"]
    assert body["model"]["version"] == "textcnn-v1"
    assert [t["name"] for t in body["model"]["topics"]] == list(TOPICS)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_forward_returns_topics_and_saves_them(client):
    body = forward(client, MUSIC)
    assert body["model_version"] == "textcnn-v1"
    assert "музыка" in body["topics"]
    assert "спорт" not in body["topics"]
    assert body["truncated"] is False
    assert {s["topic"] for s in body["scores"]} == set(TOPICS)
    assert body["topics"] == [s["topic"] for s in body["scores"] if s["selected"]]

    saved = client.get(f"/history/{body['id']}").json()
    assert saved == {**body, "text": MUSIC}


def test_forward_marks_long_text_as_truncated(client):
    assert forward(client, "храм " * 161)["truncated"] is True


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"text": ""},
        {"text": "   "},
        {"text": 5},
        {"text": "only english"},
        {"text": "храм\x00"},
        {"text": "а" * 10_001},
        {"text": MUSIC, "extra": 1},
    ],
)
def test_forward_rejects_bad_input(client, payload):
    assert client.post("/forward", json=payload).status_code == 422
    assert client.get("/history").json()["total"] == 0


def test_broken_unicode_is_a_validation_error(client):
    body = b'{"text": "\\u0445\\u0440\\u0430\\u043c \\ud800"}'
    response = client.post("/forward", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_history_item_not_found(client):
    assert client.get("/history/999").status_code == 404


def test_history_pages_have_no_gaps_or_repeats(client):
    ids = [forward(client, MUSIC)["id"] for _ in range(5)]
    first = client.get("/history", params={"limit": 2, "offset": 0}).json()
    second = client.get("/history", params={"limit": 2, "offset": 2}).json()
    third = client.get("/history", params={"limit": 2, "offset": 4}).json()
    assert first["total"] == 5
    assert [len(p["items"]) for p in (first, second, third)] == [2, 2, 1]
    assert [i["id"] for p in (first, second, third) for i in p["items"]] == sorted(ids, reverse=True)


def test_history_filter_is_applied_before_paging(client):
    music_ids = []
    for _ in range(3):
        music_ids.append(forward(client, MUSIC)["id"])
        forward(client, SPORT)
    page = client.get("/history", params={"topic": "музыка", "limit": 2}).json()
    assert page["total"] == 3
    assert [i["id"] for i in page["items"]] == music_ids[:0:-1]
    assert all("музыка" in i["topics"] for i in page["items"])

    assert client.get("/history", params={"model_version": "textcnn-v1"}).json()["total"] == 6


def test_history_without_matches_is_empty(client):
    forward(client, MUSIC)
    response = client.get("/history", params={"model_version": "no-such-model"})
    assert response.status_code == 200
    assert response.json()["items"] == []


@pytest.mark.parametrize("params", [{"limit": 0}, {"limit": -1}, {"offset": -1}, {"topic": "кулинария"}])
def test_history_rejects_bad_params(client, params):
    assert client.get("/history", params=params).status_code == 422


def test_token_contains_user_id_and_expiration(client, auth_headers):
    token = auth_headers["Authorization"].removeprefix("Bearer ")
    payload = jwt.decode(token, options={"verify_signature": False})
    assert payload["sub"] == "1"
    assert payload["exp"] > datetime.now(UTC).timestamp()


@pytest.mark.parametrize("username, password", [("test-admin", "wrong-password"), ("nobody", "test-password")])
def test_wrong_credentials(client, username, password):
    assert client.post("/auth/token", data={"username": username, "password": password}).status_code == 401


def make_token(secret="test-secret-test-secret-test-secret", **claims):
    payload = {"sub": "1", "exp": datetime.now(UTC) + timedelta(minutes=5), **claims}
    return jwt.encode({k: v for k, v in payload.items() if v is not None}, secret, algorithm="HS256")


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer not-a-token"},
        {"Authorization": f"Bearer {make_token(secret='another-secret-another-secret-123')}"},
        {"Authorization": f"Bearer {make_token(exp=datetime.now(UTC) - timedelta(minutes=1))}"},
        {"Authorization": f"Bearer {make_token(exp=None)}"},
        {"Authorization": f"Bearer {make_token(sub='999')}"},
    ],
    ids=["нет токена", "мусор", "чужая подпись", "просрочен", "без срока", "нет пользователя"],
)
def test_delete_without_valid_token_keeps_data(client, headers):
    forward(client, MUSIC)
    before = client.get("/history").json()
    assert client.delete("/history", headers=headers).status_code == 401
    assert client.get("/history").json() == before


def test_history_and_deletion_survive_restart(client, auth_headers):
    saved = forward(client, MUSIC)
    with TestClient(create_app()) as restarted:
        assert restarted.get("/history").json()["items"][0]["id"] == saved["id"]
        response = restarted.delete("/history", headers=auth_headers)
        assert response.status_code == 200
        assert response.json() == {"deleted": 1}
    with TestClient(create_app()) as restarted:
        assert restarted.get("/history").json()["total"] == 0
        assert restarted.get(f"/history/{saved['id']}").status_code == 404


def test_stats_measures_only_forward(client, monkeypatch):
    empty = client.get("/stats")
    assert empty.status_code == 200
    assert empty.json() == {"total_calls": 0, "sample_size": 0, "p50_ms": None, "p95_ms": None}

    ticks = iter([1.0, 1.125, 2.0, 2.375])
    monkeypatch.setattr("app.main.perf_counter", lambda: next(ticks))
    forward(client, MUSIC)
    assert client.post("/forward", json={}).status_code == 422
    assert client.get("/health").status_code == 200
    assert client.get("/stats").json() == {"total_calls": 2, "sample_size": 2, "p50_ms": 250.0, "p95_ms": 362.5}
