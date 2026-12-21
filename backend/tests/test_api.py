from fastapi.testclient import TestClient
from app import main


def test_health():
    assert TestClient(main.app).get("/health").json() == {"status": "ok"}


def test_only_the_v4_api_remains():
    paths = {r.path for r in main.app.routes}
    assert {"/health", "/v4/chat", "/v4/publications", "/v4/usage", "/v4/feedback"} <= paths
    for gone in ("/chat", "/documents/upload", "/documents", "/ingestion/initialize", "/knowledge-bases", "/publications"):
        assert gone not in paths, gone


def test_v4_chat_needs_the_team_password(monkeypatch):
    monkeypatch.setattr(main, "load_config", lambda: {"TEAM_ACCESS_PASSWORD": "pw"})
    c = TestClient(main.app)
    assert c.post("/v4/chat", json={"question": "x?"}).status_code == 401
    assert c.post("/v4/chat", json={"question": "x?"}, auth=("researchos", "bad")).status_code == 401


def test_blank_question_is_rejected(monkeypatch):
    monkeypatch.setattr(main, "load_config", lambda: {"TEAM_ACCESS_PASSWORD": "pw"})
    r = TestClient(main.app).post("/v4/chat", json={"question": "   "}, auth=("researchos", "pw"))
    assert r.status_code == 422
