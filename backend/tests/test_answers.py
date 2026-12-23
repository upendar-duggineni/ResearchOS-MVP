from fastapi.testclient import TestClient

from app import answers_v4 as av
import app.main as main
from test_feedback import FakeDb


class Db(FakeDb):
    pass


def _fake_find(self, query, projection=None):
    from test_feedback import FakeCursor
    rows = [{k: v for k, v in r.items() if not (projection and projection.get(k) == 0)}
            for r in self.rows if all(r.get(k) == v for k, v in query.items() if k != "_id")]
    return FakeCursor(rows)


def _patch(monkeypatch):
    from test_feedback import FakeCollection
    monkeypatch.setattr(FakeCollection, "find", _fake_find, raising=False)
    db = Db()
    monkeypatch.setattr(main.retrieval_v4, "_db", lambda: db)
    monkeypatch.setattr(main.retrieval_v4, "kb_id", lambda: "kb1")
    return db


RESULT = {"status": "supported", "claims": [{"id": 1, "text": "x"}], "prompt_version": "v1", "format_version": "f2"}


def test_save_keeps_the_answer_and_the_versions(monkeypatch):
    db = _patch(monkeypatch)
    out = main._remember("What matters in PAH?", dict(RESULT))
    row = db["answers_v4"].rows[0]
    assert out["answer_id"] == row["_id"] and row["question"] == "What matters in PAH?"
    assert row["claims"] == 1 and row["knowledge_base_id"] == "kb1" and row["result"]["status"] == "supported"
    assert set(row) == {"_id", "knowledge_base_id", "question", "status", "prompt_version", "format_version",
                        "claims", "result", "created_at"}                    # no user identity, no keys


def test_only_finished_answers_are_saved(monkeypatch):
    db = _patch(monkeypatch)
    for status in ("not_a_question", "insufficient_evidence"):
        assert "answer_id" not in main._remember("q", {"status": status})
    assert db["answers_v4"].rows == []


def test_a_failed_save_never_loses_the_answer(monkeypatch):
    def boom():
        raise RuntimeError("atlas down")
    monkeypatch.setattr(main.retrieval_v4, "_db", boom)
    assert main._remember("q", dict(RESULT)) == RESULT


def test_list_hides_the_body_and_bad_ids_are_404(monkeypatch):
    _patch(monkeypatch)
    main._remember("q1", dict(RESULT))
    monkeypatch.setattr(main, "load_config", lambda: {"TEAM_ACCESS_PASSWORD": "pw"})
    c = TestClient(main.app)
    c.auth = ("researchos", "pw")
    assert TestClient(main.app).get("/v4/answers").status_code == 401        # needs the team password
    rows = c.get("/v4/answers").json()
    assert len(rows) == 1 and "result" not in rows[0] and rows[0]["question"] == "q1"
    assert c.get("/v4/answers/not-an-id").status_code == 404
    assert c.delete("/v4/answers/not-an-id").status_code == 404


def test_browser_may_send_delete_across_origins():
    c = TestClient(main.app)
    r = c.options("/v4/answers/abc", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "DELETE"})
    assert r.status_code == 200 and "DELETE" in r.headers["access-control-allow-methods"]


def test_open_access_lets_visitors_in_but_keeps_admin_actions_locked(monkeypatch):
    _patch(monkeypatch)
    main._remember("q1", dict(RESULT))
    monkeypatch.setattr(main, "load_config", lambda: {"TEAM_ACCESS_PASSWORD": "pw", "OPEN_ACCESS": "on"})
    visitor = TestClient(main.app)
    assert visitor.get("/v4/answers").status_code == 200                 # history is open
    aid = visitor.get("/v4/answers").json()[0]["id"]
    assert visitor.delete(f"/v4/answers/{aid}").status_code == 401        # deleting needs the password
    assert visitor.post("/v4/cache/clear").status_code == 401
    assert visitor.get("/v4/feedback").status_code == 401                 # other people's feedback stays private
    assert visitor.delete(f"/v4/answers/{aid}", auth=("researchos", "pw")).status_code != 401   # admin passes the check
    monkeypatch.setattr(main, "load_config", lambda: {"TEAM_ACCESS_PASSWORD": "pw"})
    assert TestClient(main.app).get("/v4/answers").status_code == 401     # off by default
