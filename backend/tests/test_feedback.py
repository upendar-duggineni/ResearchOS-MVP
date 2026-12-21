import pytest
from fastapi.testclient import TestClient

from app import feedback_v4 as fb
import app.main as main


class FakeCollection:
    def __init__(self):
        self.rows = []

    def insert_one(self, doc):
        doc["_id"] = f"id{len(self.rows) + 1}"
        self.rows.append(doc)
        return type("R", (), {"inserted_id": doc["_id"]})()

    def find(self, query):
        out = [r for r in self.rows if all(r.get(k) == v for k, v in query.items())]
        return FakeCursor(out)


class FakeCursor(list):
    def sort(self, key, direction):
        return FakeCursor(sorted(self, key=lambda r: r[key], reverse=direction < 0))

    def limit(self, n):
        return FakeCursor(self[:n])


class FakeDb(dict):
    def __missing__(self, name):
        self[name] = FakeCollection()
        return self[name]


GOOD = {"question": "What targets matter in PAH?", "verdict": "claim_wrong", "claim_text": "Drug A cures PAH.", "claim_id": 2,
        "quotes": [{"quote": "Drug A reduced PVR in rats.", "pmid": "111"}], "comment": "overstated",
        "prompt_version": "v1", "format_version": "answer-format-2"}


def test_clean_keeps_what_a_test_case_needs_and_bounds_the_rest():
    rec = fb.clean(dict(GOOD, comment="x" * 5000, quotes=[{"quote": "q" * 5000, "pmid": "1"}] * 20), "kb1")
    assert rec["knowledge_base_id"] == "kb1" and rec["verdict"] == "claim_wrong" and rec["claim_id"] == 2
    assert len(rec["comment"]) == fb.MAX_COMMENT and len(rec["quotes"]) == fb.MAX_QUOTES
    assert all(len(q["quote"]) <= fb.MAX_QUOTE for q in rec["quotes"]) and rec["created_at"].endswith("+00:00")
    assert set(rec) == {"question", "claim_text", "claim_id", "quotes", "verdict", "comment", "knowledge_base_id",
                        "prompt_version", "format_version", "created_at"}      # no user identity, no keys


def test_clean_rejects_unusable_feedback():
    for bad in (dict(GOOD, verdict="nonsense"), dict(GOOD, question="  "), dict(GOOD, claim_text=""), "text", None):
        with pytest.raises(ValueError):
            fb.clean(bad, "kb1")
    assert fb.clean({"question": "q?", "verdict": "missing_topic", "comment": "Notch is missing"}, "kb1")["claim_text"] is None


def test_save_and_list_newest_first_and_per_knowledge_base():
    db = FakeDb()
    a = fb.clean(GOOD, "kb1")
    b = dict(fb.clean(dict(GOOD, verdict="other"), "kb1"), created_at="2999-01-01T00:00:00+00:00")
    fb.save(db, a); fb.save(db, b); fb.save(db, fb.clean(GOOD, "other_kb"))
    rows = fb.recent(db, "kb1")
    assert [r["verdict"] for r in rows] == ["other", "claim_wrong"] and all("_id" not in r and r["id"] for r in rows)
    assert [r["verdict"] for r in fb.recent(db, "kb1", verdict="claim_wrong")] == ["claim_wrong"]


def test_api_saves_validates_and_requires_the_team_password(monkeypatch):
    db = FakeDb()
    monkeypatch.setattr(main.retrieval_v4, "_db", lambda: db)
    monkeypatch.setattr(main.retrieval_v4, "kb_id", lambda: "kb1")
    monkeypatch.setattr(main, "load_config", lambda: {"TEAM_ACCESS_PASSWORD": "pw"})
    c = TestClient(main.app)
    assert c.post("/v4/feedback", json=GOOD).status_code == 401                          # no password
    ok = c.post("/v4/feedback", json=GOOD, auth=("researchos", "pw"))
    assert ok.status_code == 200 and ok.json()["saved"] is True and len(db["feedback_v4"].rows) == 1
    assert c.post("/v4/feedback", json=dict(GOOD, verdict="bad"), auth=("researchos", "pw")).status_code == 422
    listed = c.get("/v4/feedback", auth=("researchos", "pw")).json()
    assert len(listed) == 1 and listed[0]["claim_text"] == "Drug A cures PAH."
