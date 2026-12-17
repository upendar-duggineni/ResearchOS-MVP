from types import SimpleNamespace
from fastapi.testclient import TestClient
from app import main

def test_health():
    assert TestClient(main.app).get("/health").json() == {"status":"ok"}

def test_chat_scope_and_mode(monkeypatch):
    db = SimpleNamespace(knowledge_bases=SimpleNamespace(find_one=lambda q: {"_id":"kb"} if q["_id"]=="kb" else None),
                         publications_v2=SimpleNamespace(count_documents=lambda q: 1 if q["_id"]["$in"]==["doc"] else 0))
    calls = []
    def fake_ask(*args, **kwargs):
        calls.append((args,kwargs))
        return {"status":"supported","answer":"test","claims":[]}
    monkeypatch.setattr(main,"ask",fake_ask)
    main.app.dependency_overrides[main.get_db] = lambda: db
    main.app.dependency_overrides[main.require_team] = lambda: None
    try:
        client = TestClient(main.app)
        body = {"question":"test","knowledge_base_id":"kb","document_ids":["doc"],"mode":"adaptive"}
        assert client.post("/chat",json=body).status_code == 200
        assert calls == [(("test","kb"),{"document_ids":["doc"],"use_memory":False,"adaptive":False})]
        assert client.post("/chat",json=dict(body,knowledge_base_id="missing")).status_code == 404
        assert client.post("/chat",json=dict(body,document_ids=["other"])).status_code == 422
        assert client.post("/chat",json=dict(body,document_ids=[])).status_code == 422
        assert client.post("/chat",json=dict(body,question=" ")).status_code == 422
        assert len(calls)==1
    finally:
        main.app.dependency_overrides.clear()
