from pathlib import Path
import logging
import os
import secrets
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import dotenv_values
from . import retrieval_v4
from . import usage_v4

BASE = Path(__file__).resolve().parents[1]
app = FastAPI(title="ResearchOS", version="0.4.0")
app.add_middleware(CORSMiddleware, allow_origins=[x.strip().rstrip("/") for x in os.getenv("CORS_ORIGINS","http://localhost:5173,http://127.0.0.1:5173").split(",") if x.strip()], allow_methods=["GET","POST","DELETE"], allow_headers=["*"])
log = logging.getLogger(__name__)

def load_config():
    return {**dotenv_values(BASE / ".env"), **os.environ}

basic = HTTPBasic(auto_error=False)

def _check_password(credentials):
    cfg = load_config()
    password = cfg.get("TEAM_ACCESS_PASSWORD")
    if not password:
        if cfg.get("APP_ENV") == "production" or cfg.get("RENDER"):
            raise HTTPException(503,"Team access is not configured")
        return
    if credentials is None or not secrets.compare_digest(credentials.username.encode(),b"researchos") or not secrets.compare_digest(credentials.password.encode(),password.encode()):
        raise HTTPException(401,"Team authentication required",headers={"WWW-Authenticate":"Basic"})

def open_access(cfg):
    """OPEN_ACCESS=on: anyone with the link can ask questions and read saved answers without a password."""
    return str(cfg.get("OPEN_ACCESS") or "").strip().lower() in ("on", "1", "true", "yes")

def require_team(credentials: HTTPBasicCredentials | None = Depends(basic)):
    """Asking, reading publications, feedback and saved answers. Open to everyone when OPEN_ACCESS is on."""
    if open_access(load_config()):
        return
    _check_password(credentials)

def require_admin(credentials: HTTPBasicCredentials | None = Depends(basic)):
    """Deleting saved answers, clearing the cache and reading all feedback: always needs the team password."""
    _check_password(credentials)

@app.on_event("startup")
def warm_up():
    """Load the keyword index and publication map in the background so the first question is not slow."""
    import threading
    def go():
        try:
            retrieval_v4.publications()
        except Exception:
            log.exception("V4 warm-up failed (will retry on first question)")
    threading.Thread(target=go, daemon=True).start()

@app.get("/", include_in_schema=False)
def root():
    return {"service":"ResearchOS API","status":"ok","docs":"/docs","health":"/health",
            "ui":"http://localhost:5173"}

@app.api_route("/health", methods=["GET","HEAD"])
def health():
    return {"status":"ok"}

@app.get("/v4/publications", dependencies=[Depends(require_team)])
def v4_publications():
    return [{"publication_id": pid, "pmid": pmid, "filename": f"{pmid}.pdf"}
            for pid, pmid in sorted(retrieval_v4.publications().items(), key=lambda x: x[1])]

@app.get("/v4/usage", dependencies=[Depends(require_team)])
def v4_usage():
    """Today's token use, the daily limit (V4_DAILY_TOKEN_LIMIT) and the average cost per answer."""
    return dict(usage_v4.summary_today(retrieval_v4.cfg()), cached_answers=len(usage_v4.CACHE))

@app.post("/v4/cache/clear", dependencies=[Depends(require_admin)])
def v4_cache_clear():
    """Forget all saved answers (e.g. after changing prompts, settings or data)."""
    return {"cleared": usage_v4.CACHE.clear()}

def _remember(question, result):
    """Save a finished answer to Atlas. A failed save never loses the answer the researcher is waiting for."""
    from . import answers_v4
    if not isinstance(result, dict) or result.get("status") != "supported":
        return result
    try:
        return {**result, "answer_id": answers_v4.save(retrieval_v4._db(), retrieval_v4.kb_id(), question, result)}
    except Exception:
        log.exception("could not save answer")
        return result

class V4Question(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    pmids: list[str] | None = Field(default=None, max_length=50)
    history: list[dict] | None = Field(default=None, max_length=6)

@app.post("/v4/chat", dependencies=[Depends(require_team)])
def v4_chat(body: V4Question):
    """Cited, evidence-grounded answer over the V4 knowledge base (text, tables, figures)."""
    from .answer_v4 import answer_question
    question = body.question.strip()
    if not question:
        raise HTTPException(422, "Question cannot be blank")
    pub_ids = None
    if body.pmids:
        by_pmid = {v: k for k, v in retrieval_v4.publications().items()}
        unknown = [p for p in body.pmids if p not in by_pmid]
        if unknown:
            raise HTTPException(422, f"Unknown PMIDs: {unknown}")
        pub_ids = [by_pmid[p] for p in body.pmids]
    try:
        result = answer_question(question, publication_ids=pub_ids, history=body.history)
        return _remember(question, result)
    except usage_v4.BudgetExceeded as exc:
        log.warning("daily token limit reached")
        raise HTTPException(429, str(exc))
    except Exception as exc:
        text = str(exc)
        if "RESOURCE_EXHAUSTED" in text or "spending cap" in text or "429" in text[:40]:
            log.error("LLM provider quota/spend cap reached")
            raise HTTPException(503, "The AI provider's usage limit has been reached (Gemini monthly spending cap). Raise the cap at aistudio.google.com/spend or use a key from another project, then try again.")
        if "PERMISSION_DENIED" in text or "UNAUTHENTICATED" in text or "401" in text[:60] or "403" in text[:60]:
            log.error("LLM provider rejected the API key")
            raise HTTPException(503, "The AI provider rejected the API key. Check GEMINI_API_KEY (or ANTHROPIC_API_KEY) in backend/.env and billing for that project.")
        log.exception("V4 question answering failed")
        raise HTTPException(502, "Question answering failed; check backend configuration and provider availability")

class FeedbackBody(BaseModel):
    question: str = Field(max_length=2000)
    verdict: str = Field(max_length=40)
    claim_text: str | None = Field(default=None, max_length=5000)
    claim_id: int | None = None
    quotes: list[dict] | None = Field(default=None, max_length=10)
    comment: str | None = Field(default=None, max_length=5000)
    prompt_version: str | None = Field(default=None, max_length=40)
    format_version: str | None = Field(default=None, max_length=80)

@app.post("/v4/feedback", dependencies=[Depends(require_team)])
def v4_feedback(body: FeedbackBody):
    """A researcher marks a claim, a quote or a missing topic. Stored in Atlas (feedback_v4), not on local disk."""
    from . import feedback_v4
    try:
        record = feedback_v4.clean(body.model_dump(), retrieval_v4.kb_id())
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    try:
        return {"saved": True, "id": feedback_v4.save(retrieval_v4._db(), record)}
    except Exception:
        log.exception("could not save feedback")
        raise HTTPException(503, "Feedback could not be saved right now")

@app.get("/v4/feedback", dependencies=[Depends(require_admin)])
def v4_feedback_list(limit: int = 100, verdict: str | None = None):
    """Recent feedback for the active knowledge base, newest first (to build regression test cases)."""
    from . import feedback_v4
    return feedback_v4.recent(retrieval_v4._db(), retrieval_v4.kb_id(), limit, verdict)

@app.get("/v4/answers", dependencies=[Depends(require_team)])
def v4_answers(limit: int = 50):
    """Saved answers for the active knowledge base, newest first (no answer bodies)."""
    from . import answers_v4
    return answers_v4.recent(retrieval_v4._db(), retrieval_v4.kb_id(), limit)

@app.get("/v4/answers/{answer_id}", dependencies=[Depends(require_team)])
def v4_answer(answer_id: str):
    from . import answers_v4
    row = answers_v4.get(retrieval_v4._db(), retrieval_v4.kb_id(), answer_id)
    if not row:
        raise HTTPException(404, "Saved answer not found")
    return {**row["result"], "answer_id": row["id"]}

@app.delete("/v4/answers/{answer_id}", dependencies=[Depends(require_admin)])
def v4_answer_delete(answer_id: str):
    from . import answers_v4
    if not answers_v4.delete(retrieval_v4._db(), retrieval_v4.kb_id(), answer_id):
        raise HTTPException(404, "Saved answer not found")
    return {"deleted": True}
