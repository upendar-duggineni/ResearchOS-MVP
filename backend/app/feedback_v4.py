"""Researcher feedback on answers, kept in MongoDB Atlas (collection feedback_v4), never on local disk.

A researcher marks a claim, a quote or a missing topic. Each record keeps what is needed to turn it into a regression
test later: the question, the claim text, a few of its quotes with PMIDs, the verdict and an optional comment. No keys,
passwords or user identities are stored. Sizes are bounded so the endpoint cannot be used to fill the database."""
from datetime import datetime, timezone

VERDICTS = {
    "claim_wrong": "The claim is wrong",
    "quote_does_not_support": "The quote does not support the claim",
    "missing_topic": "Something important is missing",
    "answer_good": "Correct and useful",
    "other": "Other problem",
}
MAX_QUESTION, MAX_CLAIM, MAX_COMMENT, MAX_QUOTE, MAX_QUOTES = 500, 1500, 1000, 600, 5
COLLECTION = "feedback_v4"


def _text(value, limit):
    return " ".join(value.split())[:limit] if isinstance(value, str) else ""


def clean(payload, knowledge_base_id):
    """Validate and bound one feedback record. Raises ValueError with a short reason for unusable input."""
    if not isinstance(payload, dict):
        raise ValueError("feedback must be an object")
    verdict = payload.get("verdict")
    if verdict not in VERDICTS:
        raise ValueError("verdict must be one of: " + ", ".join(VERDICTS))
    question = _text(payload.get("question"), MAX_QUESTION)
    if not question:
        raise ValueError("question is required")
    claim = _text(payload.get("claim_text"), MAX_CLAIM)
    if verdict in ("claim_wrong", "quote_does_not_support") and not claim:
        raise ValueError("claim_text is required for this verdict")
    quotes = []
    for q in (payload.get("quotes") or [])[:MAX_QUOTES]:
        if isinstance(q, dict) and _text(q.get("quote"), 1):
            quotes.append({"quote": _text(q.get("quote"), MAX_QUOTE), "pmid": _text(q.get("pmid"), 20) or None})
    claim_id = payload.get("claim_id")
    return {
        "question": question, "claim_text": claim or None,
        "claim_id": claim_id if isinstance(claim_id, int) and 0 < claim_id < 1000 else None,
        "quotes": quotes, "verdict": verdict, "comment": _text(payload.get("comment"), MAX_COMMENT) or None,
        "knowledge_base_id": knowledge_base_id,
        "prompt_version": _text(payload.get("prompt_version"), 20) or None,
        "format_version": _text(payload.get("format_version"), 40) or None,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def save(db, record):
    """Insert into Atlas and return the new record's id as text."""
    return str(db[COLLECTION].insert_one(dict(record)).inserted_id)


def recent(db, knowledge_base_id, limit=100, verdict=None):
    query = {"knowledge_base_id": knowledge_base_id}
    if verdict in VERDICTS:
        query["verdict"] = verdict
    rows = db[COLLECTION].find(query).sort("created_at", -1).limit(max(1, min(int(limit), 500)))
    return [{**{k: v for k, v in r.items() if k != "_id"}, "id": str(r["_id"])} for r in rows]
