"""Generated answers kept in MongoDB Atlas (collection answers_v4), never on local disk.

Every answer the pipeline produces is saved so a researcher can reopen it later without another model call.
This is a history, not a cache: a new question always runs the full pipeline. No keys, passwords or user identities
are stored."""
from datetime import datetime, timezone

from bson import ObjectId
from bson.errors import InvalidId

COLLECTION = "answers_v4"
MAX_QUESTION = 4000


def save(db, knowledge_base_id, question, result):
    """Store one finished answer and return its id as text."""
    record = {
        "knowledge_base_id": knowledge_base_id,
        "question": " ".join(str(question).split())[:MAX_QUESTION],
        "status": result.get("status"),
        "prompt_version": result.get("prompt_version"),
        "format_version": result.get("format_version"),
        "claims": len(result.get("claims") or []),
        "result": result,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return str(db[COLLECTION].insert_one(record).inserted_id)


def recent(db, knowledge_base_id, limit=50):
    """Newest first, without the large result body."""
    rows = (db[COLLECTION].find({"knowledge_base_id": knowledge_base_id}, {"result": 0})
            .sort("created_at", -1).limit(max(1, min(int(limit), 200))))
    return [{**{k: v for k, v in r.items() if k != "_id"}, "id": str(r["_id"])} for r in rows]


def _oid(answer_id):
    try:
        return ObjectId(answer_id)
    except (InvalidId, TypeError):
        return None


def get(db, knowledge_base_id, answer_id):
    oid = _oid(answer_id)
    row = db[COLLECTION].find_one({"_id": oid, "knowledge_base_id": knowledge_base_id}) if oid else None
    if not row:
        return None
    return {**{k: v for k, v in row.items() if k != "_id"}, "id": str(row["_id"])}


def delete(db, knowledge_base_id, answer_id):
    oid = _oid(answer_id)
    return bool(oid) and db[COLLECTION].delete_one({"_id": oid, "knowledge_base_id": knowledge_base_id}).deleted_count == 1
