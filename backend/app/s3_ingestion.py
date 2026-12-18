from contextlib import closing
import hashlib
import os
import logging
import tempfile
from pathlib import Path
import boto3
from dotenv import dotenv_values
from pymongo import MongoClient, ReturnDocument
from .ingestion_v4 import ingest, VERSION

BASE = Path(__file__).resolve().parents[1]
log = logging.getLogger(__name__)

def s3_client(cfg):
    opts = {"region_name": cfg.get("AWS_REGION") or "ap-south-1"}
    for env, arg in [("AWS_ACCESS_KEY_ID","aws_access_key_id"),("AWS_SECRET_ACCESS_KEY","aws_secret_access_key"),("AWS_SESSION_TOKEN","aws_session_token")]:
        if cfg.get(env):
            opts[arg] = cfg[env]
    return boto3.client("s3", **opts)

def process_document(doc_id, kb):
    cfg = {**dotenv_values(BASE / ".env"), **os.environ}
    with MongoClient(cfg["MONGO_URI"], serverSelectionTimeoutMS=10000) as client:
        db = client[cfg.get("MONGO_DB") or "researchos"]
        scope = {"_id":doc_id,"knowledge_base_id":kb}
        record = db.document_uploads.find_one_and_update(
            dict(scope, processing_status={"$in":["pending","failed"]}),
            {"$set":{"processing_status":"extracting","embedded_chunks":0,"total_chunks":0,"error":None,"processing_version":VERSION}},
            return_document=ReturnDocument.AFTER)
        if not record:
            return
        def progress(**fields):
            db.document_uploads.update_one(scope, {"$set":fields})
        try:
            with closing(s3_client(cfg)) as s3:
                with closing(s3.get_object(Bucket=record["bucket"],Key=record["storage_key"])["Body"]) as body:
                    data=body.read(25*1024*1024+1)
            if len(data)>25*1024*1024 or hashlib.sha256(data).hexdigest()!=record["file_hash"]:
                raise ValueError("Stored PDF integrity check failed")
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/"document.pdf"
                path.write_bytes(data)
                progress(processing_status="chunking")
                ingest(db,cfg,path,record,doc_id,kb,progress)
        except Exception:
            log.exception("V4 upload ingestion failed for %s",doc_id)
            progress(processing_status="failed",error="Processing failed. Check backend logs and retry.")
