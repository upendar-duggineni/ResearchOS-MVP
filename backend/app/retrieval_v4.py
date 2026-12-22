"""V4 retrieval over researchos_mvp: text, table and image collections.

Hybrid = Atlas vector search per collection + local BM25 (no extra Atlas search
indexes needed), fused with reciprocal rank fusion. Cross-document
relationships from relationships_v4 are attached as related evidence.
"""
import math
import os
from concurrent.futures import ThreadPoolExecutor
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from dotenv import dotenv_values
from google import genai
from google.genai import types
from pymongo import MongoClient

BASE = Path(__file__).resolve().parents[1]
COLLECTIONS = {"text_v4": "text_vector_index",
               "tables_v4": "tables_vector_index",
               "images_v4": "images_vector_index"}
CROSS_KIND = "cross_document_combined"  # blends papers; not citable to one publication
TOKEN = re.compile(r"[a-z0-9][a-z0-9\-β]*", re.I)
STOP = set("the of and in to a is for with on by as an are was were be at or from that this these those it its which".split())


AUTHOR_LIST = re.compile(r"\b[A-Z][A-Za-z\u00c0-\u017f'\-]+ [A-Z]{1,3}(?:,|\.(?:\s|$))")
JOURNAL_REF = re.compile(r"\b(?:19|20)\d{2}\s*;\s*\d+|\b\d{4};\d+[:(]|\bdoi:|\bdoi\.org|\bet al\.,?\s+[A-Z][\w ]+\.\s*(?:19|20)\d{2}")
BOILERPLATE = re.compile(r"^\s*(?:all authors\b|the authors? (?:declare|have no|report)|conflicts? of interest|competing interests?|"
                         r"declaration of|funding\b|acknowledg|author contributions?|data availability|ethics|"
                         r"supplementary (?:data|material)|this (?:article|work) is licensed|open access|copyright|correspondence)", re.I)


ABBR_SEGMENT = re.compile(r"\s*[^\s,;]{2,12},\s+\S")                       # "ERA, endothelin receptor antagonist"
ABBR_ROW = re.compile(r"^[A-Za-z0-9\-/]{2,10}\s+[A-Z][a-z]+(?:[\s\-][a-z]+){1,6}$")  # table row "ERA Endothelin receptor antagonist"
TOC_LEADER = re.compile(r"\.{4,}\s*\d|(?:\.\s){5,}\d")                       # contents line "6.3.3 Calcium channel blockers ..... 3663"


def is_glossary(text):
    """True for text that only LISTS names and cannot support a scientific claim: an abbreviation list, an
    abbreviation table row, a contents line, or a chain of headings. Structural patterns only, no domain terms."""
    t = (text or "").strip()
    if not t:
        return False
    segments = [s for s in t.split(";") if s.strip()]
    if len(segments) >= 4 and ABBR_SEGMENT.match(segments[0]) and sum(bool(ABBR_SEGMENT.match(s)) for s in segments) >= 0.7 * len(segments):
        return True                                                       # abbreviation list
    if TOC_LEADER.search(t):
        return True                                                       # table of contents
    if len(t) < 70 and ABBR_ROW.match(t) and re.search(r"[A-Z]{2}", t.split()[0]):
        return True                                                       # abbreviation table row
    if t.count(" \u00b7 ") >= 4 and not re.search(r"[.!?]\s+[A-Z]", t):
        return True                                                       # breadcrumb or heading chain
    return False


def is_noise(d):
    """Reference-list entries, publication boilerplate and glossary-type text (abbreviation lists, contents lines,
    heading chains). Conservative: other tables and figure captions are never filtered."""
    t = d.get("text") or ""
    if is_glossary(t):
        return True
    if d.get("kind") != "scientific_prose":
        return False
    if BOILERPLATE.match(t) and len(t.split()) < 120:
        return True
    if len(AUTHOR_LIST.findall(t)) >= 5 or len(JOURNAL_REF.findall(t)) >= 3:
        return True
    if len(t.split()) < 12:
        return True
    return False


def cfg():
    return {**dotenv_values(BASE / ".env"), **os.environ}


@lru_cache(maxsize=1)
def _db():
    c = cfg()
    uri = c.get("MONGODB_URI") or c.get("MONGO_URI")
    if not uri:
        raise RuntimeError("MONGODB_URI is not configured")
    return MongoClient(uri, serverSelectionTimeoutMS=15000)[c.get("V4_DB") or "researchos_mvp"]


def kb_id():
    return cfg().get("V4_KNOWLEDGE_BASE_ID") or "research_mvp_18"


def tokens(text):
    return [t.lower() for t in TOKEN.findall(text) if t.lower() not in STOP]


class _Bm25:
    """In-memory BM25 over chunk text (~3k chunks; loaded once, no embeddings)."""
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.tf = [Counter(tokens(d["text"])) for d in docs]
        self.len = [sum(t.values()) or 1 for t in self.tf]
        self.avg = sum(self.len) / max(len(docs), 1)
        df = Counter(w for t in self.tf for w in t)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + .5) / (f + .5)) for w, f in df.items()}

    def search(self, query, limit, allowed=None):
        q = set(tokens(query))
        scored = []
        for i, t in enumerate(self.tf):
            if allowed is not None and self.docs[i]["publication_id"] not in allowed:
                continue
            s = sum(self.idf.get(w, 0) * t[w] * (self.k1 + 1) /
                    (t[w] + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
                    for w in q if w in t)
            if s > 0:
                scored.append((s, i))
        scored.sort(reverse=True)
        return [self.docs[i] for _, i in scored[:limit]]


@lru_cache(maxsize=1)
def _corpus():
    db, kb = _db(), kb_id()
    docs = []
    for name in COLLECTIONS:
        for d in db[name].find({"knowledge_base_id": kb, "searchable": True, "kind": {"$ne": CROSS_KIND}},
                               {"embedding": 0, "embedding_text": 0}):
            d["collection"] = name
            if not is_noise(d):
                docs.append(d)
    pubs = {}
    for d in docs:
        if d.get("source_file"):
            pubs.setdefault(d["publication_id"], d["source_file"].removesuffix(".pdf"))
    return _Bm25(docs), pubs


def publications():
    """publication_id (PMC) -> PMID derived from source_file."""
    return dict(_corpus()[1])


@lru_cache(maxsize=1)
def _ai():
    return genai.Client(api_key=cfg()["GEMINI_API_KEY"])


def embed(text):
    c = cfg()
    dims = int(c.get("EMBEDDING_DIMENSIONS") or 768)
    r = _ai().models.embed_content(
        model=c.get("GEMINI_EMBEDDING_MODEL") or "gemini-embedding-2", contents=text,
        config=types.EmbedContentConfig(output_dimensionality=dims))
    v = list(r.embeddings[0].values)
    if len(v) != dims:
        raise ValueError("Embedding dimension mismatch")
    return v


def embed_many(texts):
    """One batched API call for all queries; falls back to parallel single calls."""
    c = cfg()
    dims = int(c.get("EMBEDDING_DIMENSIONS") or 768)
    try:
        r = _ai().models.embed_content(
            model=c.get("GEMINI_EMBEDDING_MODEL") or "gemini-embedding-2", contents=list(texts),
            config=types.EmbedContentConfig(output_dimensionality=dims))
        vecs = [list(e.values) for e in r.embeddings]
        if len(vecs) == len(texts) and all(len(v) == dims for v in vecs):
            return vecs
    except Exception:
        pass
    with ThreadPoolExecutor(max_workers=len(texts)) as ex:
        return list(ex.map(embed, texts))


def rrf(rankings, k=60):
    score, rec = defaultdict(float), {}
    for ranking in rankings:
        for rank, d in enumerate(ranking, 1):
            score[d["chunk_id"]] += 1 / (k + rank)
            rec.setdefault(d["chunk_id"], d)
    return [dict(rec[c], rrf_score=s) for c, s in sorted(score.items(), key=lambda x: -x[1])]


def _vector(vec, limit, publication_ids, noise=None):
    db, kb = _db(), kb_id()
    flt = {"knowledge_base_id": kb, "searchable": True, "kind": {"$ne": CROSS_KIND}}
    if publication_ids:
        flt["publication_id"] = {"$in": list(publication_ids)}
    out = []
    for name, index in COLLECTIONS.items():
        rows = db[name].aggregate([
            {"$vectorSearch": {"index": index, "path": "embedding", "queryVector": vec,
                               "numCandidates": limit * 20, "limit": limit, "filter": flt}},
            {"$project": {"embedding": 0, "embedding_text": 0}}])
        for d in rows:
            d["collection"] = name
            if not is_noise(d):
                out.append(d)
            elif noise is not None:
                noise.append(d["chunk_id"])
    return out


DEFAULT_MIN_RELEVANCE = 0.82   # measured: on-topic questions score 0.83-0.92, off-topic input 0.74-0.81 (gemini-embedding-2, 768 dims)


def min_relevance():
    """V4_MIN_RELEVANCE: questions whose best passage scores below this get no answer. 0 or 'off' disables the check."""
    v = str(cfg().get("V4_MIN_RELEVANCE") or "").strip().lower()
    if v in ("0", "off", "false", "no"):
        return 0.0
    try:
        return float(v) if v else DEFAULT_MIN_RELEVANCE
    except ValueError:
        return DEFAULT_MIN_RELEVANCE


def relevance(question, publication_ids=None):
    """Best vector-search similarity (0-1) between the question and any searchable passage. One embedding and three index
    lookups; no language-model tokens. Low values mean the question is not about the loaded publications."""
    vec = embed(question)
    flt = {"knowledge_base_id": kb_id(), "searchable": True, "kind": {"$ne": CROSS_KIND}}
    if publication_ids:
        flt["publication_id"] = {"$in": list(publication_ids)}
    best = 0.0
    for name, index in COLLECTIONS.items():
        for d in _db()[name].aggregate([
                {"$vectorSearch": {"index": index, "path": "embedding", "queryVector": vec, "numCandidates": 100,
                                   "limit": 1, "filter": flt}},
                {"$project": {"score": {"$meta": "vectorSearchScore"}}}]):
            best = max(best, float(d.get("score") or 0))
    return best


def related(chunk_ids, per_chunk=2):
    """Cross-document relationships touching the given chunks (model-reviewed, not verified)."""
    db, kb = _db(), kb_id()
    ids = list(chunk_ids)
    rels = db.relationships_v4.find({"knowledge_base_id": kb, "quote_gate_passed": True,
        "$or": [{"source_chunk_id": {"$in": ids}}, {"target_chunk_id": {"$in": ids}}]})
    out, count = [], Counter()
    for r in rels:
        mine, other = (("source", "target") if r["source_chunk_id"] in chunk_ids else ("target", "source"))
        key = r[mine + "_chunk_id"]
        if count[key] >= per_chunk:
            continue
        count[key] += 1
        out.append({"chunk_id": key, "relation": r["relation"], "reason": r["reason"],
                    "other_publication_id": r[other]["publication_id"],
                    "other_chunk_id": r[other + "_chunk_id"], "other_text": r[other]["text"],
                    "other_kind": r[other]["kind"], "verification_status": r["verification_status"]})
    return out


def diversify(ranked, limit, per_pub):
    """Pick `limit` chunks by rank, with at most `per_pub` per publication so no single paper crowds out the
    rest. Leftover slots (when fewer papers qualify) are then filled by rank. A cap that is too low starves
    questions answered mostly by one paper, so the default is half of `limit` (V4_PER_PUB overrides)."""
    picked, n = [], Counter()
    for d in ranked:
        if len(picked) < limit and n[d["publication_id"]] < per_pub:
            picked.append(d); n[d["publication_id"]] += 1
    ids = {d["chunk_id"] for d in picked}
    for d in ranked:
        if len(picked) >= limit: break
        if d["chunk_id"] not in ids:
            picked.append(d)
    return picked


def default_per_pub(limit):
    """Most passages one publication may supply: V4_PER_PUB, else half of `limit` (at least 3)."""
    try:
        cap = int(cfg().get("V4_PER_PUB") or 0)
    except (TypeError, ValueError):
        cap = 0
    return cap or max(3, limit // 2)


def retrieve_v4(queries, limit=12, publication_ids=None, per_pub=None, trace=None):
    """queries: str or list of str (original first). Returns fused chunks across all collections."""
    queries = [queries] if isinstance(queries, str) else list(queries)
    if not queries or not any(q.strip() for q in queries) or not 1 <= limit <= 50:
        raise ValueError("Invalid retrieval request")
    bm25, _ = _corpus()
    allowed = set(publication_ids) if publication_ids else None
    n = max(limit * 2, 20)
    vecs = embed_many(queries)                      # 1 API call
    noise = [] if trace is not None else None       # chunk ids removed by the noise filter (diagnostics only)
    with ThreadPoolExecutor(max_workers=min(8, len(vecs))) as ex:   # searches in parallel
        vector_rankings = list(ex.map(lambda v: _vector(v, n, allowed, noise), vecs))
    rankings, per_query = [], []
    for q, vr in zip(queries, vector_rankings):
        rankings.append(vr)
        kw = bm25.search(q, n, allowed)
        rankings.append(kw)
        per_query.append({"query": q, "vector_hits": len(vr), "keyword_hits": len(kw)})
    per_pub = per_pub or default_per_pub(limit)
    fused = rrf(rankings)
    picked = diversify(fused, limit, per_pub)
    if trace is not None:
        chosen = {d["chunk_id"] for d in picked}
        trace.update(per_query=per_query, per_publication_cap=per_pub, fused_candidates=len(fused),
                     removed_as_noise=len(set(noise)),
                     not_selected=[{"chunk_id": d["chunk_id"], "publication_id": d["publication_id"],
                                    "kind": d.get("kind"), "rrf_score": round(d["rrf_score"], 5), "rank": i,
                                    "reason": "per-publication cap or below the evidence limit"}
                                   for i, d in enumerate(fused, 1) if d["chunk_id"] not in chosen][:40])
    return picked
