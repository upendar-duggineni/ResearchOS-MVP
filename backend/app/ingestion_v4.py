"""V4 upload ingestion (lean): PDF -> Docling -> V4 chunks -> Gemini embeddings -> researchos_mvp.

Uses the same chunk rules and MongoDB layout as the 18-paper corpus:
  * prose: paragraphs grouped inside one section, up to 260 words        -> text_v4   (scientific_prose)
  * tables: one chunk per data row, "caption header: value ..."          -> tables_v4 (scientific_table_row)
  * figures: the caption text                                            -> images_v4 (figure_caption)
Not done here (the 18-paper build did them with extra steps): LLM figure interpretation,
cross-document relationships, PubMed citation metadata.
"""
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path

from bson.binary import Binary, BinaryVectorDtype
from pymongo import MongoClient

VERSION = "v4-upload-1"
PROSE_WORDS = 260
EMBED_MODEL = "gemini-embedding-2"
DIMENSIONS = 768
PROSE_LABELS = {"text", "paragraph", "list_item"}
SKIP_SECTIONS = re.compile(r"^\s*(?:\d+(?:\.\d+)*[.)]?\s+|[IVX]+[.)]\s+)?(references?|bibliography|acknowledg\w*|funding|"
                           r"conflicts? of interest|competing interests?|declarations?( of interests?)?|disclosures?|"
                           r"author contributions?|supplementary \w+)\s*$", re.I)
CITATION = re.compile(r"\b(?:19|20)\d{2}\s*;\s*\d+|\bdoi:|\bdoi\.org", re.I)   # "Journal 2010;285:123-45" or a doi
CITATION_SHARE = 0.5   # a group whose items are mostly citations is a reference list, whatever its heading says


def _sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _pages(item):
    return sorted({p.page_no for p in (getattr(item, "prov", None) or [])})


def _ref(item):
    return {"self_ref": item.self_ref, "label": str(getattr(item.label, "value", item.label)),
            "pages": _pages(item), "text": (getattr(item, "text", "") or "")[:2000]}


def convert(path):
    """Docling conversion (CPU, no OCR). Slow for long papers: runs in a background task."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    opts = PdfPipelineOptions()
    opts.do_ocr = False
    opts.do_table_structure = True
    opts.generate_page_images = False
    opts.generate_picture_images = False
    conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    return conv.convert(str(path)).document


def build_chunks(doc, pdf_sha, publication_id):
    """Return {'text_v4': [...], 'tables_v4': [...], 'images_v4': [...]} (no vectors yet)."""
    out = {"text_v4": [], "tables_v4": [], "images_v4": []}
    path, skipping, group = [], False, []

    def make(coll, kind, key, section, text, embed_prefix, items, extra=None):
        record = {"section": section, "section_path": list(path), "pdf_sha256": pdf_sha, "items": items,
                  "page_candidates": sorted({p for i in items for p in i["pages"]})}
        record.update(extra or {})
        out[coll].append({"chunk_id": _sha(json.dumps([VERSION, publication_id, kind, key])), "kind": kind,
                          "text": text, "embedding_text": embed_prefix + "\n" + text, "source_record": record})

    def flush():
        nonlocal group
        if group and sum(bool(CITATION.search(i["text"])) for i in group) >= CITATION_SHARE * len(group):
            group = []                       # reference list under a missing or wrong heading
        if group:
            section = path[-1] if path else "Document"
            text = "\n\n".join(i["text"] for i in group)
            make("text_v4", "scientific_prose", [p.get("self_ref") for p in group], section, text, section, group)
        group = []

    words = 0
    for item, _level in doc.iterate_items():
        label = str(getattr(item.label, "value", item.label))
        if label == "section_header":
            flush(); words = 0
            level = max(1, int(getattr(item, "level", 1) or 1))
            del path[level - 1:]
            path.append((item.text or "").strip())
            skipping = bool(SKIP_SECTIONS.match(item.text or ""))
        elif label == "title":
            flush(); words = 0
        elif label in PROSE_LABELS and not skipping and (item.text or "").strip():
            n = len(item.text.split())
            if group and words + n > PROSE_WORDS:
                flush(); words = 0
            group.append(_ref(item)); words += n
        elif label == "table":
            flush(); words = 0
            _table_chunks(doc, item, make)
        elif label == "picture":
            flush(); words = 0
            caption = (item.caption_text(doc) or "").strip()
            if caption:
                make("images_v4", "figure_caption", item.self_ref, "Scientific object " + item.self_ref, caption,
                     "Scientific object " + item.self_ref, [_ref(item)])
    flush()
    return out


def _table_chunks(doc, table, make):
    caption = (table.caption_text(doc) or "").strip()
    section = "Scientific object " + table.self_ref
    items = [_ref(table)]
    try:
        df = table.export_to_dataframe(doc)
        headers = [str(c).strip() for c in df.columns]
        rows = df.values.tolist()
    except Exception:
        text = (table.export_to_markdown(doc) or "").strip()
        if text:
            make("tables_v4", "scientific_table_row", [table.self_ref, "markdown"], section,
                 (caption + "\n" + text).strip(), section, items, {"row": None})
        return
    for r, row in enumerate(rows):
        cells = [(h, str(v).strip()) for h, v in zip(headers, row) if str(v).strip() and str(v).strip().lower() != "nan"]
        if not cells:
            continue
        body = " ".join((h + ": " if h and not h.isdigit() else "") + v for h, v in cells)
        make("tables_v4", "scientific_table_row", [table.self_ref, r], section,
             (caption + " " + body).strip(), section, items,
             {"row": r, "headers": headers, "values": [v for _, v in cells]})


def _embed_all(cfg, texts, title, progress=None):
    """One API call per text: gemini-embedding-2 merges a list of contents into a single embedding."""
    from concurrent.futures import ThreadPoolExecutor
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=cfg["GEMINI_API_KEY"])
    model = cfg.get("GEMINI_EMBEDDING_MODEL") or EMBED_MODEL
    done = [0]

    def one(text):
        content = "task: search result | title: " + title + " | text: " + text
        for attempt in range(6):
            try:
                resp = client.models.embed_content(
                    model=model, contents=content,
                    config=types.EmbedContentConfig(output_dimensionality=DIMENSIONS))
                v = [float(x) for x in resp.embeddings[0].values]
                if len(v) != DIMENSIONS or not any(v):
                    raise ValueError("Invalid embedding returned")
                done[0] += 1
                if progress and done[0] % 5 == 0:
                    progress(embedded_chunks=done[0])
                return v
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(min(60, 2 ** attempt))

    with ThreadPoolExecutor(max_workers=4) as ex:
        vectors = list(ex.map(one, texts))
    if len(vectors) != len(texts):
        raise ValueError("Embedding count mismatch")
    return vectors


def ingest(db, cfg, path, record, doc_id, kb, progress):
    """Same signature as the old V3 ingest(); `db` is the uploads database, V4 data goes to researchos_mvp."""
    pdf_sha = record["file_hash"]
    publication_id = "UPL" + doc_id[:12]
    source_file = record.get("filename") or (publication_id + ".pdf")
    document = convert(path)
    built = build_chunks(document, pdf_sha, publication_id)
    total = sum(len(v) for v in built.values())
    if not total:
        raise ValueError("No extractable evidence")
    progress(processing_status="embedding", total_chunks=total)
    flat = [(coll, c) for coll, cs in built.items() for c in cs]
    vectors = _embed_all(cfg, [c["embedding_text"] for _, c in flat], publication_id, progress)

    v4_kb = cfg.get("V4_KNOWLEDGE_BASE_ID") or "research_mvp_18"
    uri = cfg.get("MONGODB_URI") or cfg.get("MONGO_URI")
    with MongoClient(uri, serverSelectionTimeoutMS=15000) as client:
        v4 = client[cfg.get("V4_DB") or "researchos_mvp"]
        docs = {"text_v4": [], "tables_v4": [], "images_v4": []}
        for (coll, c), vec in zip(flat, vectors):
            docs[coll].append({
                "_id": _sha(v4_kb + ":" + c["chunk_id"]), "chunk_id": c["chunk_id"], "knowledge_base_id": v4_kb,
                "publication_id": publication_id, "kind": c["kind"], "text": c["text"],
                "embedding_text": c["embedding_text"],
                "embedding": Binary.from_vector(vec, BinaryVectorDtype.FLOAT32),
                "embedding_model": cfg.get("GEMINI_EMBEDDING_MODEL") or EMBED_MODEL, "embedding_dimensions": DIMENSIONS,
                "embedding_input_sha256": _sha(c["embedding_text"]), "source_record": c["source_record"],
                "schema_version": VERSION, "production_approved": False, "searchable": True,
                "source_file": source_file})
        for coll, rows in docs.items():                       # re-upload of the same paper replaces its chunks
            v4[coll].delete_many({"knowledge_base_id": v4_kb, "publication_id": publication_id})
            if rows:
                v4[coll].insert_many(rows, ordered=False)
    try:                                                      # make the running API see the new paper
        from app import retrieval_v4
        retrieval_v4._corpus.cache_clear()
    except Exception:
        pass
    progress(processing_status="ready", embedded_chunks=total, total_chunks=total, processing_version=VERSION,
             publication_id=publication_id,
             chunk_counts={k: len(v) for k, v in docs.items()})
    return Counter({k: len(v) for k, v in docs.items()})
