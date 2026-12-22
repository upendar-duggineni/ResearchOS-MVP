"""Presentation of verified claims: a direct answer first, then findings, then an evidence table.

Everything here is deterministic and generic (no topic, question or document content). The model proposes; these
checks decide what is kept:
  * a summary sentence is kept only if it names real claims and every number in it appears in those claims;
  * a table field is kept only if its words appear verbatim in the passage of that evidence record;
  * bibliographic fields (PMID, DOI, title) come from the metadata file and the passage records, never from the model.
"""
import re

from .prompts import FIELD_MAX_WORDS, FIELD_NAMES

MAX_PARAGRAPHS = 5
MAX_SENTENCE_CHARS = 1000
# an identifier written inside a sentence cannot be traced to a claim, so the sentence is rejected
_IDENTIFIER = re.compile(r"\bPMID\b|\bPMC\d+|\bdoi\b|\b10\.\d{4,9}/\S+", re.I)
_NUMBER = re.compile(r"(?<![A-Za-z])\d+(?:\.\d+)?")

# Trials, approvals, guidelines and patents change over time; a static PDF is not a current-state source.
_CURRENT = re.compile(r"\b(trials?|clinicaltrials|approved|approvals?|FDA|EMA|guidelines?|patents?|regulatory|"
                      r"licen[cs]ed|marketed)\b", re.I)
CURRENCY_NOTE = ("This answer comes from the loaded papers, which were published on fixed dates. Clinical trials, drug "
                 "approvals, guidelines and patents keep changing, so some of it may be out of date. Before relying on it, "
                 "check the current status: trials on ClinicalTrials.gov, drug approvals with the FDA or EMA, guidelines on "
                 "the publisher's website, and patents in a patent database.")


def numbers(text):
    """Numbers in a text, ignoring digits glued to letters (BMPR2) and thousands separators (1,102)."""
    return set(_NUMBER.findall(re.sub(r"(?<=\d),(?=\d{3})", "", text or "")))


def check_summary(raw, claims):
    """raw: the model's {"paragraphs": [[{"text", "claims": [n]}]]}. claims: verified claims (1-based numbers n).
    Returns (paragraphs, dropped): paragraphs is [[{"text", "claims"}]] holding only sentences that passed."""
    paragraphs, dropped = [], []
    allowed = {}
    for n, c in enumerate(claims, 1):
        allowed[n] = numbers(c["text"] + " " + " ".join(e["quote"] for e in c.get("evidence", [])))
    for para in (raw.get("paragraphs") if isinstance(raw, dict) else None) or []:
        kept = []
        for s in para if isinstance(para, list) else []:
            text = s.get("text") if isinstance(s, dict) else None
            ids = s.get("claims") if isinstance(s, dict) else None
            text = text.strip() if isinstance(text, str) else ""
            if not text or len(text) > MAX_SENTENCE_CHARS:
                dropped.append({"text": text[:120], "why": "empty or too long"})
            elif not (isinstance(ids, list) and ids and all(isinstance(i, int) and i in allowed for i in ids)):
                dropped.append({"text": text[:120], "why": "names no valid claim"})
            elif _IDENTIFIER.search(text):
                dropped.append({"text": text[:120], "why": "contains an identifier"})
            elif not numbers(text) <= set().union(*(allowed[i] for i in ids)):
                dropped.append({"text": text[:120], "why": "number not in the named claims"})
            else:
                kept.append({"text": text, "claims": sorted(set(ids))})
        if kept:
            paragraphs.append(kept)
    return paragraphs[:MAX_PARAGRAPHS], dropped


def check_fields(raw, passages, norm):
    """raw: {"fields": [{"i": n, <field>: str}]} with one row per evidence record n (1-based). passages[n-1] is the
    text of THAT record's passage. A value is kept only if it is short and appears verbatim (after the pipeline's
    normalisation) in that passage. Returns {n: {field: value or ""}} for every record, "" for anything not stated."""
    by_i = {r.get("i"): r for r in (raw.get("fields") if isinstance(raw, dict) else None) or [] if isinstance(r, dict)}
    out = {}
    for n, text in enumerate(passages, 1):
        haystack, row, out[n] = norm(text), by_i.get(n, {}), {}
        for f in FIELD_NAMES:
            v = row.get(f)
            v = " ".join(v.split()) if isinstance(v, str) else ""
            out[n][f] = v if v and len(v.split()) <= FIELD_MAX_WORDS and norm(v) in haystack else ""
    return out


def passage_window(text, quote, norm, radius=350):
    """The part of a passage the study-details step needs: the quote and about `radius` characters either side, cut at
    word boundaries. A passage that is short already, or a quote that cannot be located, is sent whole (capped).
    Only the text SENT to the model shrinks; a value is still accepted only if it appears in the full passage."""
    text = text or ""
    if len(text) <= 2 * radius + len(quote or ""):
        return text
    at = text.find(quote or "")
    if at < 0 or not quote:
        return text[:4 * radius]           # quote only matches after normalisation: send the start of the passage, capped
    lo, hi = max(0, at - radius), min(len(text), at + len(quote) + radius)
    if lo:
        lo = text.find(" ", lo) + 1 or lo
    if hi < len(text):
        hi = text.rfind(" ", at + len(quote), hi) if text.rfind(" ", at + len(quote), hi) > 0 else hi
    return text[lo:hi]


def currency_note(question, claims):
    """The note, when the question or the verified claims concern trials, approvals, guidelines or patents."""
    text = (question or "") + " " + " ".join(c["text"] for c in claims)
    return CURRENCY_NOTE if _CURRENT.search(text) else None


def records(claims):
    """The flat list of evidence records: one per (claim, evidence quote), numbered from 1 in claim order."""
    return [(n, c, e) for n, c in enumerate(claims, 1) for e in c["evidence"]]


def evidence_table(claims, evidence, fields, metadata_for):
    """One row per EVIDENCE RECORD (a claim with one of its quotes), never per claim: the study details in a row come
    from that record's own passage, so details of different studies are not mixed. Bibliographic data comes from
    `metadata_for(pmid)` and the passage record, never from the model."""
    rows = []
    for r, (n, c, e) in enumerate(records(claims), 1):
        src = evidence[e["id"]]
        meta = metadata_for(src["pmid"]) or {}
        types = meta.get("article_types") or []
        rows.append({"record_id": r, "claim_id": n, "claim": c["text"], "section": c["section"],
                     "study_type": c.get("evidence_type"), "citations": c.get("citations", []),
                     **fields.get(r, {f: "" for f in FIELD_NAMES}),
                     "source": {"quote": e["quote"], "pmid": src["pmid"], "doi": meta.get("doi"), "title": meta.get("title"),
                                "publication_type": ", ".join(types) if isinstance(types, list) else (types or None),
                                "publication_id": src["publication_id"], "section": src["section"],
                                "passage_kind": src["kind"], "page_candidates": src["page_candidates"],
                                "page_verified": bool(src.get("page_verified"))}})
    return rows


def markdown(summary, claims, titles, note):
    """The plain-text answer: the direct answer, the currency note, then the verified findings by evidence level."""
    parts = []
    if summary:
        parts.append("## Answer\n" + "\n\n".join(
            " ".join(s["text"] + "".join(f"[{r}]" for r in s["citations"]) for s in para) for para in summary))
    if note and summary:
        parts.append("## May be out of date\n" + note)       # right under the answer: approvals and trials change over time
        note = None
    for sec, title in titles.items():
        items = [c for c in claims if c["section"] == sec]
        if items:
            parts.append(f"## {title}\n" + "\n".join(
                f"- {c['text']} _[{c.get('evidence_type') or 'unlabelled'}]_ " + "".join(f"[{r}]" for r in c["citations"])
                for c in items))
    if note:
        parts.append("## May be out of date\n" + note)
    return "\n\n".join(parts)
