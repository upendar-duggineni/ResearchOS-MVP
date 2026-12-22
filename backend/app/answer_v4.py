"""Evidence-grounded, cited answers over the V4 knowledge base.

Pipeline: plan queries -> hybrid retrieve (+ cross-document relations) ->
structured synthesis (claims with verbatim quotes) -> local quote check ->
batched entailment check -> assemble cited answer. Nothing question-specific.
"""
import json
import logging
import re
import time
import unicodedata
from collections import Counter
from functools import lru_cache

from . import answer_format
from . import diag_v4
from . import prompts
from . import retrieval_v4 as rv
from . import tracing
from . import usage_v4

log = logging.getLogger(__name__)
CONTEXT_TEXT_CHARS = 2500     # most characters of each passage returned in the answer's `context` list
EVIDENCE_TYPES = prompts.EVIDENCE_TYPES
RULES = prompts.RULES_V1   # kept for scripts that import it (benchmark judge)


@lru_cache(maxsize=1)
def _client():
    from anthropic import Anthropic
    c = rv.cfg()
    return Anthropic(api_key=c["ANTHROPIC_API_KEY"], timeout=120.0, max_retries=2), c["ANTHROPIC_MODEL"]


def _thinking():
    """Lower reasoning effort = much faster. V4_THINKING: minimal|low|medium|high|default."""
    from google.genai import types
    level = (rv.cfg().get("V4_THINKING") or "low").lower()
    return {} if level == "default" else {"thinking_config": types.ThinkingConfig(thinking_level=level)}


def provider():
    c = rv.cfg()
    return (c.get("V4_LLM_PROVIDER") or c.get("LLM_PROVIDER") or "gemini").lower()


def llm(instruction, data, max_tokens=8192, tries=5, step=None):
    import time
    for attempt in range(tries):
        try:
            return _llm(instruction, data, max_tokens, step)
        except Exception as exc:
            transient = isinstance(exc, json.JSONDecodeError) or any(k in str(exc) for k in ("503", "429", "UNAVAILABLE", "overloaded", "timed out"))
            if "spending cap" in str(exc):
                transient = False        # a monthly cap cannot clear by waiting: fail at once instead of retrying for ~75 s
            if not transient or attempt == tries - 1:
                raise
            time.sleep(5 * 2 ** attempt)


def _compact(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))   # no padding spaces: fewer input tokens


@tracing.span("llm", run_type="llm", name_fn=lambda a, kw: "llm:" + str(kw.get("step") or (a[3] if len(a) > 3 else "call")))
def _llm(instruction, data, max_tokens=8192, step=None):
    import time
    t0 = time.time()
    instruction += " Return only one valid JSON object, no Markdown fences."
    if provider() == "gemini":
        from google.genai import types
        r = rv._ai().models.generate_content(
            model=rv.cfg().get("GEMINI_MODEL") or "gemini-2.5-flash",
            contents=_compact(data),
            config=types.GenerateContentConfig(system_instruction=instruction, temperature=0,
                                               response_mime_type="application/json", max_output_tokens=max(max_tokens, 32768),
                                               **_thinking()))
        u = getattr(r, "usage_metadata", None)      # recorded before any error check: failed tries still cost tokens
        usage_v4.record(step, getattr(u, "prompt_token_count", 0), getattr(u, "candidates_token_count", 0),
                        getattr(u, "thoughts_token_count", 0), time.time() - t0)
        tracing.record_usage(rv.cfg().get("GEMINI_MODEL"), "google_genai", getattr(u, "prompt_token_count", 0),
                             getattr(u, "candidates_token_count", 0), getattr(u, "thoughts_token_count", 0))
        if r.candidates and "MAX_TOKENS" in str(r.candidates[0].finish_reason):
            raise RuntimeError("LLM output truncated (timed out budget)")
        raw = r.text or ""
    else:
        client, model = _client()
        r = client.messages.create(model=model, max_tokens=max_tokens, system=instruction,
                                   messages=[{"role": "user", "content": _compact(data)}])
        u = getattr(r, "usage", None)
        usage_v4.record(step, getattr(u, "input_tokens", 0), getattr(u, "output_tokens", 0), 0, time.time() - t0)
        tracing.record_usage(model, "anthropic", getattr(u, "input_tokens", 0), getattr(u, "output_tokens", 0))
        if r.stop_reason == "max_tokens":
            raise RuntimeError("LLM output truncated")
        raw = "".join(b.text for b in r.content if b.type == "text")
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    return json.loads(raw, strict=False)   # quotes copied from table passages can hold raw line breaks inside a string


def norm(s):
    s = unicodedata.normalize("NFKC", s).replace("­", "")
    s = re.sub(r"(?<=\w)-\s*\n\s*(?=[a-z])", "", s)
    return " ".join(s.split()).lower()


@tracing.span("retrieve", run_type="retriever",
              safe_out=lambda chunks: {"passages": len(chunks), "publications": len({d.get("publication_id") for d in chunks})})
def _retrieve(*args, **kwargs):
    return rv.retrieve_v4(*args, **kwargs)


def rerank(question, chunks):
    """Let the model score each candidate passage against the question (0 to 10) and return them best first. Ties keep
    the retrieval order. Fails open: any problem other than a provider quota error returns the original order."""
    if len(chunks) < 2:
        return chunks
    try:
        data = {"question": question,
                "passages": [{"i": i, "text": c["text"][:prompts.RERANK_CHARS]} for i, c in enumerate(chunks, 1)]}
        out = llm(prompts.rerank(), data, 4000, step="rerank")
        scores = {}
        for row in (out.get("scores") if isinstance(out, dict) else None) or []:
            try:
                i, s = int(row["i"]), float(row["s"])
            except (KeyError, TypeError, ValueError):
                continue
            if 1 <= i <= len(chunks):
                scores[i] = max(0.0, min(10.0, s))
        if len(scores) < max(1, len(chunks) // 2):      # the model skipped most passages: do not trust a partial score
            return chunks
        scored = [dict(c, rerank_score=scores.get(i)) for i, c in enumerate(chunks, 1)]
        order = sorted(range(len(scored)), key=lambda k: (-(scored[k]["rerank_score"] if scored[k]["rerank_score"] is not None else 0.0), k))
        return [scored[k] for k in order]
    except Exception as exc:
        if "spending cap" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
            raise
        log.warning("rerank failed; keeping retrieval order")
        return chunks


def retrieve_for_answer(question, queries, limit, publication_ids, trace=None):
    """Retrieve the evidence for an answer. With V4_RERANK=on, retrieve a wider pool, score it, and keep the best
    `limit` passages (still at most a fair share per publication)."""
    pool = min(prompts.RERANK_MAX_POOL, int(limit * prompts.RERANK_POOL_FACTOR))
    if not prompts.rerank_enabled(rv.cfg()) or pool <= limit:
        return _retrieve(queries, limit=limit, publication_ids=publication_ids, trace=trace)
    candidates = _retrieve(queries, limit=pool, per_pub=pool, publication_ids=publication_ids, trace=trace)
    ranked = rerank(question, candidates)
    picked = rv.diversify(ranked, limit, rv.default_per_pub(limit))
    if trace is not None:
        trace["rerank"] = {"candidates": len(candidates), "kept": len(picked),
                           "scored": sum(1 for c in ranked if c.get("rerank_score") is not None)}
    return picked


@tracing.span("plan_queries", safe_out=lambda q: {"queries": len(q)})
def plan_queries(question, version=None, planner=None, max_queries=None):
    cfg = rv.cfg()
    cfg_version, cfg_max, kb = prompts.settings(cfg)
    version = version if version in prompts.VERSIONS else cfg_version
    planner = planner if planner in prompts.VERSIONS else prompts.planner_version(cfg)
    max_queries = max_queries or cfg_max
    plan = llm(prompts.plan(version, max_queries, kb, planner), {"question": question}, 1024, step="plan")
    qs = [q for q in plan.get("queries", []) if isinstance(q, str) and q.strip()][:max_queries]
    return [question] + [q for q in qs if q != question]


def build_evidence(chunks, pmid_of):
    evidence = {}
    for i, d in enumerate(chunks, 1):
        sr = d.get("source_record") or {}
        evidence[f"E{i}"] = {
            "id": f"E{i}", "chunk_id": d["chunk_id"], "publication_id": d["publication_id"],
            "pmid": pmid_of.get(d["publication_id"]), "kind": d["kind"], "collection": d["collection"],
            "section": " > ".join(sr.get("section_path") or []), "text": d["text"],
            "page_candidates": sr.get("page_candidates"),
            "page_verified": any(i.get("pages") for i in sr.get("items") or [] if isinstance(i, dict)),
            "source_file": d.get("source_file") or (pmid_of.get(d["publication_id"]) or "") + ".pdf"}
    return evidence


_CACHE = usage_v4.CACHE      # persistent (backend/cache/answers.json); see usage_v4.py


def _cache_key(question, publication_ids, limit, version, coverage=False, recover=False):
    cfg = rv.cfg()
    model = cfg.get("GEMINI_MODEL") if provider() == "gemini" else cfg.get("ANTHROPIC_MODEL")
    return json.dumps([norm(question), sorted(publication_ids or []), limit, version, provider(), model,
                       cfg.get("V4_PER_PUB") or "", prompts.planner_version(cfg), cfg.get("V4_MAX_QUERIES") or "",
                       bool(coverage), prompts.FORMAT_VERSION, recover],
                      ensure_ascii=False)


@lru_cache(maxsize=1)
def _metadata():
    """Bibliographic records by PMID (built by scripts/pipeline/fetch_publication_metadata.py).
    Citation metadata always comes from here, never from the model. Missing file/record -> None."""
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "data" / "publication_metadata.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def citation_metadata(pmid):
    m = _metadata().get(str(pmid)) if pmid else None
    if not m:
        return None
    return {k: m.get(k) for k in ("title", "authors", "journal", "year", "doi", "pmcid", "article_types")}


@tracing.span("condense")
def condense(question, history, version=None):
    """Rewrite a follow-up into a standalone question using the last few turns."""
    turns = [{"question": h.get("question", "")[:500], "answer_summary": h.get("answer", "")[:700]}
             for h in (history or [])[-3:] if isinstance(h, dict)]
    if not turns:
        return question
    version = version if version in prompts.VERSIONS else prompts.settings(rv.cfg())[0]
    r = llm(prompts.condense(version),
            {"history": turns, "new_question": question}, 1024, step="condense")
    q = r.get("question")
    return q.strip() if isinstance(q, str) and q.strip() else question


def slim_chunk(d):
    """The fields the answer step needs from a retrieved chunk (JSON-safe, for saving evidence)."""
    sr = d.get("source_record") or {}
    return {"chunk_id": d["chunk_id"], "publication_id": d["publication_id"], "kind": d["kind"],
            "collection": d["collection"], "text": d["text"], "source_file": d.get("source_file"),
            "source_record": {"section_path": sr.get("section_path"), "page_candidates": sr.get("page_candidates")}}


def gather_evidence(question, limit=None, publication_ids=None, version=None):
    """Plan queries and retrieve passages (no answer writing). Returns {"queries", "chunks"} for freezing."""
    limit = limit or int(rv.cfg().get("V4_EVIDENCE_LIMIT") or 30)
    queries = plan_queries(question, version)
    chunks = _retrieve(queries, limit=limit, publication_ids=publication_ids)
    return {"queries": queries, "chunks": [slim_chunk(c) for c in chunks]}


# Conversation, not research: a greeting or thanks must not trigger a search (it would retrieve random passages and the
# model would write claims about them). Language-level only; no subject-matter words.
_SMALL_TALK = set("hi hii hiii hello hey heya hola yo greetings good morning afternoon evening night there thanks thank "
                  "thankyou thx ty you ok okay cool great nice awesome perfect bye goodbye see later please test testing "
                  "hmm hmmm yes no yeah yep nope sure".split())
_HELP = re.compile(r"^\s*(help|what can you do|what do you do|who are you|what are you|how does this work|how do i use( this)?)\b[\s?.!]*$", re.I)


def small_talk(question, kb=prompts.DEFAULT_KB):
    """A short reply for greetings, thanks and 'help' - or None when the text is a real question."""
    words = re.findall(r"[a-z']+", (question or "").lower())
    if not words:
        return "Please type a research question about the loaded publications."
    intro = (f"I answer research questions using only {kb} loaded in this system, with verbatim quotes and links "
             "to the source papers. ")
    if _HELP.match(question or ""):
        return intro + "Ask a specific scientific question, for example about a mechanism, a clinical result, a diagnostic criterion or an experimental model."
    if len(words) <= 5 and all(w.replace("'", "") in _SMALL_TALK or w in _SMALL_TALK for w in words):
        return "Hello! " + intro + "What would you like to know?"
    return None


def passage_topics(evidence, n_terms=8):
    """A tiny digest of each retrieved passage for the coverage check: its first words and its most distinctive terms
    (term frequency x inverse document frequency over the whole corpus). Computed locally, no model call, no word lists."""
    idf = rv._corpus()[0].idf
    out = []
    for e in evidence.values():
        tf = Counter(w for w in rv.tokens(e["text"]) if len(w) >= 3 and not w.isdigit())
        top = sorted(tf, key=lambda w: -tf[w] * idf.get(w, 0))[:n_terms]
        out.append({"id": e["id"], "start": " ".join(e["text"].split())[:90], "terms": top})
    return out


@tracing.span("coverage_fill", safe_out=lambda info: {k: v for k, v in info.items() if isinstance(v, int)})
def fill_gaps(question, draft, evidence, pmid_of, publication_ids, version, kb):
    """Stage 3. One round, no loops: (1) ask which aspects of the question the draft leaves out, (2) retrieve a few
    passages for each, (3) write claims for those aspects only. New claims join the draft and then go through the same
    verbatim-quote check and entailment check as every other claim. Mutates `draft` and `evidence`. Returns a summary."""
    sections = draft.get("sections")
    if not isinstance(sections, dict):
        return {"gaps": [], "added_claims": 0}
    texts = [c["text"] for cl in sections.values() if isinstance(cl, list)
             for c in cl if isinstance(c, dict) and isinstance(c.get("text"), str)]
    info = {"gaps": [], "added_passages": 0, "added_claims": 0}
    t = time.time()
    found = llm(prompts.gaps(version), {"question": question, "claims": texts, "passage_topics": passage_topics(evidence)},
                1024, step="coverage")
    gaps = [g for g in (found.get("gaps") or []) if isinstance(g, dict) and isinstance(g.get("aspect"), str)
            and isinstance(g.get("query"), str) and g["query"].strip()][:prompts.COVERAGE_MAX_GAPS]
    info["gaps"] = [g["aspect"] for g in gaps]
    info["queries"] = [g["query"] for g in gaps]
    if not gaps:
        diag_v4.timing("coverage", time.time() - t)
        return info
    have = {e["chunk_id"]: e["id"] for e in evidence.values()}
    shown, new_ids = [], []
    for g in gaps:
        for d in _retrieve([g["query"]], limit=prompts.COVERAGE_PER_GAP, publication_ids=publication_ids):
            eid = have.get(d["chunk_id"])
            if eid is None:
                eid = f"E{len(evidence) + 1}"
                entry = build_evidence([d], pmid_of)["E1"]
                entry["id"] = eid
                evidence[eid] = entry
                have[d["chunk_id"]] = eid
                new_ids.append(eid)
            if eid not in shown:
                shown.append(eid)
    info["added_passages"] = len(new_ids)
    info["passages_shown"] = shown
    extra = llm(prompts.gapfill(version, kb),
                {"question": question, "gaps": info["gaps"], "already_written": texts,
                 "evidence": [{"id": i, "pmid": evidence[i]["pmid"], "kind": evidence[i]["kind"],
                               "section": evidence[i]["section"], "text": evidence[i]["text"]} for i in shown]},
                8000, step="coverage_fill")
    for sec, cl in (extra.get("sections") or {}).items():
        if sec in ("established", "emerging", "contradictions_limitations") and isinstance(cl, list) \
                and isinstance(sections.setdefault(sec, []), list):
            new = [c for c in cl if isinstance(c, dict)]
            sections[sec].extend(new)
            info["added_claims"] += len(new)
    diag_v4.timing("coverage", time.time() - t)
    return info


def _limit_error(exc):
    return isinstance(exc, usage_v4.BudgetExceeded) or "spending cap" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc)


@tracing.span("present", safe_out=lambda out: {"summary_paragraphs": len(out.get("summary") or []), "detail_rows": len(out.get("fields") or {})})
def _present(question, claims, evidence, version, entail):
    """The direct answer and the study details for the VERIFIED claims. Both steps only re-present those claims, and
    their output passes deterministic checks (answer_format.py) before it is shown. Optional: any failure other than a
    spending limit leaves the verified claims intact and only the extra parts empty."""
    from concurrent.futures import ThreadPoolExecutor
    numbered = [{"n": n, "section": c["section"], "evidence_type": c.get("evidence_type"), "text": c["text"]}
                for n, c in enumerate(claims, 1)]
    cited = sorted({e["id"] for c in claims for e in c["evidence"]}, key=lambda x: int(x[1:]))
    ids_of = lambda c: sorted({e["id"] for e in c["evidence"]}, key=lambda x: int(x[1:]))  # noqa: E731
    info, summary, fields = {}, [], {}
    t = time.time()
    with ThreadPoolExecutor(max_workers=2) as ex:
        f_sum = ex.submit(tracing.in_context(llm), prompts.summary(version), {"question": question, "claims": numbered}, 4096, 5, "summary")
        recs = answer_format.records(claims)
        fields_data = {"records": [{"i": r, "claim": c["text"], "quote": e["quote"],
                                    "passage": answer_format.passage_window(evidence[e["id"]]["text"], e["quote"], norm)}
                                   for r, (n, c, e) in enumerate(recs, 1)]}

        def fields_call():      # the model occasionally returns no rows at all: ask once more before giving up
            for _ in range(2):
                out = llm(prompts.fields(version), fields_data, 8192, 5, "fields")
                if isinstance(out, dict) and isinstance(out.get("fields"), list) and out["fields"]:
                    return out
            return out
        f_fld = ex.submit(tracing.in_context(fields_call)) if prompts.fields_enabled(rv.cfg()) else None
        try:
            raw_summary = f_sum.result()
        except Exception as exc:
            if _limit_error(exc):
                raise
            raw_summary, info["summary_error"] = {}, f"{type(exc).__name__}: {str(exc)[:160]}"
        try:
            raw_fields = f_fld.result() if f_fld else {}
        except Exception as exc:
            if _limit_error(exc):
                raise
            raw_fields, info["fields_error"] = {}, f"{type(exc).__name__}: {str(exc)[:160]}"
    paragraphs, dropped = answer_format.check_summary(raw_summary, claims)
    info.update(sentences_dropped_by_checks=dropped)
    if paragraphs:          # a sentence must also be entailed by the claims it names (same verifier as the claims)
        flat = [s for para in paragraphs for s in para]
        try:
            ok = entail([{"text": s["text"], "evidence": [{"quote": claims[i - 1]["text"]} for i in s["claims"]]}
                         for s in flat])
            keep = {id(s) for i, s in enumerate(flat) if ok.get(i, {}).get("supported") is True}
            info["sentences_rejected_by_entailment"] = [s["text"][:120] for s in flat if id(s) not in keep]
            paragraphs = [[s for s in para if id(s) in keep] for para in paragraphs]
            paragraphs = [p for p in paragraphs if p]
        except Exception as exc:
            if _limit_error(exc):
                raise
            paragraphs, info["summary_verify_error"] = [], f"{type(exc).__name__}: {str(exc)[:160]}"
    for para in paragraphs:
        for s in para:
            s["citations"] = sorted({r for i in s["claims"] for r in claims[i - 1]["citations"]})
    summary = paragraphs
    fields = answer_format.check_fields(raw_fields, [evidence[e["id"]]["text"] for _, _, e in recs], norm)
    info["fields_rows_returned"] = len(raw_fields.get("fields") or []) if isinstance(raw_fields, dict) else 0
    info["fields_kept"] = sum(1 for row in fields.values() for v in row.values() if v)
    info["fields_possible"] = len(recs) * len(prompts.FIELD_NAMES)
    diag_v4.timing("presentation", time.time() - t)
    diag_v4.put(presentation=info)
    return {"summary": summary, "fields": fields}


@tracing.span("recover_unused", safe_out=lambda info: {k: v for k, v in (info or {}).items() if isinstance(v, int)})
def recover_unused(question, draft, evidence, version, kb):
    """Stage 2b. One call, no retrieval: review the retrieved passages that no drafted claim cites and add claims for
    findings in them that the draft missed. Added claims join the draft and go through the same verbatim-quote and
    entailment checks as every other claim. Mutates `draft`. Returns a summary for the diagnostics."""
    sections = draft.get("sections")
    if not isinstance(sections, dict):
        return {"unused": 0, "added_claims": 0}
    texts, cited = [], set()
    for cl in sections.values():
        for c in cl if isinstance(cl, list) else []:
            if isinstance(c, dict):
                if isinstance(c.get("text"), str):
                    texts.append(c["text"])
                cited.update(e.get("id") for e in c.get("evidence") or [] if isinstance(e, dict))
    unused = [e for e in evidence.values() if e["id"] not in cited][:prompts.RECOVER_MAX_PASSAGES]
    info = {"unused": len([e for e in evidence.values() if e["id"] not in cited]), "reviewed": len(unused), "added_claims": 0}
    if not unused:
        return info
    t = time.time()
    extra = llm(prompts.recover(version, kb),
                {"question": question, "already_written": texts,
                 "evidence": [{"id": e["id"], "pmid": e["pmid"], "kind": e["kind"], "section": e["section"], "text": e["text"]}
                              for e in unused]}, 8000, step="recover")
    for sec, cl in (extra.get("sections") or {}).items():
        if sec in ("established", "emerging", "contradictions_limitations") and isinstance(cl, list) \
                and isinstance(sections.setdefault(sec, []), list):
            new = [c for c in cl if isinstance(c, dict)]
            sections[sec].extend(new)
            info["added_claims"] += len(new)
    diag_v4.timing("recover", time.time() - t)
    return info


def _question_facts(result):
    r = result or {}
    return {"status": r.get("status"), "claims": len(r.get("claims") or []), "dropped_claims": r.get("dropped_claims"),
            "evidence_count": r.get("evidence_count"), "total_tokens": (r.get("usage") or {}).get("total_tokens"),
            "seconds": (r.get("usage") or {}).get("seconds")}


@tracing.span("researchos_question", safe_out=_question_facts)
def answer_question(question, limit=None, publication_ids=None, debug=False, history=None,
                    prompt_version=None, frozen=None, coverage=None, recover=None):
    """Answer a question and record what it cost. The result carries a `usage` block (tokens per step, seconds,
    cached) and every question appends a line to backend/logs/usage.jsonl - also when it fails part-way."""
    tracker = usage_v4.start()
    diag_v4.start(rv.cfg())
    result, status = None, "error"
    try:
        result = _answer(question, limit, publication_ids, debug, history, prompt_version, frozen, coverage, recover)
        status = result.get("status", "ok")
        return result
    except usage_v4.BudgetExceeded:
        status = "budget_exceeded"
        raise
    finally:
        info = usage_v4.finish(tracker, cached=bool(result and result.get("cached")))
        diag_v4.finish({"question": (question or "")[:500], "status": status, "tokens": info["total_tokens"],
                        "model_calls": info["model_calls"], "steps": info["steps"]})
        if result is not None:
            result["usage"] = info
        if status != "budget_exceeded":
            usage_v4.write_log({"question": (question or "")[:300], "status": status, "cached": info["cached"],
                                "prompt_version": (result or {}).get("prompt_version"),
                                "claims": len((result or {}).get("claims") or []), "seconds": info["seconds"],
                                "total_tokens": info["total_tokens"], "input_tokens": info["input_tokens"],
                                "output_tokens": info["output_tokens"], "thinking_tokens": info["thinking_tokens"],
                                "steps": info["steps"]})


def _answer(question, limit, publication_ids, debug, history, prompt_version, frozen, coverage=None, recover=None):
    cfg = rv.cfg()
    limit = limit or int(cfg.get("V4_EVIDENCE_LIMIT") or 30)
    version, _, kb = prompts.settings(cfg)
    if prompt_version in prompts.VERSIONS:
        version = prompt_version
    tracing.annotate(knowledge_base=kb, prompt_version=version, format_version=prompts.FORMAT_VERSION,
                     provider=provider(), evidence_limit=limit, coverage=bool(coverage), recover=bool(recover))
    if not frozen:
        talk = small_talk(question, kb)
        if talk:    # no search, no model call, 0 tokens
            return {"question": question, "standalone_question": question, "queries": [], "prompt_version": version,
                    "retrieved_pmids": [], "evidence_count": 0, "status": "not_a_question", "answer": talk,
                    "claims": [], "citations": [], "dropped_claims": 0, "cited_pmids": []}
    coverage = prompts.coverage_enabled(cfg) if coverage is None else bool(coverage)
    recover = prompts.recover_enabled(cfg) if recover is None else bool(recover)
    use_cache = usage_v4.AnswerCache.enabled(cfg) and not history and not frozen
    key = _cache_key(question, publication_ids, limit, version, coverage, recover) if use_cache else None
    if use_cache:
        hit = _CACHE.get(key)
        if hit is not None:
            return dict(hit, cached=True)
    usage_v4.check_budget(cfg)
    asked = question
    pmid_of = rv.publications()
    trace = {}
    if frozen:
        queries, chunks = frozen["queries"], frozen["chunks"]
        diag_v4.put(frozen_evidence=True)
    else:
        t = time.time()
        question = condense(question, history, version)
        floor = rv.min_relevance()
        if floor:     # not about the loaded publications: say so, before any planning or answer-writing tokens are spent
            score = rv.relevance(question, publication_ids)
            diag_v4.put(relevance=round(score, 3), relevance_floor=floor)
            if score < floor:
                return {"question": asked, "standalone_question": question, "queries": [], "prompt_version": version,
                        "retrieved_pmids": [], "evidence_count": 0, "status": "not_relevant", "relevance": round(score, 3),
                        "answer": "I could not find passages in the loaded publications that relate to this. I can only answer "
                                  "scientific questions about the papers in this knowledge base, so please ask about their topics.",
                        "claims": [], "citations": [], "dropped_claims": 0, "cited_pmids": []}
        queries = plan_queries(question, version)
        diag_v4.timing("condense_and_plan", time.time() - t)
        t = time.time()
        chunks = retrieve_for_answer(question, queries, limit, publication_ids, trace)
        diag_v4.timing("retrieval", time.time() - t)
    evidence = build_evidence(chunks, pmid_of)
    diag_v4.put(standalone_question=question, queries=queries, prompt_version=version, evidence_limit=limit,
                planner=prompts.planner_version(cfg), retrieval=trace,
                selected_evidence=[{"id": e["id"], "chunk_id": e["chunk_id"], "pmid": e["pmid"], "kind": e["kind"],
                                    "section": e["section"], "chars": len(e["text"]),
                                    "rrf_score": round(c.get("rrf_score", 0), 5),
                                    "rerank_score": c.get("rerank_score")}
                                   for e, c in zip(evidence.values(), chunks)],
                context_chars=sum(len(e["text"]) for e in evidence.values()))
    by_chunk = {e["chunk_id"]: e["id"] for e in evidence.values()}
    rel = rv.related(set(by_chunk))
    prompt_evidence = [{"id": e["id"], "pmid": e["pmid"], "kind": e["kind"], "section": e["section"],
                        "text": e["text"]} for e in evidence.values()]
    relations = [{"evidence_id": by_chunk[r["chunk_id"]], "relation": r["relation"], "reason": r["reason"],
                  "other_pmid": pmid_of.get(r["other_publication_id"])} for r in rel]
    out = {"question": asked, "standalone_question": question, "queries": queries, "prompt_version": version,
           "retrieved_pmids": sorted({e["pmid"] for e in evidence.values() if e["pmid"]}),
           "evidence_count": len(evidence),
           # the passages the answer is written from, in the order the writer saw them
           "context": [{"id": e["id"], "chunk_id": e["chunk_id"], "pmid": e["pmid"], "kind": e["kind"],
                        "section": e["section"], "rerank_score": c.get("rerank_score"), "cited": False,
                        "text": e["text"][:CONTEXT_TEXT_CHARS]}
                       for e, c in zip(evidence.values(), chunks)]}
    if not evidence:
        return dict(out, status="insufficient_evidence", answer="No relevant evidence found.", claims=[], citations=[])

    t = time.time()
    draft = llm(prompts.claims(version, kb),
        {"question": question, "evidence": prompt_evidence, "relations": relations}, 12000, step="claims")
    diag_v4.timing("claims", time.time() - t)
    cov = None
    if coverage:
        try:
            cov = fill_gaps(question, draft, evidence, pmid_of, publication_ids, version, kb)
        except Exception as exc:   # optional step: never lose the answer because it failed
            if "spending cap" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                raise
            cov = {"gaps": [], "added_claims": 0, "error": f"{type(exc).__name__}: {str(exc)[:160]}"}
        diag_v4.put(coverage=cov)
    if recover:
        try:
            diag_v4.put(recover=recover_unused(question, draft, evidence, version, kb))
        except Exception as exc:   # optional step: never lose the answer because it failed
            if _limit_error(exc):
                raise
            diag_v4.put(recover={"error": f"{type(exc).__name__}: {str(exc)[:160]}"})
    claim_log, quote_stats = [], {"ok": 0, "unknown_evidence_id": 0, "too_short": 0, "not_verbatim": 0, "non_substantive": 0}

    # 1) local verbatim check
    checked, dropped = [], 0
    for sec, claims in (draft.get("sections") or {}).items():
        for c in claims if isinstance(claims, list) else []:
            good, qlog = [], []
            for ev in (c.get("evidence") or []) if isinstance(c, dict) else []:
                src = evidence.get(ev.get("id")) if isinstance(ev, dict) else None
                q = ev.get("quote") if isinstance(ev, dict) else None
                if src and isinstance(q, str) and rv.is_glossary(q) or (src and rv.is_glossary(src["text"])):
                    why = "non_substantive"      # an abbreviation list, contents line or heading chain cannot establish a claim
                elif src and isinstance(q, str) and len(norm(q)) >= prompts.MIN_QUOTE_CHARS and norm(q) in norm(src["text"]):
                    good.append({"id": src["id"], "quote": q})
                    why = "ok"
                else:
                    why = ("unknown_evidence_id" if not src else "too_short"
                           if not (isinstance(q, str) and len(norm(q)) >= prompts.MIN_QUOTE_CHARS) else "not_verbatim")
                quote_stats[why] += 1
                qlog.append({"id": ev.get("id") if isinstance(ev, dict) else None, "check": why,
                             "chars": len(q) if isinstance(q, str) else 0})
            if isinstance(c, dict):
                claim_log.append({"section": sec, "text": (c.get("text") or "")[:400], "quotes": qlog,
                                  "kept_after_quote_check": bool(good)})
            if good and isinstance(c.get("text"), str) and c["text"].strip():
                checked.append({"section": sec, "text": c["text"].strip(), "evidence_type": c.get("evidence_type"),
                                "evidence": good, "aspect": c.get("aspect") if isinstance(c.get("aspect"), str) else None})
            else:
                dropped += 1
    # 2) entailment check, one repair pass for over-reaching claims, re-check
    dropped_verbatim, rejected = dropped, []
    def entail(items):
        v = llm(prompts.verify(version, kb),
            {"claims": [{"i": i, "claim": c["text"], "quotes": [e["quote"] for e in c["evidence"]]}
                        for i, c in enumerate(items)]}, 8192, step="verify")
        return {r.get("i"): r for r in v.get("results", []) if isinstance(r, dict)}
    verdicts = []
    t = time.time()
    if checked:
        ok = entail(checked)
        verdicts = [{"claim": c["text"][:200], "supported": ok.get(i, {}).get("supported"),
                     "reason": ok.get(i, {}).get("reason")} for i, c in enumerate(checked)]
        keep = [c for i, c in enumerate(checked) if ok.get(i, {}).get("supported") is True]
        bad = [(c, ok.get(i, {}).get("reason", "no verdict")) for i, c in enumerate(checked) if c not in keep]
        if bad:
            fixed = llm(prompts.repair(version),
                {"claims": [{"i": i, "claim": c["text"], "reason": r, "quotes": [e["quote"] for e in c["evidence"]]}
                            for i, (c, r) in enumerate(bad)]}, 8192, step="repair")
            texts = {r.get("i"): r.get("text") for r in fixed.get("claims", []) if isinstance(r, dict)}
            retry = [dict(c, text=texts[i].strip()) for i, (c, _) in enumerate(bad)
                     if isinstance(texts.get(i), str) and texts[i].strip()]
            ok2 = entail(retry) if retry else {}
            keep += [c for i, c in enumerate(retry) if ok2.get(i, {}).get("supported") is True]
            rejected = [{"claim": c["text"], "reason": r} for c, r in bad]
            rejected = [x for x in rejected if x["claim"] not in {k["text"] for k in keep}]
        dropped += len(checked) - len(keep)
        checked = keep
    out.update(dropped_verbatim=dropped_verbatim, rejected_by_entailment=rejected)
    diag_v4.timing("verification", time.time() - t)
    diag_v4.put(claims_drafted=claim_log, quote_checks=quote_stats, entailment=verdicts,
                rejected_by_entailment=rejected, dropped_verbatim=dropped_verbatim,
                evidence_ids_cited=sorted({e["id"] for c in checked for e in c["evidence"]}))
    if not checked:
        return dict(out, status="insufficient_evidence",
                    answer="Insufficient verified evidence in the knowledge base.", claims=[], citations=[], dropped_claims=dropped)

    cited_ids = {e["id"] for c in checked for e in c["evidence"]}
    for item in out["context"]:      # which of the passages the writer saw ended up supporting the verified answer
        item["cited"] = item["id"] in cited_ids
    # 3) assemble: one numbered source per publication; passages listed under it
    pub_ref, order = {}, []   # publication key -> ref number; sources in first-cited order
    def pub_key(src): return src["pmid"] or src["publication_id"]
    for c in checked:
        for e in c["evidence"]:
            src = evidence[e["id"]]
            k = pub_key(src)
            if k not in pub_ref:
                pub_ref[k] = len(order) + 1
                order.append({"ref": pub_ref[k], "pmid": src["pmid"], "publication_id": src["publication_id"],
                              "source_file": src["source_file"], "metadata": citation_metadata(src["pmid"]),
                              "passages": [], "_seen": set()})
            entry = order[pub_ref[k] - 1]
            if src["chunk_id"] not in entry["_seen"]:
                entry["_seen"].add(src["chunk_id"])
                entry["passages"].append({"chunk_id": src["chunk_id"], "kind": src["kind"], "collection": src["collection"],
                                          "section": src["section"], "page_candidates": src["page_candidates"],
                                          "page_verified": bool(src.get("page_verified"))})
    for entry in order:
        entry.pop("_seen")
    def refs(c):   # unique, sorted publication numbers for a claim
        return sorted({pub_ref[pub_key(evidence[e["id"]])] for e in c["evidence"]})
    titles = {"established": "Established evidence", "emerging": "Emerging / experimental evidence",
              "contradictions_limitations": "Contradictions and limitations"}
    citations = order
    claims = [dict(c, id=n, citations=refs(c)) for n, c in enumerate(checked, 1)]
    pres = _present(question, claims, evidence, version, entail)
    table = answer_format.evidence_table(claims, evidence, pres["fields"], citation_metadata)
    note = answer_format.currency_note(question, claims)
    if cov is not None:
        done = {norm(c["aspect"]) for c in checked if c.get("aspect")}
        cov["uncovered"] = [g for g in cov.get("gaps", []) if norm(g) not in done]
        diag_v4.put(coverage=cov)
        out["uncovered_aspects"] = cov["uncovered"]
    diag_v4.put(final_claims=[{"section": c["section"], "evidence_type": c.get("evidence_type"),
                               "sources": c["citations"], "pmids": sorted({evidence[e["id"]]["pmid"] for e in c["evidence"]
                                                                          if evidence[e["id"]]["pmid"]}),
                               "quotes": len(c["evidence"])} for c in claims],
                source_passages={str(o["ref"]): len(o["passages"]) for o in order})
    result = dict(out, status="supported", answer=answer_format.markdown(pres["summary"], claims, titles, note),
                  summary=pres["summary"], claims=claims, evidence_table=table, currency_note=note,
                  format_version=prompts.FORMAT_VERSION, citations=citations,
                  dropped_claims=dropped, cited_pmids=sorted({c["pmid"] for c in citations if c["pmid"]}))
    if use_cache:
        _CACHE.put(key, result, cfg)
    return result
