from app import answer_format as af
from app import answer_v4 as av

CLAIMS = [
    {"section": "established", "text": "Drug A reduced hospitalisation by 26% in humans.", "evidence_type": "clinical human",
     "evidence": [{"id": "E1", "quote": "Drug A reduced hospitalisation by 26% (HR 0.74; 95% CI 0.65-0.85)."},
                  {"id": "E3", "quote": "Drug A improved walking distance in rats."}], "citations": [1, 3]},
    {"section": "emerging", "text": "Knockout mice developed vascular remodelling.", "evidence_type": "animal",
     "evidence": [{"id": "E2", "quote": "Knockout mice developed vascular remodelling after hypoxia."}], "citations": [2]},
    {"section": "contradictions_limitations", "text": "The effect was not seen in the in vitro model.",
     "evidence_type": "in-vitro/ex-vivo", "evidence": [{"id": "E2", "quote": "No effect was seen in the cell model."}],
     "citations": [2]},
]
EVIDENCE = {
    "E1": {"id": "E1", "pmid": "111", "publication_id": "PMID111", "kind": "scientific_prose", "section": "Results",
           "page_candidates": [4], "page_verified": True,
           "text": "In a randomised trial of adults with heart failure, Drug A reduced hospitalisation by 26% (HR 0.74; 95% CI 0.65-0.85)."},
    "E2": {"id": "E2", "pmid": None, "publication_id": "UPLx", "kind": "scientific_prose", "section": "Discussion",
           "page_candidates": None, "text": "Knockout mice developed vascular remodelling after hypoxia. No effect was seen in the cell model."},
    "E3": {"id": "E3", "pmid": "333", "publication_id": "PMID333", "kind": "scientific_prose", "section": "Results",
           "page_candidates": [9], "text": "Drug A improved walking distance in rats with pulmonary hypertension."},
}


def test_summary_keeps_only_grounded_sentences():
    raw = {"paragraphs": [[
        {"text": "Drug A lowered hospitalisation by 26% in people.", "claims": [1]},          # ok
        {"text": "Drug A lowered hospitalisation by 40%.", "claims": [1]},                   # number not in the claim
        {"text": "Drug A is described in PMID 123456.", "claims": [1]},                      # identifier in the sentence
        {"text": "Mice developed remodelling.", "claims": [9]},                              # no such claim
        {"text": "Mice developed remodelling.", "claims": []},                               # names no claim
    ], [{"text": "Mice developed vascular remodelling in a hypoxia model.", "claims": [2]}]]}
    paragraphs, dropped = af.check_summary(raw, CLAIMS)
    assert [[s["text"] for s in p] for p in paragraphs] == [
        ["Drug A lowered hospitalisation by 26% in people."], ["Mice developed vascular remodelling in a hypoxia model."]]
    assert len(dropped) == 4
    assert af.check_summary({"oops": 1}, CLAIMS) == ([], [])      # a malformed reply is harmless


def test_numbers_ignore_names_and_separators():
    assert af.numbers("BMPR2 and TGFb1 in 1,102 pairs, HR 0.74") == {"1102", "0.74"}


def test_fields_come_only_from_their_own_record_passage():
    recs = af.records(CLAIMS)
    assert [(n, e["id"]) for n, _, e in recs] == [(1, "E1"), (1, "E3"), (2, "E2"), (3, "E2")]
    raw = {"fields": [
        {"i": 1, "disease": "heart failure", "model_species": "rats", "outcome": "reduced hospitalisation by 26%"},   # 'rats' is only in E3
        {"i": 2, "model_species": "rats", "disease": "pulmonary hypertension", "intervention": "Drug A"},
        {"i": 3, "model_species": "Knockout mice", "disease": "x " * 20},                                               # too long: removed
    ]}
    f = af.check_fields(raw, [EVIDENCE[e["id"]]["text"] for _, _, e in recs], av.norm)
    assert f[1]["disease"] == "heart failure" and f[1]["outcome"] == "reduced hospitalisation by 26%"
    assert f[1]["model_species"] == ""                       # a detail of the OTHER study must not leak into this record
    assert f[2]["model_species"] == "rats" and f[2]["intervention"] == "Drug A"
    assert f[3]["model_species"] == "Knockout mice" and f[3]["disease"] == ""
    assert f[4]["disease"] == ""                              # record the model skipped: all empty


def test_currency_note_only_for_changing_topics():
    assert af.currency_note("Which drugs are approved for this disease?", CLAIMS)
    assert af.currency_note("What does the receptor do?", [{"text": "The receptor binds ligand."}]) is None
    assert af.currency_note("What does the receptor do?", [{"text": "A phase 3 trial reported benefit."}])


def test_one_table_row_per_evidence_record_with_metadata_not_model():
    fields = {r: {f: "" for f in af.FIELD_NAMES} for r in range(1, 5)}
    meta = {"111": {"doi": "10.1/x", "title": "T", "article_types": ["Review", "Journal Article"]}}
    rows = af.evidence_table(CLAIMS, EVIDENCE, fields, lambda pmid: meta.get(pmid))
    assert len(rows) == 4 and [r["claim_id"] for r in rows] == [1, 1, 2, 3]       # claim 1 has two sources -> two rows
    first, second = rows[0], rows[1]
    assert first["source"]["pmid"] == "111" and first["source"]["doi"] == "10.1/x" and first["source"]["title"] == "T"
    assert first["source"]["publication_type"] == "Review, Journal Article"       # publication type is kept apart from study type
    assert first["study_type"] == "clinical human" and first["source"]["page_verified"] is True
    assert second["source"]["pmid"] == "333" and second["source"]["doi"] is None and second["source"]["page_verified"] is False
    assert rows[2]["source"]["pmid"] is None                                       # an upload without a PMID stays empty


def test_markdown_puts_the_answer_first():
    summary = [[{"text": "Drug A lowered hospitalisation.", "claims": [1], "citations": [1]}]]
    titles = {"established": "Established evidence", "emerging": "Emerging", "contradictions_limitations": "Limits"}
    md = af.markdown(summary, CLAIMS, titles, af.CURRENCY_NOTE)
    assert md.startswith("## Answer\nDrug A lowered hospitalisation.[1]")
    assert md.index("## Answer") < md.index("## May be out of date") < md.index("## Established evidence")   # the note sits right under the answer
    assert af.markdown([], CLAIMS, titles, None).startswith("## Established evidence")   # no summary: findings only


def test_present_end_to_end_with_a_misbehaving_model(monkeypatch):
    def fake_llm(instruction, data, max_tokens=0, tries=5, step=None):
        if step == "summary":
            return {"paragraphs": [[{"text": "Drug A lowered hospitalisation by 26%.", "claims": [1]},
                                    {"text": "Drug A lowered mortality by 90%.", "claims": [1]}],      # invented number
                                   [{"text": "Mice developed vascular remodelling.", "claims": [2]}]]}
        assert [r["passage"] for r in data["records"]] == [EVIDENCE[i]["text"] for i in ("E1", "E3", "E2", "E2")]   # one record per claim x quote,
        assert "passages" not in data                                                                  # each with its OWN passage text
        return {"fields": [{"i": 1, "disease": "heart failure", "model_species": "rats"},               # 'rats' is not in E1
                           {"i": 3, "model_species": "Knockout mice"}]}
    monkeypatch.setattr(av, "llm", fake_llm)
    entail = lambda items: {i: {"supported": "Mice" not in x["text"]} for i, x in enumerate(items)}   # verifier rejects the mouse sentence
    out = av._present("q", [dict(c, id=i) for i, c in enumerate(CLAIMS, 1)], EVIDENCE, "v1", entail)
    assert [[s["text"] for s in p] for p in out["summary"]] == [["Drug A lowered hospitalisation by 26%."]]
    assert out["summary"][0][0]["citations"] == [1, 3]
    assert out["fields"][1]["disease"] == "heart failure" and out["fields"][1]["model_species"] == ""
    assert out["fields"][3]["model_species"] == "Knockout mice"


def test_present_survives_a_failing_model(monkeypatch):
    def broken(*a, **k):
        raise ValueError("bad json")
    monkeypatch.setattr(av, "llm", broken)
    out = av._present("q", [dict(c, id=i) for i, c in enumerate(CLAIMS, 1)], EVIDENCE, "v1", lambda items: {})
    assert out["summary"] == [] and out["fields"][1]["disease"] == ""        # the verified claims still stand


def test_recover_reviews_only_passages_no_claim_uses(monkeypatch):
    seen = {}
    def fake_llm(instruction, data, max_tokens=0, tries=5, step=None):
        seen.update(step=step, ids=[e["id"] for e in data["evidence"]], written=data["already_written"])
        return {"sections": {"emerging": [{"text": "Metabolic changes are implicated.", "evidence_type": "review/guideline",
                                           "evidence": [{"id": "E4", "quote": "metabolic changes are implicated"}]}],
                             "not_a_section": [{"text": "ignored"}]}}
    monkeypatch.setattr(av, "llm", fake_llm)
    evidence = dict(EVIDENCE, E4={"id": "E4", "pmid": "444", "kind": "scientific_prose", "section": "Intro", "text": "..."})
    draft = {"sections": {"established": [dict(CLAIMS[0], evidence=[{"id": "E1", "quote": "q"}])]}}
    info = av.recover_unused("q", draft, evidence, "v1", "kb")
    assert seen["step"] == "recover" and seen["ids"] == ["E2", "E3", "E4"]         # E1 is used, so it is not reviewed again
    assert seen["written"] == [CLAIMS[0]["text"]]
    assert info == {"unused": 3, "reviewed": 3, "added_claims": 1}
    assert len(draft["sections"]["emerging"]) == 1 and "not_a_section" not in draft["sections"]
    # nothing unused -> no model call at all
    monkeypatch.setattr(av, "llm", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no call expected")))
    all_used = {"sections": {"x": [{"text": "t", "evidence": [{"id": i, "quote": "q"} for i in evidence]}]}}
    assert av.recover_unused("q", all_used, evidence, "v1", "kb")["added_claims"] == 0


def test_passage_window_sends_only_text_around_the_quote():
    text = ("Intro sentence about something else. " * 40) + "Mice given drug A showed reduced pressure. " + ("Later sentence. " * 60)
    quote = "Mice given drug A showed reduced pressure."
    w = af.passage_window(text, quote, lambda s: " ".join(s.split()).lower())
    assert quote in w and len(w) < len(text) / 2 and w in text
    assert af.passage_window("short passage with the quote inside", "the quote", lambda s: s) == "short passage with the quote inside"
    assert len(af.passage_window("x " * 5000, "not there", lambda s: s)) <= 1400       # unlocatable quote: capped start


def test_study_details_step_can_be_switched_off():
    from app import prompts
    assert prompts.fields_enabled({}) is True and prompts.fields_enabled({"V4_FIELDS": "off"}) is False
    assert prompts.fields_enabled({"V4_FIELDS": "on"}) is True


# ---- Gemini re-ranker (V4_RERANK)
def _chunks(n):
    return [{"chunk_id": f"c{i}", "publication_id": f"p{i % 3}", "kind": "text", "collection": "t",
             "text": f"passage {i}", "rrf_score": 1 / i} for i in range(1, n + 1)]


def test_rerank_puts_the_best_passage_first_and_ties_keep_retrieval_order(monkeypatch):
    seen = {}

    def fake(instr, data, *a, **k):
        seen["n"] = len(data["passages"]); seen["step"] = k.get("step")
        return {"scores": [{"i": 1, "s": 2}, {"i": 2, "s": 9}, {"i": 3, "s": 2}, {"i": 4, "s": 9}]}
    monkeypatch.setattr(av, "llm", fake)
    out = av.rerank("q", _chunks(4))
    assert [c["chunk_id"] for c in out] == ["c2", "c4", "c1", "c3"] and out[0]["rerank_score"] == 9
    assert seen == {"n": 4, "step": "rerank"}


def test_rerank_fails_open_on_errors_and_partial_scores(monkeypatch):
    monkeypatch.setattr(av, "llm", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert [c["chunk_id"] for c in av.rerank("q", _chunks(4))] == ["c1", "c2", "c3", "c4"]
    monkeypatch.setattr(av, "llm", lambda *a, **k: {"scores": [{"i": 4, "s": 10}]})      # skipped most passages
    assert [c["chunk_id"] for c in av.rerank("q", _chunks(4))] == ["c1", "c2", "c3", "c4"]
    monkeypatch.setattr(av, "llm", lambda *a, **k: {"scores": "garbage"})
    assert [c["chunk_id"] for c in av.rerank("q", _chunks(4))] == ["c1", "c2", "c3", "c4"]


def test_rerank_does_not_hide_a_provider_quota_error(monkeypatch):
    import pytest
    monkeypatch.setattr(av, "llm", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("429 RESOURCE_EXHAUSTED")))
    with pytest.raises(RuntimeError):
        av.rerank("q", _chunks(4))


def test_rerank_is_off_by_default_and_retrieves_normally(monkeypatch):
    from app import prompts
    assert prompts.rerank_enabled({}) is False and prompts.rerank_enabled({"V4_RERANK": "on"}) is True
    calls = []
    monkeypatch.setattr(av.rv, "cfg", lambda: {})
    monkeypatch.setattr(av, "_retrieve", lambda *a, **k: calls.append(k) or _chunks(3))
    monkeypatch.setattr(av, "llm", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no model call expected")))
    assert len(av.retrieve_for_answer("q", ["q"], 10, None)) == 3
    assert calls[0]["limit"] == 10


def test_rerank_on_widens_the_pool_then_keeps_the_best(monkeypatch):
    calls = []
    monkeypatch.setattr(av.rv, "cfg", lambda: {"V4_RERANK": "on"})
    monkeypatch.setattr(av, "_retrieve", lambda *a, **k: calls.append(k) or _chunks(15))
    monkeypatch.setattr(av, "llm", lambda *a, **k: {"scores": [{"i": i, "s": i / 2} for i in range(1, 16)]})   # last = best (scores stay within 0-10)
    trace = {}
    out = av.retrieve_for_answer("q", ["q"], 10, None, trace)
    assert calls[0]["limit"] == 15 and calls[0]["per_pub"] == 15
    assert len(out) == 10 and out[0]["chunk_id"] == "c15" and trace["rerank"] == {"candidates": 15, "kept": 10, "scored": 15}


def test_context_entries_carry_the_passage_text_capped():
    assert av.CONTEXT_TEXT_CHARS >= 1000
