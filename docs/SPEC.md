# ResearchOS: Specification

## 1. Goal
A researcher asks any question about the 18 papers in the knowledge base and gets an answer that is
**scientifically similar to what the researcher would write, drawn only from those PDFs, with correct citations**.
It must work for any question, not only the 10 below.

## 2. Scope
- Corpus: 18 PDFs (PMIDs listed in `backend/app/` publication mapping; served at `GET /v4/publications`).
- Users: the research team (shared password).
- Out of scope for now: uploading new documents (the upload routes were removed), page-level citations, multi-language, user accounts.

## 3. Researcher rules (from the researcher's knowledge pack)
1. Never fabricate a PMID, DOI, quote or page number.
2. Show contradictions and limitations, not only agreement.
3. Label the type of evidence (clinical human, human tissue/observational, animal, in-vitro/ex-vivo,
   review/guideline, computational).
4. Every claim must be supported by a passage from a cited paper.
5. Do not show an "evidence is limited" message (team decision).

## 4. Functional requirements
| ID | Requirement |
|---|---|
| F1 | `POST /v4/chat` takes `question`, optional `pmids`, optional `history` (max 6 turns) and returns claims, citations, status. |
| F2 | Claims are grouped into established / emerging / contradictions & limitations. |
| F3 | Each claim carries at least one verbatim quote that exists in a retrieved passage. |
| F4 | Each claim is checked for support by its quotes; unsupported claims are repaired once, then dropped. |
| F5 | Citations are one entry per paper (PMID), listing its passages. Each shows title, authors, journal, year, DOI and PMCID from verified metadata (never written by the model; "unavailable" if missing). Page numbers shown as unverified. |
| F6 | Follow-up questions are rewritten as standalone using recent history. |
| F7 | The UI keeps earlier questions on screen; any free-text question is accepted. |
| F8 | Repeated identical questions are served from cache. |
| F9 | Quota or key errors return HTTP 503 with a readable message. |
| F10 | The 10 benchmark questions and their answers are used for evaluation only, never given to retrieval or answer stages. |
| F11 | Prompts live in one module with selectable versions (`V4_PROMPT_VERSION`); all versions return the same JSON contract. |
| F12 | Every answer records tokens per step and seconds (`backend/logs/usage.jsonl`, shown in the UI); an optional daily token limit refuses new questions with a clear message. |
| F13 | Identical questions are answered from a persistent cache at 0 tokens; the cache can be cleared. |

## 5. Non-functional requirements
- Latency: a new answer in under about 45 s (measured 21-45 s); cached repeat under 1 s.
- Access: HTTP Basic with `TEAM_ACCESS_PASSWORD`; secrets only in `backend/.env`.
- Cost: bounded by `V4_EVIDENCE_LIMIT`, `V4_THINKING` and `V4_DAILY_TOKEN_LIMIT`; estimate 25-40k tokens per new question (the usage log will give the measured figure); repeats cost 0.

## 6. Acceptance criteria (benchmark of 10 researcher questions)
Measured by `backend/scripts/benchmark_researcher_qa.py` against `backend/benchmarks/researcher_qa.json`.

| Metric | Target | Latest measured (run-20261216-192805) |
|---|---|---|
| Retrieval recall (expected papers retrieved) | 1.0 | 1.0 |
| Citation recall (expected papers cited) | >= 0.85 | 0.88 |
| Coverage of expected points (judge, 0-2 scaled) | >= 0.75 | 0.70 |
| Unsupported claims shown | 0 | 0 shown (rejected claims are dropped) |
| Fabricated PMIDs | 0 | 0 |

Run-to-run noise is large; compare averages over several runs, not single runs.

## 7. Coverage of the researcher's knowledge pack
| Requirement | Status |
|---|---|
| Expected answers used for evaluation only | Done |
| Exact evidence span per claim, nothing fabricated, labels (6 types), contradictions shown | Done |
| Metadata per paper (PMID, PMCID, DOI, title, authors, journal, date, article type) | Done for these fields (18 of 18 verified against the PDFs). Not stored: abstract, MeSH terms, license/OA status, full-text URL |
| Chunks keep PMID/DOI, section, page, chunk id | Partial: section often empty, page unverified |
| Per-claim fields: disease, model/species, cell/tissue, target, intervention, comparator, outcome, limitations | Not structured; only in claim text |
| Trials, approvals, guidelines need live sources | Not flagged in v1; v2 prompt states the corpus is dated |
| Separate scores incl. evidence-type classification and contradiction handling | Not yet in the benchmark |
| Manual audit of every citation; at least one conflicting-evidence test | Not done |
| Licence to store and process the PDFs | Team to confirm |
| Expansion to 90 questions and other specialties | Design is disease-agnostic; adding documents is manual |

## 8. Known limits
- Q7 (HFpEF metabolic aspects) and Q10 (fatty infiltration, trigger vs substrate): the 18 papers cover these
  thinly (keyword-count evidence); the researcher's own notes say to add primary studies. Low coverage there
  is partly a corpus limit.
- Page numbers unverified (`verified_page_provenance: false`); all records `production_approved: False`.
- Cross-document relationship links are model-reviewed, not independently verified; used as hints only.

## 9. Open items
- Benchmark v1 against v2 prompts on the same retrieved evidence (needs a benchmark option that saves evidence); keep v1 default until v2 wins.
- Measure real tokens per question from the usage log (logging is built; no real runs logged yet) and choose a daily limit.
- Anthropic key to replace the invalid one; then `V4_LLM_PROVIDER=anthropic` is optional.
- Researcher sign-off on answer quality; extra generalization and out-of-scope question set; unit tests.
- Rename `ResearchOS-V4` old folder after the demo (do not delete; holds source PDFs).
