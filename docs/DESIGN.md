# ResearchOS: Design

## 1. Data (MongoDB `researchos_mvp`, knowledge base `research_mvp_18`)
| Collection | Content | Count |
|---|---|---|
| `text_v4` | prose chunks (`scientific_prose`) and `cross_document_combined` | 2,232 |
| `tables_v4` | table rows (`scientific_table_row`) | 612 |
| `images_v4` | figure captions/regions | 156 |
| `relationships_v4` | cross-document links (hints only) | 1,102 |

Vector indexes: `text_vector_index`, `tables_vector_index`, `images_vector_index` (768 dimensions, cosine,
filters: knowledge_base_id, publication_id, kind, searchable). Embeddings: `gemini-embedding-2`.
Only `searchable: True` chunks are used (1,960 of 3,000); `cross_document_combined` chunks are excluded
because they cannot be cited to one paper. Source file name gives the PMID (e.g. `34640448.pdf`).

## 2. Request flow (`POST /v4/chat`)
0. **Prompts** come from `backend/app/prompts.py`; the version (`v1`/`v2`) is chosen by `V4_PROMPT_VERSION` and is part of the cache key and the result (`prompt_version`).
1. **Condense** (only with history): rewrite the follow-up as a standalone question.
2. **Plan**: the LLM writes up to 5 search queries; the original question is always included.
3. **Retrieve** (`retrieval_v4.py`): one batched embedding call, parallel Atlas vector searches over the three
   collections, plus an in-memory BM25 over the same chunks (no extra Atlas search indexes needed).
   Results fused with reciprocal rank fusion, noise-filtered (reference lists, boilerplate), and capped per
   publication (default half of the limit, `V4_PER_PUB`) so one paper cannot dominate but a single-paper question is not starved
   (a cap of 7 gave the expected paper 136 passages over the 10 benchmark questions; 15 gives 185, with recall still 1.0). Default 30 passages (`V4_EVIDENCE_LIMIT`).
4. **Related hints**: links from `relationships_v4` are added as hints, not as evidence.
5. **Write claims** (`answer_v4.py`): the LLM returns structured claims with evidence-type labels and
   verbatim quotes, using only the supplied passages.
6. **Verify**: a local check that every quote appears verbatim in its passage; then a batched LLM entailment
   check (does the quote support the claim?). Rejected claims get one repair pass and a re-check; remaining
   failures are dropped and reported in `dropped_*` fields.
7. **Assemble**: citations grouped by publication (one numbered source per PMID with a `passages` list and a `metadata` block: title, authors, journal, year, DOI, PMCID, article types, read from `backend/data/publication_metadata.json`; `null` if the PMID has no record).
8. **Cache**: in memory, 100 entries, only for questions without history.

## 3. Key decisions and why
| Decision | Reason |
|---|---|
| Hybrid vector + BM25 | Biomedical terms (gene names, drugs) match better by keyword; vectors catch paraphrase. |
| BM25 in memory | Avoids Atlas free-tier search-index limits; corpus is small. |
| Verbatim quotes + entailment check | Enforces "never fabricate"; claims broader than their quote are rejected. |
| Group citations by PMID | A paper used by several claims appears once. |
| Gemini now, Anthropic later | Team has a Gemini key now; switch with `V4_LLM_PROVIDER`. Embeddings stay on Gemini. |
| `thinking_level=low` | Large latency cut with no visible quality loss. |
| Prompts centralised, two versions | Allows a fair v1-vs-v2 comparison; v1 stays default. v2 = v1 + a coverage/numbers line in the claim prompt only (an earlier, much longer v2 scored lower). Section names and JSON contracts are unchanged. |
| Usage log, daily budget, persistent cache (`usage_v4.py`) | Production cost control without touching what the model reads: repeats cost 0 tokens, spend is visible per step, a limit stops runaway use. |
| Citation metadata from PubMed, verified against the PDFs | The researcher's pack requires title/DOI/authors; the model never writes them. Each record is linked to its PDF by DOI or title (`verified_by`). |
| Reference answers never used at query time | Benchmark is for evaluation only; the system must generalize. |
| Removed ingestion UI, sidebar, preset questions | Single-purpose app on a fixed corpus; any question allowed. |
| No "evidence is limited" message | Team decision. |

## 4. Configuration and errors
Config precedence: `backend/.env`, overridden by process environment (`retrieval_v4.cfg()`). Keys are
listed in README.md. Gemini quirks handled in code: keep the client alive (cached), `max_output_tokens` includes
thinking tokens (set to at least 32768), retry JSON truncation, retry 503/429 with backoff.
HTTP 503 with a readable message for spending-cap or rejected-key errors.

## 5. Frontend
`frontend/src/main.jsx`: connection probe on `/v4/publications`, status chip, login form (Basic auth).
`frontend/src/Ask.jsx`: conversation thread, sends the last 3 answered turns as history, claim sections with
evidence-type tags and expandable quotes, sources grouped by PMID, copy/download JSON, "How this was retrieved".

## 6. Known weaknesses
- Chunk text: some lost characters ("ejection raction"), ~19% of prose chunks were reference lists (filtered at
  query time, not removed), 69 chunks start mid-sentence, `section_path` often empty, uneven coverage per paper.
  Root cause is believed to be PDF extraction (unverified). Fixing needs re-extraction and re-embedding.
- No automated tests for the new modules (offline checks exist only in a scratch folder); the usage log has not yet recorded real runs.
- The abstract, MeSH, licence and full-text URL are not stored. Embedding calls are not counted in the usage log (tiny).
- Single shared password, no HTTPS or rate limiting; in-memory cache lost on restart.
- The old V2/V3 modules and the S3/upload routes were removed; `main.py` serves only the V4 API.

## 7. Source PDFs and metadata
The 18 source PDFs (`<PMID>.pdf`) are in `backend/knowledge_base`. The old 21-paper set and the `ResearchOS-V4` folder
were removed after merging.
One PDF (38676892) is a 261-page book in which the paper is a chapter (title found on page 8).
`scripts/pipeline/fetch_publication_metadata.py` rebuilds the metadata file (PubMed E-utilities, only PMIDs sent).

## 8. Rebuilding or extending the data
No single "add a PDF" command exists. The scripts that built the data are in `backend/scripts/pipeline/`
(chunk, embed, index, load); older experiments were removed (they remain in git history). Adding documents needs a
merged pipeline, PMID mapping and re-embedding.
