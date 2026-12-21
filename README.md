# ResearchOS

A question-answering app over **18 cardiovascular research PDFs** (PAH, HFpEF, cardiac fibrosis, AF).
You type a question; it answers from the papers, with claims, verbatim quotes and citations by paper.

- Requirements and acceptance criteria: [docs/SPEC.md](docs/SPEC.md)
- How it is built and why: [docs/DESIGN.md](docs/DESIGN.md)

## Stack
React + Vite (frontend) · FastAPI (backend) · MongoDB Atlas (`researchos_mvp`, knowledge base `research_mvp_18`) ·
Gemini (`gemini-embedding-2` at 768 dimensions for search; Gemini or Anthropic for writing answers).

## Run it (Windows PowerShell)
Open two terminals in the repo root.

```powershell
.\run-backend.ps1     # API on http://localhost:8000   (health check: http://localhost:8000/)
.\run-frontend.ps1    # UI  on http://localhost:5173   (runs npm install on first use)
```

Open http://localhost:5173. If it asks for a password, that is `TEAM_ACCESS_PASSWORD` from `backend/.env`
(username `researchos`). With no `TEAM_ACCESS_PASSWORD` set and `APP_ENV=development` there is no login.

## Configuration: `backend/.env`
This is the only `.env` the running app reads (secrets; git-ignored). The frontend needs none by default
(`frontend/.env.example` shows the optional `VITE_API_URL`).

| Key | Meaning |
|---|---|
| `MONGODB_URI` | Atlas connection string |
| `GEMINI_API_KEY` | Used for query embeddings and, by default, answer writing |
| `GEMINI_MODEL` | Answer model (currently `gemini-3.5-flash`) |
| `V4_LLM_PROVIDER` | `gemini` (default) or `anthropic` |
| `V4_THINKING` | Gemini thinking level, default `low` (faster, cheaper) |
| `V4_EVIDENCE_LIMIT` | Passages sent to the model, default 30 (lower = cheaper) |
| `V4_PER_PUB` | Max passages from one paper in the retrieved set, default half of `V4_EVIDENCE_LIMIT` (15 of 30). Lower = more papers, higher = more depth per paper |
| `V4_PROMPT_VERSION` | `v1` (default, original prompts) or `v2` (v1 plus a coverage/numbers line in the claim prompt; not adopted) |
| `V4_DAILY_TOKEN_LIMIT` | Max tokens per day for new (uncached) questions; `0`/unset = no limit. Over the limit, new questions get a clear message; saved answers still work |
| `V4_CACHE` / `V4_CACHE_MAX` | Saved answers on disk: `off` disables (default on), max entries default 500 |
| `V4_MAX_QUERIES` | Maximum planned search queries, default 5 |
| `V4_KB_DESCRIPTION` | One-line description of the knowledge base, used by the v2 prompts |
| `TEAM_ACCESS_PASSWORD` | Password for the Basic-auth login |
| `CORS_ORIGINS` | Allowed UI origins, default `localhost:5173` |

Never print or commit this file.

## Repo layout
```
backend/app/retrieval_v4.py     search: vector + BM25, fusion, noise filter
backend/app/answer_v4.py        answer pipeline: plan, claims, verify, assemble
backend/app/prompts.py          every LLM prompt (v1 original, v2 upgraded)
backend/data/publication_metadata.json   title/authors/journal/year/DOI/PMCID for the 18 PMIDs
backend/app/main.py             FastAPI routes (/v4/chat, /v4/publications, /v4/feedback, /v4/usage, /health)
backend/app/feedback_v4.py      researcher feedback on answers, stored in Atlas (feedback_v4)
backend/app/tracing.py          optional LangSmith tracing (off by default, content hidden)
backend/benchmarks/             researcher's 10 questions + scored run results
backend/scripts/benchmark_researcher_qa.py   scores the system against the 10 questions
backend/scripts/check_gemini.py   checks the Gemini key works for search and answer writing
backend/scripts/show_diagnostics.py   prints what happened at each stage for the latest question
backend/app/diag_v4.py          per-question diagnostics log (backend/logs/diagnostics.jsonl; V4_DIAG=off disables)
backend/scripts/pipeline/       scripts that built the data in MongoDB (re-run only to rebuild)
backend/app/ingestion_v4.py    Docling chunking library (no route calls it; used by pipeline scripts)
frontend/src/                   Ask.jsx (the app), main.jsx (connection + login)
```

## Source PDFs and citation metadata
- The 18 source PDFs (named `<PMID>.pdf`) are in `backend/knowledge_base`, with the XML for four of them in
  `backend/knowledge_base/xml_files`. The old 21-paper set and the separate `ResearchOS-V4` folder have been removed.
- Citations show title, authors, journal, year, DOI and PMCID from `backend/data/publication_metadata.json`,
  never from the model. To rebuild it (sends only the 18 public PMIDs to PubMed; no LLM calls):
  `python scripts/pipeline/fetch_publication_metadata.py --pdf-dir <folder with the PMID PDFs>`.
  Each record is verified against its PDF (DOI or title) and shows how in `verified_by`.

## Prompts
All prompts are in `backend/app/prompts.py`. `v1` is the original text. `v2` is v1 plus one coverage/numbers instruction in
the claim-writing prompt (the only difference). Switching is `V4_PROMPT_VERSION` in `backend/.env`. In two benchmark runs v2 was
not clearly better than v1 (differences within run-to-run noise, and one answer failed), so v1 stays the default.

## Benchmark
```powershell
cd backend
python scripts/benchmark_researcher_qa.py            # all 10 questions, with LLM judge
python scripts/benchmark_researcher_qa.py --only Q1 Q4 --no-judge
python scripts/benchmark_researcher_qa.py --compare --dry-run    # plan + rough cost, no API calls
python scripts/benchmark_researcher_qa.py --compare [--repeat 2] # v1 vs v2 prompts on identical frozen evidence
```
`--compare` saves the retrieved passages once (`backend/benchmarks/evidence/frozen.json`, git-ignored) and answers each
question with both prompt versions from them, so score differences come from the prompts. It stops and saves partial
results if the Gemini cap is hit. Results so far (single runs, noisy): run 1 v1 0.82 vs old long v2 0.75; run 2 v1 0.76 vs v2 0.78 on 8 comparable questions, stopped
by the Gemini cap before Q10. v1 stays the default. Benchmarks skip the saved-answer cache unless you pass `--use-cache`.

## Cost and usage
- Every question appends a line to `backend/logs/usage.jsonl` (tokens in/out/thinking per step, seconds, status; also for
  questions that fail part-way). The UI shows `N tokens · Ns` or `saved answer · 0 tokens` under each answer.
- `GET /v4/usage` shows today's tokens, the daily limit and the average per answer. `POST /v4/cache/clear` forgets saved answers
  (do this after changing prompts or data). Both need the team login.
- Saved answers live in `backend/cache/answers.json`; an identical question (case and spacing ignored) costs 0 tokens, even
  after a restart. The key includes the model, evidence limit, per-paper cap and prompt version.
- A spending-cap error now fails at once (no 75 s of retries). `logs/` and `cache/` are git-ignored.
This **spends API tokens** (roughly 25-40k per question). Results go to `backend/benchmarks/results/`.
- Every freshly answered question also writes a diagnostics line to `backend/logs/diagnostics.jsonl`: the queries, every
  passage kept or cut (with scores and the reason), each quote check, each entailment verdict, the claim-to-paper
  mapping and the timings. Read it with `python scripts/show_diagnostics.py`. Answers served from the cache are not
  re-recorded; use `V4_CACHE=off` or a new question to see one. `V4_DIAG=off` disables it.

## Greetings and off-topic input
- Greetings, thanks and "help" get a short reply with no search and no tokens (`status: not_a_question`).
- Any other question is first compared with the loaded papers: if its best-matching passage scores below `V4_MIN_RELEVANCE`
  (default 0.82; on-topic questions measured 0.83-0.92, off-topic input 0.74-0.81 with gemini-embedding-2 at 768 dimensions), the app
  replies that it cannot find related passages (`status: not_relevant`) and spends no model tokens. `V4_MIN_RELEVANCE=off`
  disables it. Known limit: a bare abbreviation such as "AF" scores about 0.79 and is refused; "atrial fibrillation" works.
  Re-measure the threshold if the embedding model or the knowledge base changes.

## Known problems
- Gemini has a monthly spending cap per project; when hit, the UI shows a clear message (HTTP 503).
- Page numbers are not verified; the UI marks them "unverified".
- Chunk text has minor lost characters; see DESIGN.md.
