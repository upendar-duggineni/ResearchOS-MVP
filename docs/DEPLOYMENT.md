# Deploying ResearchOS (Render API + Vercel frontend)

## Before you deploy
1. The 18 papers must be loaded in the Atlas cluster you point the API at (KB `research_mvp_18`), with the three vector indexes READY.
2. Use a Gemini key whose project has billing (a free-tier key allows only 20 generation calls a day; one question needs 8 to 10).
3. In Atlas, allow the Render service's outbound addresses (Network Access). While testing, 0.0.0.0/0 works; restrict it afterwards.

## API on Render
1. Render dashboard > New > Blueprint > pick this repository. `render.yaml` defines the service.
2. Enter the secrets Render asks for: `MONGODB_URI`, `GEMINI_API_KEY`, `TEAM_ACCESS_PASSWORD`, `CORS_ORIGINS`.
   * `CORS_ORIGINS` = the exact Vercel address, e.g. `https://your-app.vercel.app` (no trailing slash).
   * In production the API refuses every request when `TEAM_ACCESS_PASSWORD` is unset. The login name is `researchos`.
3. Wait for the health check (`/health`) to pass.

## Frontend on Vercel
1. Vercel > Add New > Project > this repository > Root Directory `frontend`.
2. Environment variable `VITE_API_URL` = the Render service address (no trailing slash). Vite reads it at build time, so redeploy after changing it.

## Tracing and monitoring (optional, LangSmith)
Off by default; nothing is sent. To switch it on, set these in Render's environment (or in `backend/.env` locally):
* `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY=<your key>`; `LANGSMITH_PROJECT=researchos`.
* `LANGSMITH_HIDE_CONTENT=true` (the default) sends only step names, timings, token counts and sizes: no question text,
  no passages, no claims, no answers. Set it to `false` only for debugging with your own team: the full text of every
  question and passage then goes to your LangSmith account.
* Read the traces at smith.langchain.com > Projects > researchos: tokens, cost and seconds per question and per step
  (`llm:plan`, `retrieve`, `llm:claims`, `llm:verify`, `llm:repair`, `llm:summary`, `llm:fields`), errors, and trends.
* Tracing never changes an answer. A tracing failure is ignored and the answer is returned as normal.

## What is not stored on the server
`V4_CACHE=off` and `V4_DIAG=off` keep answers and per-question diagnostics off the server disk. The usage log keeps only question text and token counts, and Render's disk is wiped on every deploy.

## Not part of the deployed service
PDF upload and ingestion need Docling, which `requirements-serve.txt` leaves out on purpose. Ingest locally, then deploy. The upload routes stay behind the same password.
