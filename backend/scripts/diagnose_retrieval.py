"""EVALUATION ONLY. What do the planner and retrieval put into the model's context for one benchmark question?
Reports per planner version: queries, context composition (kind, publication), concept hits, share of the largest concept
and near-duplicate passages. Uses concept patterns from benchmarks/concepts.json for measurement only.

  python -X utf8 scripts/diagnose_retrieval.py Q1 [--repeat 3]
"""
import argparse, json, os, re, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.environ["V4_CACHE"] = "off"
from app import answer_v4 as av, prompts, retrieval_v4 as rv

ap = argparse.ArgumentParser(); ap.add_argument("qid"); ap.add_argument("--repeat", type=int, default=3); ap.add_argument("--limit", type=int, default=30)
args = ap.parse_args()
q = next(x for x in json.loads((ROOT / "benchmarks/researcher_qa.json").read_text(encoding="utf-8"))["questions"] if x["id"] == args.qid)["question"]
concepts = {k: re.compile(v, re.I) for k, v in json.loads((ROOT / "benchmarks/concepts.json").read_text(encoding="utf-8"))[args.qid].items()}
words = lambda t: set(re.findall(r"[a-z0-9]{3,}", t.lower()))

def dup_pairs(ctx):
    ws = [words(d["text"]) for d in ctx]
    return sum(1 for i in range(len(ws)) for j in range(i + 1, len(ws)) if ws[i] and ws[j] and len(ws[i] & ws[j]) / len(ws[i] | ws[j]) >= 0.5)

for planner in prompts.VERSIONS:
    print(f"\n=== planner {planner} ===")
    for n in range(args.repeat):
        queries = av.plan_queries(q, planner=planner)
        ctx = rv.retrieve_v4(queries, limit=args.limit)
        kinds = Counter(("table row" if d["collection"] == "tables_v4" else "figure" if d["collection"] == "images_v4" else "prose") for d in ctx)
        hits = {k: sum(bool(rx.search(d["text"])) for d in ctx) for k, rx in concepts.items()}
        top = max(hits.values()) if hits else 0
        print(f"run {n+1}: {len(queries)} queries | context {dict(kinds)} | pubs {dict(Counter(d['publication_id'][-4:] for d in ctx))}")
        print(f"   queries: {queries[1:]}")
        print(f"   concept chunks in context: {hits} | largest concept share: {top}/{len(ctx)} | near-duplicate pairs: {dup_pairs(ctx)}")
