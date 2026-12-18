"""EVALUATION ONLY. Why does an expected concept miss the answer? Classifies each concept for one benchmark question:

  not in the knowledge base | in the KB but not retrieved | retrieved but cut by context selection |
  in the context but ignored by claim writing | in the claims | in the direct answer

Concept patterns come from benchmarks/concepts.json and are used ONLY here, never by the answer pipeline.

  python -X utf8 scripts/diagnose_coverage.py Q1 [--runs 2] [--prompt v1|v2] [--coverage]
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["V4_CACHE"] = "off"
from app import answer_v4 as av, prompts, retrieval_v4 as rv

ap = argparse.ArgumentParser()
ap.add_argument("qid")
ap.add_argument("--runs", type=int, default=1)
ap.add_argument("--prompt", choices=list(prompts.VERSIONS))
ap.add_argument("--coverage", action="store_true")
ap.add_argument("--recover", action="store_true", help="review retrieved passages no claim uses (stage 2b)")
ap.add_argument("--freeze", action="store_true", help="retrieve once and answer every run from the same evidence (isolates prompt effects)")
ap.add_argument("--evidence-file", help="with --freeze: reuse (or create) this evidence file so several configurations see identical passages")
ap.add_argument("--json", help="write the raw results here")
args = ap.parse_args()
q = next(x for x in json.loads((ROOT / "benchmarks/researcher_qa.json").read_text(encoding="utf-8"))["questions"] if x["id"] == args.qid)
concepts = {k: re.compile(v, re.I) for k, v in json.loads((ROOT / "benchmarks/concepts.json").read_text(encoding="utf-8"))[args.qid].items()}
db, kb = rv._db(), rv.kb_id()
chunks = [d for coll in rv.COLLECTIONS for d in db[coll].find({"knowledge_base_id": kb, "searchable": True, "kind": {"$ne": rv.CROSS_KIND}},
                                                               {"text": 1, "publication_id": 1, "chunk_id": 1})]
print(f"knowledge base {kb}: {len(chunks)} chunks from {len({d['publication_id'] for d in chunks})} publications")
in_kb = {k: [d for d in chunks if rx.search(d["text"])] for k, rx in concepts.items()}
rows = []
frozen = None
if args.freeze:
    ef = Path(args.evidence_file) if args.evidence_file else None
    if ef and ef.exists():
        frozen = json.loads(ef.read_text(encoding="utf-8"))
    else:
        frozen = av.gather_evidence(q["question"])
        if ef:
            ef.write_text(json.dumps(frozen, ensure_ascii=False), encoding="utf-8")
for run in range(args.runs):
    r = av.answer_question(q["question"], prompt_version=args.prompt, coverage=args.coverage, recover=args.recover, frozen=frozen)
    claims = " ".join(c["text"] + " " + " ".join(e["quote"] for e in c["evidence"]) for c in r["claims"])
    summary = " ".join(s["text"] for p in r.get("summary", []) for s in p)
    queries = r["queries"]
    if frozen:
        ctx = frozen["chunks"]; wide = ctx
    else:
        ctx = rv.retrieve_v4(queries, limit=int(rv.cfg().get("V4_EVIDENCE_LIMIT") or 30))
        wide = rv.retrieve_v4(queries, limit=50)
    row = {"run": run + 1, "claims": len(r["claims"]), "tokens": r["usage"]["total_tokens"], "seconds": r["usage"]["seconds"],
           "queries": queries, "publications_in_context": len({d["publication_id"] for d in ctx}), "concepts": {}}
    for k, rx in concepts.items():
        row["concepts"][k] = {"kb_chunks": len(in_kb[k]), "retrieved_top50": sum(bool(rx.search(d["text"])) for d in wide),
                              "in_context": sum(bool(rx.search(d["text"])) for d in ctx),
                              "in_claims": bool(rx.search(claims)), "in_answer": bool(rx.search(summary))}
    rows.append(row)
    print(f"\nrun {run + 1}: {row['claims']} claims, {row['tokens']} tokens, {row['seconds']}s, {row['publications_in_context']} publications in context")
    print("queries:", queries)
    print(f"{'concept':<18}{'KB chunks':>10}{'top50':>7}{'context':>9}{'claims':>8}{'answer':>8}   state")
    for k, v in row["concepts"].items():
        state = ("NOT IN KNOWLEDGE BASE" if not v["kb_chunks"] else "in KB, never retrieved" if not v["retrieved_top50"]
                 else "retrieved, cut by context selection" if not v["in_context"]
                 else "in context, ignored by claim writing" if not v["in_claims"]
                 else "in claims, missing from direct answer" if not v["in_answer"] else "covered")
        print(f"{k:<18}{v['kb_chunks']:>10}{v['retrieved_top50']:>7}{v['in_context']:>9}{str(v['in_claims']):>8}{str(v['in_answer']):>8}   {state}")
if args.runs > 1:
    print(f"\nSUMMARY over {args.runs} runs ({'frozen evidence' if args.freeze else 'fresh retrieval'}; prompt {args.prompt or 'default'}; coverage {args.coverage}; recover {args.recover}):")
    print("claims per run:", [r["claims"] for r in rows], "| mean tokens:", sum(r["tokens"] for r in rows) // len(rows))
    for k in concepts:
        print(f"  {k:<18} in context {sum(r['concepts'][k]['in_context']>0 for r in rows)}/{len(rows)}   in claims {sum(r['concepts'][k]['in_claims'] for r in rows)}/{len(rows)}   in direct answer {sum(r['concepts'][k]['in_answer'] for r in rows)}/{len(rows)}")
if args.json:
    Path(args.json).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
