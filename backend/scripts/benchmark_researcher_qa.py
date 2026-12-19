"""Run the researcher's 10 questions and score the answers (0/1/2 per expected point).

Expected points/criteria are used ONLY for scoring, never given to the answer pipeline.

Usage (from backend/):
  python -X utf8 scripts/benchmark_researcher_qa.py [--only Q1 Q4] [--no-judge]       # normal run (default prompts)
  python -X utf8 scripts/benchmark_researcher_qa.py --prompt v2                         # one run with prompt set v2
  python -X utf8 scripts/benchmark_researcher_qa.py --compare [--repeat 2]              # v1 vs v2 on IDENTICAL evidence
  python -X utf8 scripts/benchmark_researcher_qa.py --compare --dry-run                 # show the plan, no API calls

--compare freezes the retrieved passages once (benchmarks/evidence/frozen.json, reused on later runs; delete the
file to re-retrieve) and answers every question with each prompt version from that same evidence, so a score
difference comes from the prompts and not from retrieval. The frozen file is also a record of what the model saw.
Note: the planner is run once with v1 when freezing, so the v2 *planner* prompt is not part of --compare; that needs
an end-to-end run (--prompt v2 without --compare).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import prompts
from app.answer_v4 import answer_question, gather_evidence, llm, RULES

ap = argparse.ArgumentParser()
ap.add_argument("--only", nargs="*")
ap.add_argument("--no-judge", action="store_true")
ap.add_argument("--prompt", choices=list(prompts.VERSIONS), help="run with this prompt version (default: V4_PROMPT_VERSION)")
ap.add_argument("--compare", action="store_true", help="compare v1 and v2 on the same frozen evidence")
ap.add_argument("--recover-compare", action="store_true", help="compare the unused-passage recovery step off vs on (stage 2b) on the same frozen evidence")
ap.add_argument("--coverage-compare", action="store_true", help="compare coverage check off vs on (stage 3) on the same frozen evidence")
ap.add_argument("--repeat", type=int, default=1, help="runs per question and version (averages out model noise)")
ap.add_argument("--evidence", default=str(ROOT / "benchmarks/evidence/frozen.json"), help="frozen evidence file for --compare")
ap.add_argument("--use-cache", action="store_true", help="allow saved answers (off by default so every run is measured fresh)")
ap.add_argument("--dry-run", action="store_true", help="print the plan and rough call counts; make no API calls")
args = ap.parse_args()
if args.coverage_compare or args.recover_compare:
    args.compare = True
RECOVER = {"recover-off": False, "recover-on": True}
VARIANTS = ([("recover-off", False), ("recover-on", False)] if args.recover_compare
            else [("cov-off", False), ("cov-on", True)] if args.coverage_compare else [(v, None) for v in prompts.VERSIONS])
if not args.use_cache:
    os.environ["V4_CACHE"] = "off"      # rv.cfg() lets the environment override .env

data = json.loads((ROOT / "benchmarks/researcher_qa.json").read_text(encoding="utf-8"))["questions"]
if args.only:
    data = [q for q in data if q["id"] in args.only]
out_dir = ROOT / "benchmarks/results"
out_dir.mkdir(exist_ok=True)
ev_path = Path(args.evidence)
LIMIT_ERRORS = ("RESOURCE_EXHAUSTED", "spending cap", "429")


class StopRun(Exception):
    pass


def is_limit(exc):
    return any(k in str(exc) for k in LIMIT_ERRORS)


def score(q, r):
    """Judge one answer against the expected points (same judge for every version)."""
    j = llm(RULES + "You are grading a generated answer against an expert's expected key points. For each point score "
            "0 = absent/incorrect, 1 = partly correct or weakly supported, 2 = accurate and adequately covered. "
            "Judge only from the answer text. Return {\"scores\":[{\"point\":string,\"score\":0|1|2,\"note\":string}]}.",
            {"answer": r["answer"], "expected_points": q["expected_points"], "criteria": q["criteria"]}, 4096)
    sc = [s for s in j.get("scores", []) if s.get("score") in (0, 1, 2)]
    return sc, round(sum(s["score"] for s in sc) / (2 * len(q["expected_points"])), 2)


def run_one(q, version=None, frozen=None, coverage=None, label=None, recover=None):
    t0 = time.time()
    try:
        r = answer_question(q["question"], prompt_version=version, frozen=frozen, coverage=coverage, recover=recover)
    except Exception as exc:
        if is_limit(exc):
            raise StopRun(f"{type(exc).__name__}: {str(exc)[:200]}")
        r = {"status": "error", "answer": "", "claims": [], "citations": [], "error": f"{type(exc).__name__}: {exc}"}
    exp = set(q["pmids"])
    retrieved, cited = set(r.get("retrieved_pmids", [])), set(r.get("cited_pmids", []))
    kept, dropped = len(r.get("claims", [])), r.get("dropped_claims", 0)
    row = {"id": q["id"], "question": q["question"], "prompt_version": label or r.get("prompt_version", version),
           "status": r["status"], "seconds": round(time.time() - t0, 1),
           "expected_pmids": sorted(exp), "retrieved_pmids": sorted(retrieved), "cited_pmids": sorted(cited),
           "retrieval_recall": round(len(exp & retrieved) / len(exp), 2),
           "citation_recall": round(len(exp & cited) / len(exp), 2),
           "claims_kept": kept, "claims_dropped": dropped,
           "unsupported_rate": round(dropped / (kept + dropped), 2) if kept + dropped else None,
           "tokens": (r.get("usage") or {}).get("total_tokens"), "answer": r["answer"], "error": r.get("error"),
           "uncovered_aspects": r.get("uncovered_aspects")}
    if not args.no_judge and r["status"] == "supported":
        try:
            row["point_scores"], row["coverage"] = score(q, r)
        except Exception as exc:
            if is_limit(exc):
                raise StopRun(f"{type(exc).__name__}: {str(exc)[:200]}")
            row["error"] = f"judge failed: {type(exc).__name__}: {exc}"
    return row


def line(row, tag=""):
    print(f"{row['id']:>3} {tag}{row['status']:<22} retrieval={row['retrieval_recall']} cite={row['citation_recall']} "
          f"claims={row['claims_kept']}/{row['claims_kept'] + row['claims_dropped']} coverage={row.get('coverage')} "
          f"{row['seconds']}s tokens={row.get('tokens')} {row['error'] or ''}")


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def save(results, stem, md):
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (out_dir / f"{stem}-{stamp}.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    (out_dir / f"{stem}-{stamp}.md").write_text("\n".join(md), encoding="utf-8")
    print("saved", out_dir / f"{stem}-{stamp}.md")


def plan_text():
    versions = [v for v, _ in VARIANTS] if args.compare else [args.prompt or "(configured default)"]
    n = len(data)
    print(f"Plan: {n} questions x versions {versions} x repeat {args.repeat}")
    if args.compare:
        print(f"  frozen evidence: {'reuse ' + str(ev_path) if ev_path.exists() else 'create ' + str(ev_path) + f' ({n} planner calls + {n} embedding calls)'}")
        total = n * len(versions) * args.repeat
    else:
        total = n * args.repeat
        print("  end-to-end: each answer also plans queries and retrieves")
    judge = 0 if args.no_judge else 1
    print(f"  answers: {total}; model calls about {total * (3 + judge)}+ (claims, verify, maybe repair, judge)")
    print(f"  rough tokens: {total * 12}k-{total * 20}k  (measured 11-14k per answer plus the judge; coverage on adds about 5k)")


if args.dry_run:
    plan_text()
    sys.exit(0)

plan_text()
results = []
try:
    if args.compare:
        if ev_path.exists():
            frozen = json.loads(ev_path.read_text(encoding="utf-8"))
        else:
            frozen = {}
        missing = [q for q in data if q["id"] not in frozen]
        for q in missing:
            try:
                frozen[q["id"]] = gather_evidence(q["question"], version="v1")
            except Exception as exc:
                if is_limit(exc):
                    raise StopRun(f"{type(exc).__name__}: {str(exc)[:200]}")
                raise
            print(f"{q['id']:>3} froze {len(frozen[q['id']]['chunks'])} passages")
            ev_path.parent.mkdir(parents=True, exist_ok=True)
            ev_path.write_text(json.dumps(frozen, indent=1, ensure_ascii=False), encoding="utf-8")
        for rep in range(args.repeat):
            for q in data:
                for v, cov in VARIANTS:
                    row = run_one(q, version=None if cov is not None else v, frozen=frozen[q["id"]], coverage=cov, label=v, recover=RECOVER.get(v))
                    row["repeat"] = rep + 1
                    results.append(row)
                    line(row, f"[{v} r{rep + 1}] ")
    else:
        for rep in range(args.repeat):
            for q in data:
                row = run_one(q, version=args.prompt)
                row["repeat"] = rep + 1
                results.append(row)
                line(row)
except StopRun as exc:
    print(f"\nSTOPPED EARLY - API limit reached ({exc}). Saving the {len(results)} rows completed so far.")

if not results:
    print("No results to save.")
    sys.exit(1)

md = ["# Researcher benchmark\n"]
if args.compare:
    versions = [v for v, _ in VARIANTS]
    md += ["Same frozen evidence for every version; values are means over repeats.\n",
           "| Q | " + " | ".join(f"{v} coverage | {v} claims kept/dropped | {v} cited-expected" for v in versions) + " |",
           "|---|" + "---|" * (3 * len(versions))]
    summary = {v: {"coverage": [], "kept": [], "drop": [], "cite": [], "sec": [], "tok": []} for v in versions}
    for q in data:
        cells = []
        for v in versions:
            rows = [r for r in results if r["id"] == q["id"] and r["prompt_version"] == v]
            if not rows:
                cells += ["-", "-", "-"]
                continue
            cov, kept, drop, cite = (mean([r.get(k) for r in rows]) for k in ("coverage", "claims_kept", "claims_dropped", "citation_recall"))
            cells += [str(cov), f"{kept}/{drop}", str(cite)]
            s = summary[v]
            s["coverage"].append(cov); s["kept"].append(kept); s["drop"].append(drop); s["cite"].append(cite)
            s["sec"] += [r["seconds"] for r in rows]
            s["tok"] += [r.get("tokens") for r in rows]
        md.append(f"| {q['id']} | " + " | ".join(cells) + " |")
    md += ["", "| Version | mean coverage | mean claims kept | mean claims dropped | mean citation recall | mean seconds | mean tokens |", "|---|---|---|---|---|---|---|"]
    for v in versions:
        s = summary[v]
        md.append(f"| {v} | {mean(s['coverage'])} | {mean(s['kept'])} | {mean(s['drop'])} | {mean(s['cite'])} | {mean(s['sec'])} | {mean(s['tok'])} |")
    print("\n" + "\n".join(md[-(len(versions) + 2):]))
    md += ["", "Keep the variant only if mean coverage rises without a higher dropped-claims share. Run-to-run noise is large: use --repeat 2 or more.\n"]
    for r in results:
        if r.get("uncovered_aspects"):
            md.append(f"- {r['id']} ({r['prompt_version']}): aspects with no supported claim: {'; '.join(r['uncovered_aspects'])}")
    save(results, "compare", md)
else:
    md += ["| Q | status | retrieval | citation | coverage | unsupported |", "|---|---|---|---|---|---|"]
    for r in results:
        md.append(f"| {r['id']} | {r['status']} | {r['retrieval_recall']} | {r['citation_recall']} | {r.get('coverage')} | {r['unsupported_rate']} |")
    for r in results:
        md.append(f"\n## {r['id']}: {r['question']}\n\n{r['answer']}\n")
    save(results, "run", md)
