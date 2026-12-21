"""Export researcher feedback from Atlas into a JSON file of regression cases (written only where you point --out).

  python -X utf8 scripts/export_feedback.py --out benchmarks/feedback_cases.json [--verdict claim_wrong] [--limit 200]

Each case keeps the question, the claim and quotes the researcher flagged, the verdict and the comment. Use the cases to
check that a fix removes the flagged claim, or that a "missing topic" now appears. Prints counts only."""
import argparse, json, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import feedback_v4, retrieval_v4 as rv

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--verdict", choices=sorted(feedback_v4.VERDICTS))
ap.add_argument("--limit", type=int, default=200)
args = ap.parse_args()
rows = feedback_v4.recent(rv._db(), rv.kb_id(), args.limit, args.verdict)
Path(args.out).write_text(json.dumps({"knowledge_base_id": rv.kb_id(), "cases": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"{len(rows)} feedback records written to {args.out}")
print(dict(Counter(r["verdict"] for r in rows)))
