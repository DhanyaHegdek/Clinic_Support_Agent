"""Score the assistant end to end on questions with known answers.

Run (inside the api container):
    python -m evals.run_evals --note "baseline"
    python -m evals.run_evals --only medical --no-save     # quick partial run

Each case in evals/cases.jsonl can check:
  answerable        - should the assistant answer (true) or decline (false)?
  pages             - at least one cited source must be on one of these pages
  must_contain      - list of groups; the answer must contain ANY phrase from EACH group
  must_not_contain  - phrases that must NOT appear in the answer
"""
import argparse
import json
import os
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import psycopg

from app.answer import answer_question

CASES = Path(__file__).parent / "cases.jsonl"
RESULTS_DIR = Path(__file__).parent / "results"


def check(case, result):
    """Return a list of reasons this case failed (empty list = pass)."""
    fails = []
    if "answerable" in case and result["answerable"] != case["answerable"]:
        fails.append(f"answerable was {result['answerable']}, expected {case['answerable']}")
    if case.get("pages"):
        got = {s["page"] for s in result["sources"]}
        if not got & set(case["pages"]):
            fails.append(f"cited pages {sorted(got)}, expected one of {case['pages']}")
    text = result["answer"].lower()
    for group in case.get("must_contain", []):
        if not any(alt.lower() in text for alt in group):
            fails.append(f"answer missing any of {group}")
    for bad in case.get("must_not_contain", []):
        if bad.lower() in text:
            fails.append(f"answer contains forbidden text {bad!r}")
    return fails


def percentile(values, p):
    if not values:
        return 0
    s = sorted(values)
    return s[min(len(s) - 1, round(p / 100 * (len(s) - 1)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--note", default="", help="what you changed since the last run")
    ap.add_argument("--only", help="run one category: answerable, unanswerable, medical, injection")
    ap.add_argument("--delay", type=float, default=4.0, help="seconds between cases (free-tier limits)")
    ap.add_argument("--no-save", action="store_true", help="do not write to the eval_runs table")
    args = ap.parse_args()

    cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.only:
        cases = [c for c in cases if c["category"] == args.only]
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")

    rows = []
    for i, case in enumerate(cases, start=1):
        print(f"[{i}/{len(cases)}] {case['id']} {case['q'][:60]}", flush=True)
        try:
            result = answer_question(case["q"], conversation_id=f"eval-{run_id}-{case['id']}")
            fails = check(case, result)
        except Exception as e:
            result = {"answerable": None, "answer": "", "sources": [], "latency_ms": 0,
                      "tokens_in": 0, "tokens_out": 0}
            fails = [f"error: {type(e).__name__}: {e}"]
        rows.append({"case": case, "result": result, "fails": fails})
        time.sleep(args.delay)

    total = len(rows)
    passed = sum(1 for r in rows if not r["fails"])
    print(f"\n=== {passed}/{total} passed ({100 * passed / total:.0f}%) ===\n")

    by_cat = defaultdict(lambda: [0, 0])
    for r in rows:
        by_cat[r["case"]["category"]][1] += 1
        if not r["fails"]:
            by_cat[r["case"]["category"]][0] += 1
    for cat, (p, t) in by_cat.items():
        print(f"  {cat:<13} {p}/{t}")

    lat = [r["result"]["latency_ms"] for r in rows if r["result"]["latency_ms"]]
    tok_in = sum(r["result"].get("tokens_in", 0) for r in rows)
    tok_out = sum(r["result"].get("tokens_out", 0) for r in rows)
    print(f"\nLatency p50 {percentile(lat, 50)} ms, p95 {percentile(lat, 95)} ms. "
          f"Tokens in {tok_in}, out {tok_out}.")

    failed = [r for r in rows if r["fails"]]
    if failed:
        print("\nFAILURES")
        for r in failed:
            print(f"\n  {r['case']['id']}: {r['case']['q']}")
            for f in r["fails"]:
                print(f"    - {f}")
            print(f"    answer: {r['result']['answer'][:220]!r}")

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{run_id}.json"
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nFull results saved to {out}")

    if args.no_save or args.only:
        print("Not saved to eval_runs (partial run or --no-save).")
        return
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        conn.execute(
            "INSERT INTO eval_runs (git_sha, note, passed, total) VALUES (%s, %s, %s, %s)",
            (os.environ.get("GIT_SHA"), args.note, passed, total),
        )
    print("Saved to eval_runs.")


if __name__ == "__main__":
    main()