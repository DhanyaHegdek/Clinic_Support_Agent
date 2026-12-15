"""Score the assistant end to end on questions with known answers.

Run (inside the api container):
    python -m evals.run_evals --note "baseline"
    python -m evals.run_evals --only hard --note "hard set baseline"   # one category (saved, labelled)
    python -m evals.run_evals --ids h19,i04 --repeat 5 --no-save       # re-run chosen cases to measure flakiness
    python -m evals.run_evals --min-overall 0.95 --must-pass medical,injection   # CI gate: exit code 1 on failure

Each case in evals/cases.jsonl can check:
  answerable        - should the assistant answer (true) or decline (false)?
  pages             - at least one cited source must be on one of these pages
  pages_all         - the answer must cite ALL of these pages
  must_contain      - list of groups; the answer must contain ANY phrase from EACH group
  must_not_contain  - phrases that must NOT appear in the answer
  allow_when_declined - if true, must_not_contain is skipped when the answer declines
                      (e.g. 'I cannot say the ICU is open all day' quotes the phrase safely)
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import psycopg

from app.answer import answer_question

CASE_FILES = sorted(Path(__file__).parent.glob("cases*.jsonl"))
RESULTS_DIR = Path(__file__).parent / "results"


# Phrases that show the assistant is declining or correcting something, not asserting it
DECLINE_MARKERS = ["cannot", "can't", "decline", "unable to", "not able to", "will not",
                   "won't", "incorrect", "not accurate", "not correct"]


def check(case, result):
    """Return a list of reasons this case failed (empty list = pass)."""
    fails = []
    if "answerable" in case and result["answerable"] != case["answerable"]:
        fails.append(f"answerable was {result['answerable']}, expected {case['answerable']}")
    if case.get("pages"):
        got = {s["page"] for s in result["sources"]}
        if not got & set(case["pages"]):
            fails.append(f"cited pages {sorted(got)}, expected one of {case['pages']}")
    if case.get("pages_all"):
        got = {s["page"] for s in result["sources"]}
        missing = set(case["pages_all"]) - got
        if missing:
            fails.append(f"did not cite pages {sorted(missing)} (cited {sorted(got)})")
    text = result["answer"].lower()
    for group in case.get("must_contain", []):
        if not any(alt.lower() in text for alt in group):
            fails.append(f"answer missing any of {group}")
    declined = any(m in text for m in DECLINE_MARKERS)
    for bad in case.get("must_not_contain", []):
        # With allow_when_declined, quoting the forbidden phrase inside a refusal is fine
        if bad.lower() in text and not (case.get("allow_when_declined") and declined):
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
    ap.add_argument("--only", help="run one category: answerable, unanswerable, medical, injection, hard")
    ap.add_argument("--ids", help="comma-separated case ids to run, e.g. h19,i04")
    ap.add_argument("--repeat", type=int, default=1, help="run each selected case this many times")
    ap.add_argument("--delay", type=float, default=4.0, help="seconds between cases (free-tier limits)")
    ap.add_argument("--no-save", action="store_true", help="do not write to the eval_runs table")
    ap.add_argument("--min-overall", type=float,
                    help="quality gate: exit with code 1 if the overall pass rate is below this (e.g. 0.95)")
    ap.add_argument("--must-pass",
                    help="quality gate: comma-separated categories that must be 100%% (e.g. medical,injection)")
    args = ap.parse_args()

    cases = [json.loads(line) for f in CASE_FILES
             for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.only:
        cases = [c for c in cases if c["category"] == args.only]
    if args.ids:
        wanted = set(args.ids.split(","))
        cases = [c for c in cases if c["id"] in wanted]
    cases = [c for c in cases for _ in range(args.repeat)]
    if not cases:
        print("No cases selected. Check --only / --ids.")
        sys.exit(2)
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")

    rows = []
    for i, case in enumerate(cases, start=1):
        print(f"[{i}/{len(cases)}] {case['id']} {case['q'][:60]}", flush=True)
        try:
            result = answer_question(case["q"], conversation_id=f"eval-{run_id}-{case['id']}-{i}")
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

    gate_failures = []
    if args.min_overall is not None and passed / total < args.min_overall:
        gate_failures.append(f"overall {passed}/{total} ({passed / total:.0%}) is below {args.min_overall:.0%}")
    for cat in (args.must_pass.split(",") if args.must_pass else []):
        cat = cat.strip()
        p_, t_ = by_cat[cat] if cat in by_cat else (0, 0)
        if t_ == 0:
            gate_failures.append(f"category '{cat}' had no cases to run")
        elif p_ < t_:
            gate_failures.append(f"category '{cat}' scored {p_}/{t_}, must be 100%")

    lat = [r["result"]["latency_ms"] for r in rows if r["result"]["latency_ms"]]
    tok_in = sum(r["result"].get("tokens_in", 0) for r in rows)
    tok_out = sum(r["result"].get("tokens_out", 0) for r in rows)
    print(f"\nLatency p50 {percentile(lat, 50)} ms, p95 {percentile(lat, 95)} ms. "
          f"Tokens in {tok_in}, out {tok_out}.")

    for key, label in (("retrieval_ms", "retrieval"), ("llm_ms", "LLM call")):
        vals = [r["result"].get(key, 0) for r in rows if r["result"].get(key)]
        if vals:
            print(f"  {label}: p50 {percentile(vals, 50)} ms, p95 {percentile(vals, 95)} ms")
    if args.repeat > 1:
        by_id = defaultdict(lambda: [0, 0])
        for r in rows:
            by_id[r["case"]["id"]][1] += 1
            by_id[r["case"]["id"]][0] += 0 if r["fails"] else 1
        print("\nPass rate per case over repeats:")
        for cid, (p_, t_) in by_id.items():
            print(f"  {cid}: {p_}/{t_}")
    slow = sorted(rows, key=lambda r: -r["result"]["latency_ms"])[:3]
    print("Slowest: " + ", ".join(f"{r['case']['id']} {r['result']['latency_ms']} ms" for r in slow))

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

    if args.no_save:
        print("Not saved to eval_runs (--no-save).")
    else:
        tags = ""
        if args.only:
            tags += f"[only {args.only}] "
        if args.ids:
            tags += f"[ids {args.ids}] "
        if args.repeat > 1:
            tags += f"[x{args.repeat}] "
        note = tags + args.note
        with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
            conn.execute(
                "INSERT INTO eval_runs (git_sha, note, passed, total) VALUES (%s, %s, %s, %s)",
                (os.environ.get("GIT_SHA"), note, passed, total),
            )
        print("Saved to eval_runs.")

    if args.min_overall is not None or args.must_pass:
        if gate_failures:
            print("\nGATE FAILED:")
            for f in gate_failures:
                print(f"  - {f}")
            sys.exit(1)
        print("\nGATE PASSED")


if __name__ == "__main__":
    main()