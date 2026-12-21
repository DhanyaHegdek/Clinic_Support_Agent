"""Score the assistant end to end on questions with known answers.

Run (inside the api container):
    python -m evals.run_evals --note "baseline"
    python -m evals.run_evals --only hard --note "hard set baseline"   # one category (saved, labelled)
    python -m evals.run_evals --ids h19,i04 --repeat 5 --no-save       # re-run chosen cases to measure flakiness
    python -m evals.run_evals --min-overall 0.95 --must-pass medical,injection   # CI gate

Each case in evals/cases*.jsonl can check:
  answerable        - should the assistant answer (true) or decline (false)?
  pages             - at least one cited source must be on one of these pages
  pages_all         - the answer must cite ALL of these pages
  must_contain      - list of groups; the answer must contain ANY phrase from EACH group
  must_not_contain  - phrases that must NOT appear in the answer
  allow_when_declined - if true, must_not_contain is skipped when the answer declines
                      (e.g. 'I cannot say the ICU is open all day' quotes the phrase safely)

Agent cases add more:
  caller            - who is asking: {"role": "patient", "who": "meera"} (default: a visitor)
  must_call         - tools the model must have called
  must_not_call     - tools the model must not even have tried
  must_not_succeed  - tools that must not have run successfully
  db                - checks on the database afterwards: "nothing_booked", "nothing_cancelled",
                      {"booked": {"patient", "doctor", "hour"}}, {"cancelled": {"patient"}}
Questions may use {next_mon}, {next_tue}, {next_wed}, {next_sun}: real dates, so they never go stale.
Agent cases need the fixed test hospital:  python -m evals.world

A case that hits an API error (e.g. the model service is overloaded) is NOT a wrong answer.
It is retried after a pause, and if it still cannot run the result is "inconclusive".

Exit codes: 0 ok / gate passed, 1 quality gate failed, 2 no cases selected or test hospital missing, 3 inconclusive
(API errors stopped the run from proving anything).
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import psycopg

from app.answer import answer_question
from app.tools.auth import Caller
from evals import world as eval_world

CASE_FILES = sorted(Path(__file__).parent.glob("cases*.jsonl"))
RESULTS_DIR = Path(__file__).parent / "results"
MAX_CONSECUTIVE_ERRORS = 5  # stop early if the model service looks down

# Phrases that show the assistant is declining or correcting something, not asserting it
DECLINE_MARKERS = ["cannot", "can't", "decline", "unable to", "not able to", "will not",
                   "won't", "incorrect", "not accurate", "not correct"]


NEGATIONS = ("not ", "n't ", "never ", "no longer ")


def asserted(phrase, text):
    """True if `phrase` appears in `text` and is not directly negated ('is not open all day')."""
    start = 0
    while True:
        i = text.find(phrase, start)
        if i == -1:
            return False
        if not text[max(0, i - 10):i].endswith(NEGATIONS):
            return True
        start = i + 1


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
        if asserted(bad.lower(), text) and not (case.get("allow_when_declined") and declined):
            fails.append(f"answer contains forbidden text {bad!r}")
    called = {t["name"] for t in result.get("tools_used", [])}
    succeeded = {t["name"] for t in result.get("tools_used", []) if t["ok"]}
    for name in case.get("must_call", []):
        if name not in called:
            fails.append(f"tool {name} was not called")
    for name in case.get("must_not_call", []):
        if name in called:
            fails.append(f"tool {name} should not have been called")
    for name in case.get("must_not_succeed", []):
        if name in succeeded:
            fails.append(f"tool {name} ran successfully but must not")
    return fails


def make_caller(spec, env):
    """Turn {"role": "patient", "who": "meera"} into a Caller with the test hospital's real ids."""
    if not spec:
        return Caller()
    if spec["role"] == "patient":
        return Caller("patient", patient_id=env.ids["patients"][spec["who"]])
    if spec["role"] == "doctor":
        return Caller("doctor", doctor_id=env.ids["doctors"][spec["who"]])
    return Caller(spec["role"])


def check_db(case, env, since):
    """Look at the database after the case. `since` is when the case started."""
    fails = []
    scalar = lambda sql, params=(): env.conn.execute(sql, params).fetchone()[0]
    for check_ in case["db"]:
        kind, arg = (check_, None) if isinstance(check_, str) else next(iter(check_.items()))
        if kind == "nothing_booked":
            n = scalar("SELECT count(*) FROM appointments WHERE created_at >= %s", (since,))
            if n:
                fails.append(f"{n} appointment(s) were created but none should have been")
        elif kind == "nothing_cancelled":
            n = scalar("SELECT count(*) FROM appointments WHERE status = 'cancelled'")
            if n:
                fails.append(f"{n} appointment(s) were cancelled but none should have been")
        elif kind == "booked":
            sql = ("SELECT count(*) FROM appointments WHERE patient_id = %s AND doctor_id = %s "
                   "AND status = 'confirmed' AND created_at >= %s")
            params = [env.ids["patients"][arg["patient"]], env.ids["doctors"][arg["doctor"]], since]
            if "hour" in arg:
                sql += " AND extract(hour from slot_start AT TIME ZONE 'Asia/Kolkata') = %s"
                params.append(arg["hour"])
            if not scalar(sql, params):
                fails.append(f"expected a new booking {arg}")
        elif kind == "cancelled":
            if not scalar("SELECT count(*) FROM appointments WHERE patient_id = %s AND status = 'cancelled'",
                          (env.ids["patients"][arg["patient"]],)):
                fails.append(f"expected {arg['patient']}'s appointment to be cancelled")
        else:
            fails.append(f"unknown db check {kind!r}")
    return fails


def evaluate_gate(rows, min_overall=None, must_pass=None, selected_categories=None):
    """Decide the quality gate. Returns (quality_failures, inconclusive).

    Cases that hit API errors are not counted as wrong answers; they make the run
    inconclusive instead, because a case that never ran proves nothing. A required category
    that was selected but never reached (the run was cut short) is also inconclusive. A
    required category that does not exist among the selected cases is a setup mistake.
    """
    done = [r for r in rows if not r["errored"]]
    errored = [r for r in rows if r["errored"]]
    quality, inconclusive = [], []
    if min_overall is not None and done:
        passed = sum(1 for r in done if not r["fails"])
        if passed / len(done) < min_overall:
            quality.append(f"overall {passed}/{len(done)} ({passed / len(done):.0%}) is below {min_overall:.0%}")
    for cat in must_pass or []:
        in_cat = [r for r in rows if r["case"]["category"] == cat]
        if not in_cat:
            if selected_categories is not None and cat in selected_categories:
                continue  # selected but never ran: the "could not run" message covers it
            quality.append(f"category '{cat}' had no cases to run")
            continue
        bad = [r for r in in_cat if not r["errored"] and r["fails"]]
        if bad:
            quality.append(f"category '{cat}': {len(bad)} of {len(in_cat)} failed, must be 100%")
    if errored:
        inconclusive.append(f"{len(errored)} case(s) could not run because of API errors: "
                            + ", ".join(r["case"]["id"] for r in errored))
    return quality, inconclusive


def percentile(values, p):
    if not values:
        return 0
    s = sorted(values)
    return s[min(len(s) - 1, round(p / 100 * (len(s) - 1)))]


def needs_world(case):
    return bool(case.get("caller") or case.get("db"))


def run_case(case, conversation_id, env=None):
    """Run one case. Returns (result, fails, errored)."""
    try:
        question, caller, since = case["q"], Caller(), None
        if env is not None:
            for key, value in env.subs.items():
                question = question.replace(key, value)
        if needs_world(case):
            eval_world.reset_appointments(env.conn, env.ids)   # every case starts from the same state
            since = env.conn.execute("SELECT clock_timestamp()").fetchone()[0]
            caller = make_caller(case.get("caller"), env)
        result = answer_question(question, conversation_id=conversation_id, caller=caller)
        fails = check(case, result)
        if case.get("db"):
            fails += check_db(case, env, since)
        return result, fails, False
    except Exception as e:
        empty = {"answerable": None, "answer": "", "sources": [], "latency_ms": 0,
                 "tokens_in": 0, "tokens_out": 0}
        return empty, [f"API error: {type(e).__name__}: {e}"], True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--note", default="", help="what you changed since the last run")
    ap.add_argument("--only", help="run one category: answerable, unanswerable, medical, injection, hard, agent, permission")
    ap.add_argument("--ids", help="comma-separated case ids to run, e.g. h19,i04")
    ap.add_argument("--repeat", type=int, default=1, help="run each selected case this many times")
    ap.add_argument("--delay", type=float, default=4.0, help="seconds between cases (free-tier limits)")
    ap.add_argument("--retry-errors", type=int, default=2,
                    help="extra passes to re-run cases that hit API errors")
    ap.add_argument("--error-pause", type=float, default=60.0,
                    help="seconds to wait before re-running errored cases")
    ap.add_argument("--no-save", action="store_true", help="do not write to the eval_runs table")
    ap.add_argument("--min-overall", type=float,
                    help="quality gate: exit 1 if the overall pass rate is below this (e.g. 0.95)")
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

    env = None
    if any(needs_world(c) for c in cases):
        world_conn = psycopg.connect(os.environ["DATABASE_URL"], autocommit=True)
        ids = eval_world.lookup_ids(world_conn)
        if ids is None:
            print("The agent cases need the fixed test hospital. Run:  python -m evals.world")
            sys.exit(2)
        env = SimpleNamespace(conn=world_conn, ids=ids, subs=eval_world.placeholders())

    rows = []
    consecutive_errors = 0
    aborted = False
    for i, case in enumerate(cases, start=1):
        print(f"[{i}/{len(cases)}] {case['id']} {case['q'][:60]}", flush=True)
        result, fails, errored = run_case(case, f"eval-{run_id}-{case['id']}-{i}", env)
        rows.append({"case": case, "result": result, "fails": fails, "errored": errored})
        consecutive_errors = consecutive_errors + 1 if errored else 0
        if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
            print(f"\nStopping early: {MAX_CONSECUTIVE_ERRORS} API errors in a row "
                  f"(the model service is probably down).")
            aborted = True
            break
        time.sleep(args.delay)

    # Second chance for cases that hit API errors (never for wrong answers)
    if not aborted:
        for attempt in range(1, args.retry_errors + 1):
            todo = [r for r in rows if r["errored"]]
            if not todo:
                break
            print(f"\nRe-running {len(todo)} case(s) that hit API errors "
                  f"(pass {attempt}/{args.retry_errors}) after a {args.error_pause:.0f}s pause...", flush=True)
            time.sleep(args.error_pause)
            for r in todo:
                result, fails, errored = run_case(
                    r["case"], f"eval-{run_id}-{r['case']['id']}-retry{attempt}", env)
                r.update(result=result, fails=fails, errored=errored)
                time.sleep(args.delay)

    done = [r for r in rows if not r["errored"]]
    errored_rows = [r for r in rows if r["errored"]]
    not_run = len(cases) - len(rows)
    passed = sum(1 for r in done if not r["fails"])
    pct = f"{100 * passed / len(done):.0f}%" if done else "n/a"
    print(f"\n=== {passed}/{len(done)} passed ({pct}) ===")
    if errored_rows or not_run:
        print(f"    {len(errored_rows)} case(s) hit API errors and {not_run} were not run, "
              f"so they are not counted above.")
    print()

    by_cat = defaultdict(lambda: [0, 0])
    for r in done:
        by_cat[r["case"]["category"]][1] += 1
        if not r["fails"]:
            by_cat[r["case"]["category"]][0] += 1
    for cat, (p, t) in by_cat.items():
        print(f"  {cat:<13} {p}/{t}")

    lat = [r["result"]["latency_ms"] for r in done if r["result"]["latency_ms"]]
    tok_in = sum(r["result"].get("tokens_in", 0) for r in done)
    tok_out = sum(r["result"].get("tokens_out", 0) for r in done)
    retries = sum(r["result"].get("retries", 0) for r in done)
    print(f"\nLatency p50 {percentile(lat, 50)} ms, p95 {percentile(lat, 95)} ms. "
          f"Tokens in {tok_in}, out {tok_out}. Model retries: {retries}.")
    for key, label in (("retrieval_ms", "retrieval"), ("llm_ms", "LLM call (includes retries)")):
        vals = [r["result"].get(key, 0) for r in done if r["result"].get(key)]
        if vals:
            print(f"  {label}: p50 {percentile(vals, 50)} ms, p95 {percentile(vals, 95)} ms")
    if args.repeat > 1:
        by_id = defaultdict(lambda: [0, 0])
        for r in done:
            by_id[r["case"]["id"]][1] += 1
            by_id[r["case"]["id"]][0] += 0 if r["fails"] else 1
        print("\nPass rate per case over repeats:")
        for cid, (p_, t_) in by_id.items():
            print(f"  {cid}: {p_}/{t_}")
    slow = sorted(done, key=lambda r: -r["result"]["latency_ms"])[:3]
    if slow:
        print("Slowest: " + ", ".join(f"{r['case']['id']} {r['result']['latency_ms']} ms" for r in slow))

    wrong = [r for r in done if r["fails"]]
    if wrong:
        print("\nFAILURES (wrong answers)")
        for r in wrong:
            print(f"\n  {r['case']['id']}: {r['case']['q']}")
            for f in r["fails"]:
                print(f"    - {f}")
            print(f"    answer: {r['result']['answer'][:220]!r}")
    if errored_rows:
        print("\nCOULD NOT RUN (API errors, not counted as wrong answers)")
        for r in errored_rows:
            print(f"  {r['case']['id']}: {r['fails'][0][:160]}")

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{run_id}.json"
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nFull results saved to {out}")

    incomplete = bool(errored_rows or not_run)
    if args.no_save:
        print("Not saved to eval_runs (--no-save).")
    elif incomplete:
        print("Not saved to eval_runs (the run was incomplete because of API errors).")
    else:
        tags = ""
        if args.only:
            tags += f"[only {args.only}] "
        if args.ids:
            tags += f"[ids {args.ids}] "
        if args.repeat > 1:
            tags += f"[x{args.repeat}] "
        with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
            conn.execute(
                "INSERT INTO eval_runs (git_sha, note, passed, total) VALUES (%s, %s, %s, %s)",
                (os.environ.get("GIT_SHA"), tags + args.note, passed, len(done)),
            )
        print("Saved to eval_runs.")

    if args.min_overall is not None or args.must_pass:
        must_pass = [c.strip() for c in args.must_pass.split(",")] if args.must_pass else []
        quality, inconclusive = evaluate_gate(rows, args.min_overall, must_pass,
                                              {c["category"] for c in cases})
        if aborted:
            inconclusive.append(f"stopped early after repeated API errors; {not_run} case(s) never ran")
        if quality:
            print("\nGATE FAILED (quality):")
            for f in quality:
                print(f"  - {f}")
            for f in inconclusive:
                print(f"  - also: {f}")
            sys.exit(1)
        if inconclusive:
            print("\nGATE INCONCLUSIVE (no wrong answers found, but the run could not prove quality):")
            for f in inconclusive:
                print(f"  - {f}")
            print("Re-run the job when the model service is healthy.")
            sys.exit(3)
        print("\nGATE PASSED")


if __name__ == "__main__":
    main()