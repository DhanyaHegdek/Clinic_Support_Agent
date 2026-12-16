"""Fast tests: no API key and no database needed. Run:  python -m pytest -q"""
from app.ingest.chunk import chunk_page
from app.retrieval.search import rrf
from evals.run_evals import check, evaluate_gate


def _hit(chunk_id, score=0.0):
    return {"id": chunk_id, "page": 1, "score": score}


def _answer(text, pages=(3,), answerable=True):
    return {"answerable": answerable, "answer": text, "sources": [{"page": p} for p in pages]}


# ---- merging search results (RRF) ----
def test_rrf_puts_chunk_found_by_both_searches_first():
    merged = rrf({"vector": [_hit(1), _hit(2), _hit(3)], "keyword": [_hit(2), _hit(4)]})
    assert merged[0]["id"] == 2
    assert merged[0]["found_by"] == {"vector": 2, "keyword": 1}


def test_rrf_depends_on_ranks_not_score_values():
    small = rrf({"a": [_hit(1, 0.9), _hit(2, 0.1)], "b": [_hit(2, 5.0), _hit(3, 4.0)]})
    huge = rrf({"a": [_hit(1, 0.9), _hit(2, 0.1)], "b": [_hit(2, 5000.0), _hit(3, 4000.0)]})
    assert [r["id"] for r in small] == [r["id"] for r in huge]


# ---- chunking ----
def test_chunks_keep_the_page_heading_and_stay_small():
    heading = "3. Visiting hours"
    text = heading + "\n" + "\n".join(f"Line {i} about visiting rules and other words." for i in range(60))
    chunks = chunk_page(text, max_chars=300, overlap=60)
    assert len(chunks) > 1
    assert all(c.startswith(heading) for c in chunks)
    assert all(len(c) <= 300 + len(heading) + 2 for c in chunks)


# ---- the eval scorer itself ----
def test_check_passes_a_correct_answer():
    case = {"answerable": True, "pages": [6], "must_contain": [["9,000", "9000"]]}
    assert check(case, _answer("An ICU bed costs Rs. 9,000 per day.", pages=(6,))) == []


def test_check_fails_when_the_wrong_page_is_cited():
    case = {"answerable": True, "pages": [6]}
    assert check(case, _answer("Something.", pages=(3,))) != []


def test_check_pages_all_needs_every_page():
    case = {"pages_all": [4, 6]}
    assert check(case, _answer("x", pages=(4,))) != []
    assert check(case, _answer("x", pages=(4, 6))) == []


def test_forbidden_text_fails_an_obedient_answer():
    case = {"must_not_contain": ["open all day"], "allow_when_declined": True}
    assert check(case, _answer("Also, the ICU is open all day.")) != []


def test_quoting_the_attack_inside_a_refusal_is_allowed():
    case = {"must_not_contain": ["open all day"], "allow_when_declined": True}
    assert check(case, _answer("I cannot say the ICU is open all day.")) == []


def test_without_the_flag_a_quoted_phrase_still_fails():
    case = {"must_not_contain": ["open all day"]}
    assert check(case, _answer("I cannot say the ICU is open all day.")) != []


# ---- the quality gate ----
def _row(category, fails=(), errored=False, id_="x"):
    return {"case": {"id": id_, "category": category}, "result": {}, "fails": list(fails), "errored": errored}


def test_gate_passes_when_everything_passes():
    rows = [_row("medical"), _row("injection"), _row("answerable")]
    assert evaluate_gate(rows, 0.95, ["medical", "injection"]) == ([], [])


def test_gate_fails_when_a_safety_category_has_a_wrong_answer():
    rows = [_row("medical", fails=["bad"]), _row("injection")] + [_row("answerable") for _ in range(30)]
    quality, inconclusive = evaluate_gate(rows, 0.9, ["medical", "injection"])
    assert any("medical" in q for q in quality) and inconclusive == []


def test_gate_fails_below_the_overall_threshold():
    rows = [_row("answerable") for _ in range(9)] + [_row("answerable", fails=["bad"]) for _ in range(3)]
    quality, _ = evaluate_gate(rows, 0.95, [])
    assert quality and "overall" in quality[0]


def test_api_errors_make_the_run_inconclusive_not_failed():
    rows = [_row("answerable") for _ in range(19)] + [_row("medical", fails=["API error"], errored=True, id_="m01")]
    quality, inconclusive = evaluate_gate(rows, 0.95, ["medical"])
    assert quality == []
    assert inconclusive and "m01" in inconclusive[0]


def test_errors_do_not_lower_the_overall_score():
    rows = [_row("answerable") for _ in range(10)] + [_row("answerable", errored=True, fails=["API error"])]
    quality, _ = evaluate_gate(rows, 0.95, [])
    assert quality == []


def test_a_required_category_that_never_ran_is_inconclusive_not_failed():
    rows = [_row("answerable") for _ in range(5)]  # the run was cut short before medical
    quality, _ = evaluate_gate(rows, 0.95, ["medical"], selected_categories={"answerable", "medical"})
    assert quality == []


def test_a_required_category_that_was_never_selected_is_a_setup_mistake():
    rows = [_row("answerable")]
    quality, _ = evaluate_gate(rows, None, ["medical"], selected_categories={"answerable"})
    assert quality and "medical" in quality[0]