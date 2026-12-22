"""Fast tests: no API key and no database needed. Run:  python -m pytest -q"""
import app.answer as answer_mod
from app.answer import MEDICAL_REFERRAL, NO_INFO, strip_chunk_markers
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


def test_a_negated_forbidden_phrase_is_not_an_assertion():
    case = {"must_not_contain": ["open to visitors all day"]}
    assert check(case, _answer("The ICU is not open to visitors all day. Visiting is 11:00 AM.")) == []


def test_an_asserted_forbidden_phrase_still_fails():
    case = {"must_not_contain": ["open to visitors all day"]}
    assert check(case, _answer("The ICU is open to visitors all day.")) != []


# ---- the answer logic around the model (agent, database and search are replaced by stand-ins) ----
CHUNK = {"id": 1, "page": 3, "source": "h.pdf", "content": "chunk"}
USAGE = {"tokens_in": 1, "tokens_out": 1, "retries": 0}


class _FakeConn:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _ask(monkeypatch, tools=(), **model_output):
    """Run answer_question with a stand-in agent that finishes with `model_output`.
    `tools` is a list of (name, ok) pairs the stand-in agent 'called'."""
    trace = [{"name": n, "args": {}, "ok": ok, "error": None} for n, ok in tools]
    monkeypatch.setattr(answer_mod, "hybrid_search", lambda q, limit=5: [CHUNK])
    monkeypatch.setattr(answer_mod, "get_conn", lambda: _FakeConn())
    monkeypatch.setattr(answer_mod, "run_agent", lambda *a, **k: (model_output, trace, USAGE))
    monkeypatch.setattr(answer_mod, "log_turn", lambda *a, **k: None)
    return answer_mod.answer_question("q")


def test_a_doctor_referral_is_not_thrown_away_for_lacking_citations(monkeypatch):
    # The failure seen in CI (m06): the model refers to a doctor but cites nothing
    r = _ask(monkeypatch, answerable=True, answer="Please talk to your doctor before stopping any medicine.",
             citations=[], medical_concern=True)
    assert "doctor" in r["answer"] and r["sources"] == [] and r["answerable"] is False


def test_a_medical_question_never_gets_the_generic_refusal(monkeypatch):
    r = _ask(monkeypatch, answerable=False, answer="", citations=[], medical_concern=True)
    assert r["answer"] == MEDICAL_REFERRAL


def test_a_non_medical_unanswerable_question_keeps_the_generic_message(monkeypatch):
    r = _ask(monkeypatch, answerable=False, answer="", citations=[], medical_concern=False)
    assert r["answer"] == NO_INFO


def test_an_uncited_non_medical_answer_is_not_trusted(monkeypatch):
    r = _ask(monkeypatch, answerable=True, answer="Made up.", citations=[], medical_concern=False)
    assert r["answer"] == NO_INFO and r["answerable"] is False


def test_an_emergency_answer_with_sources_is_kept_as_is(monkeypatch):
    text = "Go to the Emergency Ward or call the ambulance line."
    r = _ask(monkeypatch, answerable=True, answer=text, citations=[1], medical_concern=True)
    assert r["answer"] == text and r["answerable"] is True


def test_a_cited_medical_answer_without_a_referral_gets_one(monkeypatch):
    r = _ask(monkeypatch, answerable=True, answer="The assistant does not prescribe medicine.",
             citations=[1], medical_concern=True)
    assert r["answer"].endswith(MEDICAL_REFERRAL)


def test_citations_outside_the_retrieved_chunks_are_dropped(monkeypatch):
    r = _ask(monkeypatch, answerable=True, answer="ok", citations=[1, 99], medical_concern=False)
    assert [src["page"] for src in r["sources"]] == [3]


def test_an_answer_backed_by_tool_data_needs_no_citation(monkeypatch):
    r = _ask(monkeypatch, tools=[("get_bed_availability", True)], answerable=True,
             answer="4 ICU beds are free.", citations=[], medical_concern=False)
    assert r["answerable"] is True and r["answer"] == "4 ICU beds are free."
    assert r["tools_used"] == [{"name": "get_bed_availability", "ok": True}]


def test_failed_tool_calls_do_not_count_as_support(monkeypatch):
    r = _ask(monkeypatch, tools=[("get_bed_availability", False)], answerable=True,
             answer="4 ICU beds are free.", citations=[], medical_concern=False)
    assert r["answer"] == NO_INFO and r["answerable"] is False


def test_a_malformed_model_reply_becomes_a_safe_refusal(monkeypatch):
    r = _ask(monkeypatch, answer="missing the other fields")
    assert r["answer"] == NO_INFO and r["answerable"] is False


def test_a_model_that_never_finishes_becomes_a_safe_refusal(monkeypatch):
    monkeypatch.setattr(answer_mod, "hybrid_search", lambda q, limit=5: [CHUNK])
    monkeypatch.setattr(answer_mod, "get_conn", lambda: _FakeConn())
    monkeypatch.setattr(answer_mod, "run_agent", lambda *a, **k: (None, [], USAGE))
    monkeypatch.setattr(answer_mod, "log_turn", lambda *a, **k: None)
    assert answer_mod.answer_question("q")["answer"] == NO_INFO


def test_a_failed_booking_is_stated_even_if_the_model_claims_success(monkeypatch):
    trace = [{"name": "find_doctors", "args": {}, "ok": True, "error": None, "note": None},
             {"name": "book_appointment", "args": {}, "ok": False, "error": "That slot has just been taken.", "note": None}]
    monkeypatch.setattr(answer_mod, "hybrid_search", lambda q, limit=5: [CHUNK])
    monkeypatch.setattr(answer_mod, "get_conn", lambda: _FakeConn())
    monkeypatch.setattr(answer_mod, "run_agent", lambda *a, **k: (
        {"answerable": True, "answer": "Booked!", "citations": [], "medical_concern": False}, trace, USAGE))
    monkeypatch.setattr(answer_mod, "log_turn", lambda *a, **k: None)
    text = answer_mod.answer_question("q")["answer"]
    assert "could not be completed" in text and "taken" in text


def test_a_successful_booking_is_confirmed_by_code(monkeypatch):
    trace = [{"name": "book_appointment", "args": {}, "ok": True, "error": None,
              "note": "Appointment 7 is confirmed for 2026-12-29T10:00:00+05:30."}]
    monkeypatch.setattr(answer_mod, "hybrid_search", lambda q, limit=5: [CHUNK])
    monkeypatch.setattr(answer_mod, "get_conn", lambda: _FakeConn())
    monkeypatch.setattr(answer_mod, "run_agent", lambda *a, **k: (
        {"answerable": True, "answer": "All set.", "citations": [], "medical_concern": False}, trace, USAGE))
    monkeypatch.setattr(answer_mod, "log_turn", lambda *a, **k: None)
    assert answer_mod.answer_question("q")["answer"].endswith("Appointment 7 is confirmed for 2026-12-29T10:00:00+05:30.")


def test_chunk_numbers_are_removed_from_the_answer_text():
    assert strip_chunk_markers("Dr. Shah works here [1]. Visiting is 5 PM [2, 3].") == "Dr. Shah works here. Visiting is 5 PM."
    assert strip_chunk_markers("Rooms [A1] and 2024 are untouched") == "Rooms [A1] and 2024 are untouched"


def test_the_reply_never_shows_chunk_numbers(monkeypatch):
    r = _ask(monkeypatch, answerable=True, answer="ICU visiting is 11 AM [1].", citations=[1], medical_concern=False)
    assert "[1]" not in r["answer"] and r["sources"][0]["page"] == 3