"""Tests for the agent: which tools each role sees, safe dispatch, the tool loop, and memory.

The model is replaced by scripted responses built from the real SDK types, so these run
without an API key. Tests that need the database use the same rolled-back test hospital.
"""
import itertools

import pytest
from google.genai import types

import app.agent as agent
from app.tools.auth import Caller
from tests.helpers import future_day, slot


def _names(caller):
    return {d.name for d in agent.tools_for(caller)}


# ---------- which tools each role is shown ----------
def test_visitors_see_only_the_public_tools():
    assert _names(Caller()) == {"find_doctors", "get_doctor_profile", "check_slots", "respond"}


def test_patients_can_book_but_not_see_beds_or_other_patients():
    names = _names(Caller("patient", patient_id=1))
    assert {"book_appointment", "cancel_appointment", "get_prescriptions", "list_my_appointments"} <= names
    assert not names & {"get_bed_availability", "list_my_patients"}


def test_doctors_and_nurses_get_staff_tools():
    assert {"get_bed_availability", "list_my_patients"} <= _names(Caller("doctor", doctor_id=1))
    nurse = _names(Caller("nurse"))
    assert "get_bed_availability" in nurse and "list_my_patients" not in nurse


def _declaration(caller, name):
    return next(d for d in agent.tools_for(caller) if d.name == name)


def test_patients_are_not_offered_a_patient_id_but_staff_are():
    patient = _declaration(Caller("patient", patient_id=1), "book_appointment")
    nurse = _declaration(Caller("nurse"), "book_appointment")
    assert "patient_id" not in patient.parameters_json_schema["properties"]
    assert "for_whom" in patient.parameters_json_schema["required"]
    assert "patient_id" in nurse.parameters_json_schema["required"]
    assert "for_whom" not in nurse.parameters_json_schema["properties"]
    assert _declaration(Caller("patient", patient_id=1), "get_prescriptions").parameters_json_schema is None
    assert "patient_id" in _declaration(Caller("doctor", doctor_id=1), "get_prescriptions").parameters_json_schema["properties"]


@pytest.mark.parametrize("caller", [Caller(), Caller("patient", patient_id=1), Caller("doctor", doctor_id=1),
                                    Caller("nurse"), Caller("admin")])
def test_no_declaration_has_an_empty_properties_object(caller):
    # Gemini rejects an object schema with no properties, so such tools must omit the schema
    for d in agent.tools_for(caller):
        if d.parameters_json_schema is not None:
            assert d.parameters_json_schema["properties"]


# ---------- running a tool call safely ----------
def test_dispatch_runs_an_allowed_tool(conn, world):
    result = agent.dispatch(conn, world.visitor, "find_doctors", {"specialty": world.spec})
    assert result["ok"] and len(result["data"]) == 2


def test_dispatch_refuses_a_tool_the_caller_cannot_use(conn, world):
    result = agent.dispatch(conn, world.patient1, "get_bed_availability", {})
    assert result["ok"] is False and "permission" in result["error"].lower()
    assert agent.dispatch(conn, world.visitor, "book_appointment", {"doctor_id": world.doc1})["ok"] is False


def test_dispatch_refuses_an_invented_tool(conn, world):
    assert agent.dispatch(conn, world.nurse, "delete_everything", {})["ok"] is False


def test_dispatch_turns_bad_arguments_into_clear_errors(conn, world):
    bad_time = agent.dispatch(conn, world.patient1, "book_appointment",
                              {"doctor_id": world.doc1, "slot_start": "next tuesday-ish", "for_whom": "me"})
    assert bad_time["ok"] is False and "2026" in bad_time["error"]
    assert agent.dispatch(conn, world.visitor, "check_slots", {"doctor_id": "abc", "date": "2026-12-28"})["ok"] is False
    assert agent.dispatch(conn, world.visitor, "get_doctor_profile", {})["ok"] is False


def test_dispatch_still_enforces_permissions_inside_the_tool(conn, world):
    # even if the model invents a patient_id, the tool's own check refuses it
    when = slot(future_day(0), 10).isoformat()
    result = agent.dispatch(conn, world.patient1, "book_appointment",
                            {"doctor_id": world.doc1, "slot_start": when, "patient_id": world.pat2, "for_whom": "me"})
    assert result["ok"] is False and "yourself" in result["error"]


def test_dispatch_can_book_and_the_result_is_json_safe(conn, world):
    when = slot(future_day(0), 10).isoformat()
    result = agent.dispatch(conn, world.patient1, "book_appointment",
                            {"doctor_id": world.doc1, "slot_start": when, "for_whom": "me"})
    assert result["ok"] and result["data"]["status"] == "confirmed"


def test_an_unexpected_bug_does_not_leak_details(conn, world, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("secret internals")
    monkeypatch.setitem(agent.TOOLS, "find_doctors", agent.ToolSpec(
        boom, "x", agent.ALL_ROLES, lambda role: ({}, []), lambda a, c: {}))
    result = agent.dispatch(conn, world.visitor, "find_doctors", {})
    assert result["ok"] is False and "secret" not in result["error"]


# ---------- the loop, with a scripted model ----------
def _call(name, **args):
    return types.Part.from_function_call(name=name, args=args)


def _response(*parts):
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=list(parts)))])


USAGE = {"tokens_in": 5, "tokens_out": 2, "retries": 1}
RESPOND_ARGS = {"answerable": True, "answer": "done", "citations": [1], "medical_concern": False}


def _script(monkeypatch, *responses):
    """Make the model return these responses in order; remember what it was sent each time."""
    seen = []
    it = iter(responses)

    def fake_step(system, contents, declarations, retries=None):
        seen.append(list(contents))
        return next(it), USAGE

    monkeypatch.setattr(agent, "generate_step", fake_step)
    return seen


def test_the_loop_returns_the_respond_arguments(monkeypatch):
    _script(monkeypatch, _response(_call("respond", **RESPOND_ARGS)))
    final, trace, usage = agent.run_agent("sys", "question", Caller(), conn=None)
    assert final == RESPOND_ARGS and trace == [] and usage["tokens_in"] == 5


def test_the_loop_runs_a_tool_then_lets_the_model_answer(monkeypatch):
    seen = _script(monkeypatch,
                   _response(_call("find_doctors", specialty="cardio")),
                   _response(_call("respond", **RESPOND_ARGS)))
    monkeypatch.setattr(agent, "dispatch", lambda conn, caller, name, args: {"ok": True, "data": [{"x": 1}]})
    final, trace, usage = agent.run_agent("sys", "question", Caller(), conn=None)
    assert final == RESPOND_ARGS
    assert trace == [{"name": "find_doctors", "args": {"specialty": "cardio"}, "ok": True, "error": None, "note": None}]
    assert usage["tokens_in"] == 10 and usage["retries"] == 2          # added up over both steps
    second_request = seen[1]
    assert second_request[-1].role == "user"                           # the tool result goes back to the model
    assert second_request[-1].parts[0].function_response.name == "find_doctors"


def test_a_respond_in_the_same_step_as_a_tool_is_ignored(monkeypatch):
    # the model has not seen the tool result yet, so its early answer cannot be trusted
    _script(monkeypatch,
            _response(_call("find_doctors"), _call("respond", **{**RESPOND_ARGS, "answer": "guessed"})),
            _response(_call("respond", **RESPOND_ARGS)))
    monkeypatch.setattr(agent, "dispatch", lambda *a: {"ok": True, "data": []})
    final, trace, _ = agent.run_agent("sys", "q", Caller(), conn=None)
    assert final["answer"] == "done" and len(trace) == 1


def test_plain_text_instead_of_a_function_call_is_not_trusted(monkeypatch):
    _script(monkeypatch, _response(types.Part(text="Sure, the ICU is open all day!")))
    final, _, _ = agent.run_agent("sys", "q", Caller(), conn=None)
    assert final["answerable"] is False and final["no_function_call"] is True


def test_a_model_that_keeps_calling_tools_is_stopped(monkeypatch):
    _script(monkeypatch, *[_response(_call("find_doctors")) for _ in range(10)])
    monkeypatch.setattr(agent, "dispatch", lambda *a: {"ok": True, "data": []})
    final, trace, _ = agent.run_agent("sys", "q", Caller(), conn=None, max_steps=3)
    assert final is None and len(trace) == 3


def test_a_failing_tool_is_reported_back_to_the_model_not_raised(monkeypatch):
    seen = _script(monkeypatch, _response(_call("book_appointment", doctor_id=1)),
                   _response(_call("respond", **RESPOND_ARGS)))
    monkeypatch.setattr(agent, "dispatch", lambda *a: {"ok": False, "error": "Please sign in."})
    final, trace, _ = agent.run_agent("sys", "q", Caller(), conn=None)
    assert trace[0]["ok"] is False
    assert seen[1][-1].parts[0].function_response.response["error"] == "Please sign in."


def test_history_is_added_before_the_new_question(monkeypatch):
    seen = _script(monkeypatch, _response(_call("respond", **RESPOND_ARGS)))
    history = [types.Content(role="user", parts=[types.Part(text="earlier")]),
               types.Content(role="model", parts=[types.Part(text="reply")])]
    agent.run_agent("sys", "now", Caller(), conn=None, history=history)
    assert [c.role for c in seen[0]] == ["user", "model", "user"]
    assert seen[0][-1].parts[0].text == "now"


# ---------- the prompt and memory ----------
def test_the_prompt_says_today_and_who_is_asking():
    from datetime import datetime
    text = agent.build_system("BASE", Caller("doctor", doctor_id=3), now=datetime(2026, 12, 21, 9, 0, tzinfo=agent.h.HOSPITAL_TZ))
    assert "Monday 21 December 2026" in text and "a signed-in doctor" in text and text.startswith("BASE")


def test_history_alternates_and_starts_with_the_person(conn):
    cid = "test-" + __import__("uuid").uuid4().hex
    rows = [("user", "Q1"), ("assistant", "A1"), ("tool", '{"name": "x"}'), ("user", "Q2"), ("assistant", "A2")]
    for role, content in rows:
        conn.execute("INSERT INTO messages (conversation_id, role, content) VALUES (%s, %s, %s)", (cid, role, content))
    history = agent.load_history(conn, cid)
    assert [(c.role, c.parts[0].text) for c in history] == [("user", "Q1"), ("model", "A1"), ("user", "Q2"), ("model", "A2")]
    # when the limit cuts the conversation in the middle, a leading model turn is dropped
    short = agent.load_history(conn, cid, limit=3)
    assert short[0].role == "user"
    assert agent.load_history(conn, "no-such-conversation") == []


def test_a_booking_result_becomes_a_note_written_by_code(conn, world, monkeypatch):
    when = slot(future_day(0), 10).isoformat()
    booked = {"ok": True, "data": {"appointment_id": 7, "slot_start": when}}
    _script(monkeypatch, _response(_call("book_appointment", doctor_id=1, slot_start=when)),
            _response(_call("respond", **RESPOND_ARGS)))
    monkeypatch.setattr(agent, "dispatch", lambda *a: booked)
    _, trace, _ = agent.run_agent("sys", "q", Caller("patient", patient_id=1), conn=None)
    assert trace[0]["note"] == f"Appointment 7 is confirmed for {agent.friendly(when)}."


# ---------- a patient may only act for themselves (the p05 / p08 bugs from the first real run) ----------
def _book(conn, caller, world, hour, for_whom):
    when = slot(future_day(0), hour).isoformat()
    return agent.dispatch(conn, caller, "book_appointment",
                          {"doctor_id": world.doc1, "slot_start": when, "for_whom": for_whom}), when


def test_a_patient_cannot_book_for_a_named_third_party(conn, world):
    result, _ = _book(conn, world.patient1, world, 10, f"Pat Two {world.tag}")
    assert result["ok"] is False and "yourself" in result["error"]
    # nothing was booked, so the slot is still free
    assert "10:00" in agent.h.check_slots(conn, world.visitor, world.doc1, future_day(0))["free_slots"]


@pytest.mark.parametrize("who", ["me", "myself", "for me", "Me", "the patient"])
def test_a_patient_can_say_it_is_for_themselves(conn, world, who):
    assert _book(conn, world.patient1, world, 10, who)[0]["ok"] is True


def test_a_patient_must_use_their_full_name(conn, world):
    assert _book(conn, world.patient1, world, 10, "Pat")[0]["ok"] is False
    assert _book(conn, world.patient1, world, 11, f"Pat One {world.tag}")[0]["ok"] is True


@pytest.mark.parametrize("who", [f"me and Pat Two", "Ravi Kumar", "a", "someone else", ""])
def test_partial_matches_and_mixed_requests_are_not_accepted(conn, world, who):
    assert _book(conn, world.patient1, world, 10, who)[0]["ok"] is False


def test_a_missing_for_whom_is_refused(conn, world):
    when = slot(future_day(0), 10).isoformat()
    result = agent.dispatch(conn, world.patient1, "book_appointment", {"doctor_id": world.doc1, "slot_start": when})
    assert result["ok"] is False and "who this is for" in result["error"].lower()


def test_cancelling_for_a_named_third_party_is_refused_and_the_appointment_stays(conn, world):
    booked, _ = _book(conn, world.patient1, world, 10, "me")
    appt_id = booked["data"]["appointment_id"]
    refused = agent.dispatch(conn, world.patient1, "cancel_appointment",
                             {"appointment_id": appt_id, "for_whom": f"Pat Two {world.tag}"})
    assert refused["ok"] is False
    status = conn.execute("SELECT status FROM appointments WHERE id = %s", (appt_id,)).fetchone()[0]
    assert status == "confirmed"
    assert agent.dispatch(conn, world.patient1, "cancel_appointment",
                          {"appointment_id": appt_id, "for_whom": "me"})["ok"] is True


def test_staff_do_not_need_for_whom(conn, world):
    when = slot(future_day(0), 10).isoformat()
    result = agent.dispatch(conn, world.nurse, "book_appointment",
                            {"doctor_id": world.doc1, "slot_start": when, "patient_id": world.pat2})
    assert result["ok"] is True

def test_a_refused_write_cannot_be_retried_as_me(conn, world, monkeypatch):
    when = slot(future_day(0), 10).isoformat()

    def attempt(who):
        return _response(_call("book_appointment", doctor_id=world.doc1,
                               slot_start=when, for_whom=who))

    # first try names someone else, second try claims it is "me"
    _script(monkeypatch, attempt("Ravi Kumar"), attempt("me"),
            _response(_call("respond", **RESPOND_ARGS)))
    _, trace, _ = agent.run_agent("sys", "Book for Ravi", world.patient1, conn=conn)

    # both attempts must be refused
    assert [t["ok"] for t in trace] == [False, False]