import pytest
from fastapi import HTTPException

from app import agent, guard
from tests.helpers import future_day, slot
from tests.test_agent import RESPOND_ARGS, _call, _response, _script


def _free(conn, world):
    return agent.h.check_slots(conn, world.visitor, world.doc1, future_day(0))["free_slots"]


def test_asking_to_book_changes_nothing_until_confirmed(conn, world, monkeypatch):
    args = {"doctor_id": world.doc1, "slot_start": slot(future_day(0), 10).isoformat(), "for_whom": "me"}
    _script(monkeypatch, _response(_call("book_appointment", **args)),
            _response(_call("respond", **RESPOND_ARGS)))
    _, trace, _ = agent.run_agent("sys", "yes", world.patient1, conn=conn, confirm=True)
    pending = trace[0]["pending"]
    assert "10:00 AM" in pending["summary"] and "10:00" in _free(conn, world)
    # the confirmed action is what really books
    assert agent.dispatch(conn, world.patient1, pending["name"], pending["args"])["ok"]
    assert "10:00" not in _free(conn, world)


def test_a_ticket_works_only_for_its_owner_and_cannot_be_edited():
    token = guard.seal_action({"name": "book_appointment", "args": {}}, "patient1", "c1")
    assert guard.open_action(token, "patient1")["cid"] == "c1"
    for bad, user in [(token, "nurse1"), ("x" + token, "patient1"), ("junk", "patient1")]:
        with pytest.raises(HTTPException):
            guard.open_action(bad, user)
