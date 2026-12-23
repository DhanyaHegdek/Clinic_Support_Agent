import pytest
from fastapi import HTTPException

from app import guard


def test_a_conversation_only_opens_for_its_owner():
    token = guard.seal("abc", "patient1")
    assert guard.open_id(token, "patient1") == ("abc", True)
    for bad_token, user in [(token, "nurse1"), (token, ""), ("abc", "patient1")]:
        with pytest.raises(HTTPException):
            guard.open_id(bad_token, user)


def test_the_rate_limit_and_the_user_list(monkeypatch):
    monkeypatch.setattr(guard, "_hits", guard.deque())
    monkeypatch.setenv("RATE_PER_MINUTE", "2")
    guard.check_rate()
    guard.check_rate()
    with pytest.raises(HTTPException):
        guard.check_rate()
    assert guard.allowed_user("nurse1") and not guard.allowed_user("admin")
