"""Protection for a public demo: request limits, allowed demo users, private conversations."""
import base64, hashlib, hmac, json, os, secrets, time, uuid
from collections import deque

from fastapi import HTTPException

SECRET = (os.environ.get("APP_SECRET") or secrets.token_hex(32)).encode()
_hits = deque()  # times of recent questions (one server, so memory is enough)


def check_rate():
    """One shared limit for everyone, to protect the Gemini quota."""
    now = time.time()
    while _hits and now - _hits[0] > 86400:
        _hits.popleft()
    last_minute = sum(now - t < 60 for t in _hits)
    if (last_minute >= int(os.environ.get("RATE_PER_MINUTE", "5"))
            or len(_hits) >= int(os.environ.get("RATE_PER_DAY", "100"))):
        raise HTTPException(429, "The demo is busy. Please try again later.")
    _hits.append(now)


def allowed_user(name):
    return name in os.environ.get("DEMO_USERS", "patient1,doctor1,nurse1").split(",")


def _sign(cid, user):
    return hmac.new(SECRET, f"{cid}|{user}".encode(), hashlib.sha256).hexdigest()[:32]


def seal(cid, user):
    return f"{cid}.{_sign(cid, user)}"


def seal_action(action, user, cid):
    """A signed, 10-minute ticket for one booking or cancellation."""
    body = json.dumps({**action, "cid": cid, "until": time.time() + 600}).encode()
    return f"{base64.urlsafe_b64encode(body).decode()}.{_sign(body.decode(), user)}"


def open_action(token, user):
    try:
        encoded, sig = token.split(".")
        body = base64.urlsafe_b64decode(encoded).decode()
        if hmac.compare_digest(sig.encode(), _sign(body, user).encode()):
            action = json.loads(body)
            if action["until"] > time.time():
                return action
    except ValueError:
        pass
    raise HTTPException(403, "That request has expired. Please ask again.")


def open_id(token, user):
    """The conversation id, only if this token was issued to this user."""
    if not token:
        return str(uuid.uuid4()), False
    cid, _, sig = token.partition(".")
    if not hmac.compare_digest(sig.encode(), _sign(cid, user).encode()):
        raise HTTPException(403, "That conversation is not available. Start a new chat.")
    return cid, True
