"""Small helpers shared by the database-backed tests."""
from datetime import datetime, timedelta

from app.tools import hospital as h


def insert(conn, sql, params):
    """Run an INSERT and return the new row's id."""
    return conn.execute(sql + " RETURNING id", params).fetchone()[0]


def future_day(weekday=0, min_days=7):
    """The first date at least `min_days` ahead that falls on `weekday` (0 = Monday)."""
    d = h._now().date() + timedelta(days=min_days)
    while d.weekday() != weekday:
        d += timedelta(days=1)
    return d


def slot(day, hour, minute=0):
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=h.HOSPITAL_TZ)