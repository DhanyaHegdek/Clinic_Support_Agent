"""Tests for the hospital tools.

They run against the real schema inside a transaction that is rolled back, so they never
leave data behind. They are skipped when no database is reachable.
"""
from datetime import timedelta

import pytest

from app.tools import hospital as h
from app.tools.auth import Caller, InvalidRequest, NotFound, PermissionDenied, SlotTaken
from tests.helpers import future_day as _future_day, insert as _insert, slot as _slot


# ---------- the caller ----------
def test_caller_validation():
    with pytest.raises(ValueError):
        Caller("wizard")
    with pytest.raises(ValueError):
        Caller("patient")
    with pytest.raises(ValueError):
        Caller("doctor")


# ---------- reading ----------
def test_staff_see_bed_counts(conn, world):
    rows = h.get_bed_availability(conn, world.nurse, world.dept_name)
    assert len(rows) == 1
    assert (rows[0]["total_beds"], rows[0]["occupied"], rows[0]["available"]) == (3, 1, 2)


@pytest.mark.parametrize("who", ["visitor", "patient1"])
def test_patients_and_visitors_cannot_see_bed_counts(conn, world, who):
    with pytest.raises(PermissionDenied):
        h.get_bed_availability(conn, getattr(world, who))


def test_anyone_can_find_doctors_and_wildcards_are_escaped(conn, world):
    found = h.find_doctors(conn, world.visitor, world.spec)
    assert {d["doctor_id"] for d in found} == {world.doc1, world.doc2}
    assert h.find_doctors(conn, world.visitor, "%") == []  # '%' is searched literally, not as a wildcard


def test_doctors_can_be_found_by_name(conn, world):
    found = h.find_doctors(conn, world.visitor, name="Dr. One " + world.tag)
    assert [d["doctor_id"] for d in found] == [world.doc1]
    both = h.find_doctors(conn, world.visitor, specialty=world.spec, name="Two")
    assert [d["doctor_id"] for d in both] == [world.doc2]
    assert h.find_doctors(conn, world.visitor, name="No Such Doctor " + world.tag) == []


def test_doctor_profile_hides_the_email(conn, world):
    profile = h.get_doctor_profile(conn, world.visitor, world.doc1)
    assert profile["full_name"].startswith("Dr. One") and "email" not in profile
    with pytest.raises(NotFound):
        h.get_doctor_profile(conn, world.visitor, -1)


# ---------- slots ----------
def test_a_weekday_has_16_slots(conn, world):
    result = h.check_slots(conn, world.visitor, world.doc1, _future_day(0))
    assert len(result["free_slots"]) == 16
    assert result["free_slots"][0] == "09:00" and result["free_slots"][-1] == "16:30"


def test_sundays_are_closed_and_the_past_is_refused(conn, world):
    assert h.check_slots(conn, world.visitor, world.doc1, _future_day(6))["free_slots"] == []
    with pytest.raises(InvalidRequest):
        h.check_slots(conn, world.visitor, world.doc1, h._now().date() - timedelta(days=1))


# ---------- booking ----------
def test_booking_takes_the_slot_off_the_list(conn, world):
    day = _future_day(0)
    booked = h.book_appointment(conn, world.patient1, world.doc1, _slot(day, 10))
    assert booked["status"] == "confirmed" and booked["patient_id"] == world.pat1
    assert "10:00" not in h.check_slots(conn, world.visitor, world.doc1, day)["free_slots"]


def test_double_booking_is_refused_and_the_connection_survives(conn, world):
    day = _future_day(0)
    h.book_appointment(conn, world.patient1, world.doc1, _slot(day, 10))
    with pytest.raises(SlotTaken):
        h.book_appointment(conn, world.patient2, world.doc1, _slot(day, 10))
    # the failed insert must not have broken the transaction
    assert "10:00" not in h.check_slots(conn, world.visitor, world.doc1, day)["free_slots"]
    # a different doctor at the same time is fine
    assert h.book_appointment(conn, world.patient2, world.doc2, _slot(day, 10))["status"] == "confirmed"


def test_a_patient_cannot_book_for_someone_else(conn, world):
    with pytest.raises(PermissionDenied):
        h.book_appointment(conn, world.patient1, world.doc1, _slot(_future_day(0), 10), patient_id=world.pat2)


def test_visitors_cannot_book(conn, world):
    with pytest.raises(PermissionDenied):
        h.book_appointment(conn, world.visitor, world.doc1, _slot(_future_day(0), 10))


def test_staff_must_name_the_patient(conn, world):
    slot = _slot(_future_day(0), 11)
    with pytest.raises(InvalidRequest):
        h.book_appointment(conn, world.nurse, world.doc1, slot)
    assert h.book_appointment(conn, world.nurse, world.doc1, slot, patient_id=world.pat2)["patient_id"] == world.pat2


@pytest.mark.parametrize("bad", [
    lambda: _slot(_future_day(0), 9, 15),                      # not on the 30-minute grid
    lambda: _slot(_future_day(0), 17, 0),                      # after the last slot
    lambda: _slot(_future_day(0), 8, 30),                      # before the first slot
    lambda: _slot(_future_day(6), 10),                         # Sunday
    lambda: _slot(h._now().date() - timedelta(days=2), 10),    # in the past
    lambda: _slot(h._now().date() + timedelta(days=90), 10),   # too far ahead
])
def test_impossible_times_are_refused(conn, world, bad):
    with pytest.raises(InvalidRequest):
        h.book_appointment(conn, world.patient1, world.doc1, bad())


def test_unknown_doctor_is_refused(conn, world):
    with pytest.raises(NotFound):
        h.book_appointment(conn, world.patient1, -1, _slot(_future_day(0), 10))


# ---------- cancelling ----------
def test_cancelling_frees_the_slot(conn, world):
    day = _future_day(0)
    booked = h.book_appointment(conn, world.patient1, world.doc1, _slot(day, 10))
    result = h.cancel_appointment(conn, world.patient1, booked["appointment_id"])
    assert result["status"] == "cancelled" and result["late_cancellation"] is False
    assert "10:00" in h.check_slots(conn, world.visitor, world.doc1, day)["free_slots"]
    assert h.book_appointment(conn, world.patient2, world.doc1, _slot(day, 10))["status"] == "confirmed"


def test_nobody_can_cancel_someone_elses_appointment(conn, world):
    booked = h.book_appointment(conn, world.patient1, world.doc1, _slot(_future_day(0), 10))
    for outsider in (world.patient2, world.doctor2):
        with pytest.raises(NotFound):
            h.cancel_appointment(conn, outsider, booked["appointment_id"])
    assert h.cancel_appointment(conn, world.doctor1, booked["appointment_id"])["status"] == "cancelled"


def test_cancelling_twice_is_refused(conn, world):
    booked = h.book_appointment(conn, world.patient1, world.doc1, _slot(_future_day(0), 10))
    h.cancel_appointment(conn, world.nurse, booked["appointment_id"])
    with pytest.raises(InvalidRequest):
        h.cancel_appointment(conn, world.nurse, booked["appointment_id"])


def test_late_cancellation_is_flagged(conn, world):
    soon = h._now() + timedelta(hours=2)
    appt_id = _insert(conn, "INSERT INTO appointments (patient_id, doctor_id, slot_start) VALUES (%s, %s, %s)",
                      (world.pat1, world.doc1, soon))
    result = h.cancel_appointment(conn, world.patient1, appt_id)
    assert result["late_cancellation"] is True and "fee" in result["note"]


def test_visitors_cannot_cancel(conn, world):
    with pytest.raises(PermissionDenied):
        h.cancel_appointment(conn, world.visitor, 1)


# ---------- doctors and their patients ----------
def test_a_doctor_sees_only_their_own_patients(conn, world):
    mine = h.list_my_patients(conn, world.doctor1)
    assert [p["patient_id"] for p in mine] == [world.pat1]
    assert mine[0]["ward"] == world.ward_name and mine[0]["bed_number"] == 1
    assert h.list_my_patients(conn, world.doctor2) == []


@pytest.mark.parametrize("who", ["patient1", "nurse", "visitor"])
def test_only_doctors_can_list_patients(conn, world, who):
    with pytest.raises(PermissionDenied):
        h.list_my_patients(conn, getattr(world, who))


def test_prescriptions_are_private(conn, world):
    assert h.get_prescriptions(conn, world.doctor1, world.pat1)[0]["medication"] == "Paracetamol"
    assert h.get_prescriptions(conn, world.patient1)[0]["prescribed_by"].startswith("Dr. One")
    with pytest.raises(PermissionDenied):
        h.get_prescriptions(conn, world.doctor2, world.pat1)      # not their patient
    with pytest.raises(PermissionDenied):
        h.get_prescriptions(conn, world.patient2, world.pat1)     # someone else's record
    with pytest.raises(PermissionDenied):
        h.get_prescriptions(conn, world.nurse, world.pat1)
    with pytest.raises(PermissionDenied):
        h.get_prescriptions(conn, world.visitor, world.pat1)


def test_my_appointments_shows_only_my_own(conn, world):
    h.book_appointment(conn, world.patient1, world.doc1, _slot(_future_day(0), 10))
    assert len(h.list_my_appointments(conn, world.patient1)) == 1
    assert h.list_my_appointments(conn, world.patient2) == []
    assert len(h.list_my_appointments(conn, world.doctor1)) == 1
    with pytest.raises(PermissionDenied):
        h.list_my_appointments(conn, world.visitor)