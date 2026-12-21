"""Hospital data tools.

Every function takes an open database connection and a Caller, checks permissions in code,
and returns plain data (dicts and lists) that can be sent as JSON. Problems are raised as
ToolError subclasses whose messages are safe to show to the person.
"""
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import psycopg
from psycopg.rows import dict_row

from .auth import STAFF, Caller, InvalidRequest, NotFound, PermissionDenied, SlotTaken

HOSPITAL_TZ = ZoneInfo("Asia/Kolkata")
FIRST_SLOT = time(9, 0)      # from the patient handbook: clinic 9:00 AM to 5:00 PM,
LAST_SLOT = time(16, 30)     # 30-minute slots, last one starts at 4:30 PM, closed Sundays
SLOT_MINUTES = 30
MAX_DAYS_AHEAD = 60
LATE_CANCEL_HOURS = 4        # handbook: cancel at least 4 hours before


# ---------- small helpers ----------
def _rows(conn, sql, params=()):
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql, params)
        return cur.fetchall()


def _one(conn, sql, params=()):
    rows = _rows(conn, sql, params)
    return rows[0] if rows else None


def _like(term):
    """Turn user text into a safe ILIKE pattern (escape the wildcard characters)."""
    escaped = term.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _now():
    return datetime.now(HOSPITAL_TZ)


def _as_local(dt):
    """Naive times are read as hospital time; aware times are converted to it."""
    return dt.replace(tzinfo=HOSPITAL_TZ) if dt.tzinfo is None else dt.astimezone(HOSPITAL_TZ)


def slot_times(day):
    """Every appointment start time on `day`, in hospital time. Empty on Sundays."""
    if day.weekday() == 6:
        return []
    t = datetime.combine(day, FIRST_SLOT, tzinfo=HOSPITAL_TZ)
    end = datetime.combine(day, LAST_SLOT, tzinfo=HOSPITAL_TZ)
    slots = []
    while t <= end:
        slots.append(t)
        t += timedelta(minutes=SLOT_MINUTES)
    return slots


def _require(caller, roles, action):
    if caller.role not in roles:
        raise PermissionDenied(f"You do not have permission to {action}.")


def _check_doctor(conn, doctor_id):
    if not _one(conn, "SELECT 1 AS ok FROM doctors WHERE id = %s", (doctor_id,)):
        raise NotFound("No doctor with that id.")


# ---------- read tools ----------
def get_bed_availability(conn, caller, department=None):
    """Staff only. Beds per ward: total, occupied, available. Optional department filter."""
    _require(caller, STAFF, "view bed availability")
    sql = "SELECT ward, department, total_beds, occupied, available FROM ward_occupancy"
    params = []
    if department:
        sql += " WHERE department ILIKE %s"
        params.append(_like(department))
    sql += " ORDER BY department"
    return [dict(r) for r in _rows(conn, sql, params)]


def find_doctors(conn, caller, specialty=None, name=None, limit=20):
    """Anyone. Find doctors by specialization or department, and/or by part of their name."""
    sql = ("SELECT d.id AS doctor_id, d.full_name, d.specialization, dep.name AS department, "
           "d.years_experience FROM doctors d JOIN departments dep ON dep.id = d.department_id")
    where, params = [], []
    if specialty:
        where.append("(d.specialization ILIKE %s OR dep.name ILIKE %s)")
        params += [_like(specialty), _like(specialty)]
    if name:
        where.append("d.full_name ILIKE %s")
        params.append(_like(name))
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY dep.name, d.full_name LIMIT %s"
    params.append(min(max(limit, 1), 50))
    return [dict(r) for r in _rows(conn, sql, params)]


def get_doctor_profile(conn, caller, doctor_id):
    """Anyone. A doctor's public profile (no email)."""
    row = _one(conn,
               "SELECT d.id AS doctor_id, d.full_name, d.specialization, dep.name AS department, "
               "d.qualifications, d.years_experience, d.bio "
               "FROM doctors d JOIN departments dep ON dep.id = d.department_id WHERE d.id = %s",
               (doctor_id,))
    if not row:
        raise NotFound("No doctor with that id.")
    return dict(row)


def check_slots(conn, caller, doctor_id, day):
    """Anyone. Free appointment times for a doctor on a date (hospital time)."""
    _check_doctor(conn, doctor_id)
    today = _now().date()
    if day < today:
        raise InvalidRequest("That date is in the past.")
    if day > today + timedelta(days=MAX_DAYS_AHEAD):
        raise InvalidRequest(f"Appointments can be booked up to {MAX_DAYS_AHEAD} days ahead.")
    base = {"doctor_id": doctor_id, "date": day.isoformat(), "timezone": "Asia/Kolkata"}
    grid = slot_times(day)
    if not grid:
        return {**base, "free_slots": [], "note": "The clinic is closed on Sundays."}
    taken = {r["slot_start"] for r in _rows(
        conn,
        "SELECT slot_start FROM appointments WHERE doctor_id = %s AND status = 'confirmed' "
        "AND slot_start >= %s AND slot_start < %s",
        (doctor_id, grid[0], grid[-1] + timedelta(minutes=SLOT_MINUTES)))}
    now = _now()
    free = [s for s in grid if s not in taken and s > now]
    return {**base, "free_slots": [s.strftime("%H:%M") for s in free]}


def list_my_patients(conn, caller):
    """Doctors only. The patients assigned to this doctor, with their bed if admitted."""
    _require(caller, {"doctor"}, "list patients")
    rows = _rows(conn,
                 "SELECT p.id AS patient_id, p.full_name, p.date_of_birth, p.gender, "
                 "w.name AS ward, b.bed_number "
                 "FROM assignments a JOIN patients p ON p.id = a.patient_id "
                 "LEFT JOIN admissions ad ON ad.patient_id = p.id AND ad.discharged_at IS NULL "
                 "LEFT JOIN beds b ON b.id = ad.bed_id LEFT JOIN wards w ON w.id = b.ward_id "
                 "WHERE a.doctor_id = %s ORDER BY p.full_name",
                 (caller.doctor_id,))
    return [{**r, "date_of_birth": r["date_of_birth"].isoformat()} for r in rows]


def get_prescriptions(conn, caller, patient_id=None):
    """The assigned doctor, or the patient themself. Nobody else."""
    if caller.role == "patient":
        if patient_id is not None and patient_id != caller.patient_id:
            raise PermissionDenied("You can only view your own prescriptions.")
        patient_id = caller.patient_id
    elif caller.role == "doctor":
        if patient_id is None:
            raise InvalidRequest("Say which patient you mean.")
        if not _one(conn, "SELECT 1 AS ok FROM assignments WHERE doctor_id = %s AND patient_id = %s",
                    (caller.doctor_id, patient_id)):
            raise PermissionDenied("That patient is not assigned to you.")
    else:
        raise PermissionDenied("You do not have permission to view prescriptions.")
    rows = _rows(conn,
                 "SELECT pr.medication, pr.dosage, pr.frequency, pr.duration_days, "
                 "d.full_name AS prescribed_by, pr.prescribed_at "
                 "FROM prescriptions pr JOIN doctors d ON d.id = pr.doctor_id "
                 "WHERE pr.patient_id = %s ORDER BY pr.prescribed_at DESC", (patient_id,))
    return [{**r, "prescribed_at": r["prescribed_at"].isoformat()} for r in rows]


def list_my_appointments(conn, caller):
    """Patients and doctors. Their own upcoming confirmed appointments."""
    if caller.role == "patient":
        sql = ("SELECT a.id AS appointment_id, d.full_name AS doctor, a.slot_start "
               "FROM appointments a JOIN doctors d ON d.id = a.doctor_id "
               "WHERE a.patient_id = %s AND a.status = 'confirmed' AND a.slot_start >= %s "
               "ORDER BY a.slot_start LIMIT 50")
        who = caller.patient_id
    elif caller.role == "doctor":
        sql = ("SELECT a.id AS appointment_id, p.full_name AS patient, a.slot_start "
               "FROM appointments a JOIN patients p ON p.id = a.patient_id "
               "WHERE a.doctor_id = %s AND a.status = 'confirmed' AND a.slot_start >= %s "
               "ORDER BY a.slot_start LIMIT 50")
        who = caller.doctor_id
    else:
        raise PermissionDenied("Please sign in to see your appointments.")
    return [{**r, "slot_start": _as_local(r["slot_start"]).isoformat()}
            for r in _rows(conn, sql, (who, _now()))]


# ---------- write tools ----------
def book_appointment(conn, caller, doctor_id, slot_start, patient_id=None):
    """Patients book for themselves. Staff book for a named patient. Visitors cannot book."""
    if caller.role == "patient":
        if patient_id is not None and patient_id != caller.patient_id:
            raise PermissionDenied("You can only book appointments for yourself.")
        patient_id = caller.patient_id
    elif caller.role in STAFF:
        if patient_id is None:
            raise InvalidRequest("Say which patient the appointment is for.")
    else:
        raise PermissionDenied("Please sign in as a patient to book an appointment.")

    local = _as_local(slot_start)
    if not any(local == s for s in slot_times(local.date())):
        raise InvalidRequest("Appointments start every 30 minutes from 9:00 AM to 4:30 PM, "
                             "Monday to Saturday.")
    if local <= _now():
        raise InvalidRequest("That time has already passed.")
    if local.date() > _now().date() + timedelta(days=MAX_DAYS_AHEAD):
        raise InvalidRequest(f"Appointments can be booked up to {MAX_DAYS_AHEAD} days ahead.")
    _check_doctor(conn, doctor_id)
    if not _one(conn, "SELECT 1 AS ok FROM patients WHERE id = %s", (patient_id,)):
        raise NotFound("No patient with that id.")

    try:
        with conn.transaction():  # a savepoint, so a clash does not break the connection
            row = _one(conn,
                       "INSERT INTO appointments (patient_id, doctor_id, slot_start) "
                       "VALUES (%s, %s, %s) RETURNING id, status",
                       (patient_id, doctor_id, local))
    except psycopg.errors.UniqueViolation:
        # The database's unique index is the real protection against double booking
        raise SlotTaken("That slot has just been taken. Please choose another time.") from None
    return {"appointment_id": row["id"], "status": row["status"], "doctor_id": doctor_id,
            "patient_id": patient_id, "slot_start": local.isoformat()}


def cancel_appointment(conn, caller, appointment_id):
    """Patients and doctors cancel their own. Nurses and admins can cancel any."""
    if caller.role == "visitor":
        raise PermissionDenied("Please sign in to manage appointments.")
    appt = _one(conn,
                "SELECT id, patient_id, doctor_id, slot_start, status FROM appointments WHERE id = %s",
                (appointment_id,))
    allowed = appt and (
        caller.role in {"nurse", "admin"}
        or (caller.role == "patient" and appt["patient_id"] == caller.patient_id)
        or (caller.role == "doctor" and appt["doctor_id"] == caller.doctor_id))
    if not allowed:
        raise NotFound("No such appointment.")  # same answer whether it is missing or not yours
    if appt["status"] != "confirmed":
        raise InvalidRequest(f"That appointment is already {appt['status']}.")
    conn.execute("UPDATE appointments SET status = 'cancelled' WHERE id = %s", (appointment_id,))
    hours_left = (appt["slot_start"] - _now()).total_seconds() / 3600
    late = hours_left < LATE_CANCEL_HOURS
    return {"appointment_id": appointment_id, "status": "cancelled", "late_cancellation": late,
            "note": (f"Cancelled with less than {LATE_CANCEL_HOURS} hours' notice, so a no-show fee "
                     "may apply to the next visit." if late else None)}