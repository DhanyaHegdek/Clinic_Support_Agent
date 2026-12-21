"""Fixtures shared by the tests: a rolled-back database connection and a small test hospital."""
import os
import uuid
from types import SimpleNamespace

import psycopg
import pytest

from app.tools.auth import Caller
from tests.helpers import insert


@pytest.fixture
def conn():
    url = os.environ.get("DATABASE_URL")
    if not url:
        pytest.skip("DATABASE_URL is not set")
    try:
        c = psycopg.connect(url, connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("database is not reachable")
    try:
        yield c
    finally:
        c.rollback()
        c.close()


def insert(conn, sql, params):
    return conn.execute(sql + " RETURNING id", params).fetchone()[0]


@pytest.fixture
def world(conn):
    """A small hospital: 1 department, 3 beds (1 occupied), 2 doctors, 2 patients."""
    tag = uuid.uuid4().hex[:8]
    dept = insert(conn, "INSERT INTO departments (name) VALUES (%s)", (f"TestDept {tag}",))
    ward = insert(conn, "INSERT INTO wards (department_id, name, ward_type) VALUES (%s, %s, 'general')",
                   (dept, f"TestWard {tag}"))
    beds = [insert(conn, "INSERT INTO beds (ward_id, bed_number) VALUES (%s, %s)", (ward, n))
            for n in (1, 2, 3)]
    doc_sql = ("INSERT INTO doctors (full_name, specialization, department_id, qualifications, "
               "years_experience, bio, email) VALUES (%s, %s, %s, 'MBBS, MD', 10, 'A test doctor.', %s)")
    doc1 = insert(conn, doc_sql, (f"Dr. One {tag}", f"Testologist {tag}", dept, f"one{tag}@t.test"))
    doc2 = insert(conn, doc_sql, (f"Dr. Two {tag}", f"Testologist {tag}", dept, f"two{tag}@t.test"))
    pat_sql = "INSERT INTO patients (full_name, date_of_birth, gender) VALUES (%s, '1990-01-01', 'female')"
    pat1 = insert(conn, pat_sql, (f"Pat One {tag}",))
    pat2 = insert(conn, pat_sql, (f"Pat Two {tag}",))
    conn.execute("INSERT INTO assignments (doctor_id, patient_id) VALUES (%s, %s)", (doc1, pat1))
    conn.execute("INSERT INTO admissions (patient_id, bed_id, reason) VALUES (%s, %s, 'test')", (pat1, beds[0]))
    conn.execute("INSERT INTO prescriptions (patient_id, doctor_id, medication, dosage, frequency, "
                 "duration_days) VALUES (%s, %s, 'Paracetamol', '500 mg', 'Every 8 hours', 5)", (pat1, doc1))
    return SimpleNamespace(
        tag=tag, dept_name=f"TestDept {tag}", spec=f"Testologist {tag}", ward_name=f"TestWard {tag}",
        doc1=doc1, doc2=doc2, pat1=pat1, pat2=pat2,
        visitor=Caller(), nurse=Caller("nurse"), admin=Caller("admin"),
        patient1=Caller("patient", patient_id=pat1), patient2=Caller("patient", patient_id=pat2),
        doctor1=Caller("doctor", doctor_id=doc1), doctor2=Caller("doctor", doctor_id=doc2))