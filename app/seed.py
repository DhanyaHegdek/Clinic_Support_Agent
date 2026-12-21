"""Fill the database with SYNTHETIC hospital data. Safe to re-run (wipes first).

Run:  docker compose exec api python -m app.seed
"""
import os
import random
from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import psycopg
from faker import Faker

fake = Faker("en_IN")
Faker.seed(42)
random.seed(42)

# (department, ward type, doctor specialization)
DEPARTMENTS = [
    ("Cardiology", "general", "Cardiologist"),
    ("Neurology", "general", "Neurologist"),
    ("Orthopedics", "general", "Orthopedic Surgeon"),
    ("Pediatrics", "pediatric", "Pediatrician"),
    ("General Medicine", "general", "General Physician"),
    ("ICU", "icu", "Intensivist"),
    ("Emergency", "emergency", "Emergency Physician"),
]
BEDS_PER_WARD = {"icu": 6}
DEFAULT_BEDS = 10
DOCTORS_PER_DEPT = 2
N_PATIENTS = 60
N_ADMITTED = 25
N_APPOINTMENTS = 30

# Generic, common medicines. Sample data for demos only, not medical advice.
MEDICATIONS = [
    ("Paracetamol", "500 mg", "Every 8 hours", 5),
    ("Amoxicillin", "500 mg", "Every 8 hours", 7),
    ("Pantoprazole", "40 mg", "Once daily before breakfast", 14),
    ("Metformin", "500 mg", "Twice daily with meals", 30),
    ("Amlodipine", "5 mg", "Once daily", 30),
    ("Cetirizine", "10 mg", "Once daily at night", 5),
    ("Ibuprofen", "400 mg", "Every 8 hours after food", 3),
    ("Atorvastatin", "10 mg", "Once daily at night", 30),
]
REASONS = [
    "Chest pain observation", "Post-operative care", "Fracture management",
    "Severe infection", "Neurological evaluation", "Respiratory distress",
    "Dehydration and fever", "Routine monitoring",
]


def main():
    url = os.environ["DATABASE_URL"]
    with psycopg.connect(url) as conn, conn.cursor() as cur:
        cur.execute(
            "TRUNCATE prescriptions, assignments, admissions, appointments, app_users, "
            "patients, doctors, beds, wards, departments RESTART IDENTITY CASCADE"
        )

        # Departments, wards, beds
        dept_of_bed = {}          # bed_id -> department_id
        free_beds = []
        dept_ids = {}
        for dept, ward_type, _ in DEPARTMENTS:
            cur.execute("INSERT INTO departments (name) VALUES (%s) RETURNING id", (dept,))
            dept_id = cur.fetchone()[0]
            dept_ids[dept] = dept_id
            cur.execute(
                "INSERT INTO wards (department_id, name, ward_type) VALUES (%s,%s,%s) RETURNING id",
                (dept_id, f"{dept} Ward", ward_type),
            )
            ward_id = cur.fetchone()[0]
            for n in range(1, BEDS_PER_WARD.get(ward_type, DEFAULT_BEDS) + 1):
                cur.execute(
                    "INSERT INTO beds (ward_id, bed_number) VALUES (%s,%s) RETURNING id",
                    (ward_id, n),
                )
                bed_id = cur.fetchone()[0]
                dept_of_bed[bed_id] = dept_id
                free_beds.append(bed_id)

        # Doctors
        doctors_by_dept = {}
        all_doctors = []
        for dept, _, spec in DEPARTMENTS:
            for _ in range(DOCTORS_PER_DEPT):
                name = "Dr. " + fake.name()
                years = random.randint(3, 30)
                email = f"{fake.user_name()}{random.randint(1, 999)}@samplehospital.test"
                cur.execute(
                    "INSERT INTO doctors (full_name, specialization, department_id, "
                    "qualifications, years_experience, bio, email) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s) RETURNING id",
                    (name, spec, dept_ids[dept],
                     random.choice(["MBBS, MD", "MBBS, MS", "MBBS, DNB"]), years,
                     f"{spec} with {years} years of experience at Sample Hospital.", email),
                )
                doc_id = cur.fetchone()[0]
                doctors_by_dept.setdefault(dept_ids[dept], []).append(doc_id)
                all_doctors.append(doc_id)

        # Patients
        patient_ids = []
        for _ in range(N_PATIENTS):
            cur.execute(
                "INSERT INTO patients (full_name, date_of_birth, gender, phone, blood_group) "
                "VALUES (%s,%s,%s,%s,%s) RETURNING id",
                (fake.name(), fake.date_of_birth(minimum_age=1, maximum_age=90),
                 random.choice(["female", "male", "other"]),
                 fake.phone_number(),
                 random.choice(["A+", "A-", "B+", "B-", "AB+", "O+", "O-"])),
            )
            patient_ids.append(cur.fetchone()[0])

        # Demo logins (see get_caller in main.py): admin, nurse1, doctor1..14, patient1..10
        cur.execute("INSERT INTO app_users (username, role) VALUES ('admin', 'admin'), ('nurse1', 'nurse')")
        for n, doc_id in enumerate(all_doctors, start=1):
            cur.execute("INSERT INTO app_users (username, role, doctor_id) VALUES (%s, 'doctor', %s)",
                        (f"doctor{n}", doc_id))
        for n, pid in enumerate(patient_ids[:10], start=1):
            cur.execute("INSERT INTO app_users (username, role, patient_id) VALUES (%s, 'patient', %s)",
                        (f"patient{n}", pid))

        # Admissions + assignments (admitted patients get a doctor from the bed's department)
        random.shuffle(free_beds)
        assigned = {}  # patient_id -> doctor_id
        for pid, bed_id in zip(patient_ids[:N_ADMITTED], free_beds[:N_ADMITTED]):
            days_ago = random.randint(0, 6)
            cur.execute(
                "INSERT INTO admissions (patient_id, bed_id, admitted_at, reason) VALUES (%s,%s,%s,%s)",
                (pid, bed_id, datetime.now(timezone.utc) - timedelta(days=days_ago),
                 random.choice(REASONS)),
            )
            assigned[pid] = random.choice(doctors_by_dept[dept_of_bed[bed_id]])

        # About half of the other patients are outpatients with a doctor
        for pid in patient_ids[N_ADMITTED:]:
            if random.random() < 0.5:
                assigned[pid] = random.choice(all_doctors)

        for pid, did in assigned.items():
            cur.execute("INSERT INTO assignments (doctor_id, patient_id) VALUES (%s,%s)", (did, pid))
            for med, dose, freq, days in random.sample(MEDICATIONS, random.randint(1, 3)):
                cur.execute(
                    "INSERT INTO prescriptions (patient_id, doctor_id, medication, dosage, "
                    "frequency, duration_days) VALUES (%s,%s,%s,%s,%s,%s)",
                    (pid, did, med, dose, freq, days),
                )

        # Appointments over the next 7 days, on the real slot grid (hospital time, no Sundays),
        # with no doctor double-booked
        hospital_tz = ZoneInfo("Asia/Kolkata")
        today = datetime.now(hospital_tz).date()
        taken = set()
        while len(taken) < N_APPOINTMENTS:
            did = random.choice(all_doctors)
            day = today + timedelta(days=random.randint(1, 7))
            if day.weekday() == 6:  # the clinic is closed on Sundays
                continue
            slot = datetime.combine(day, time(random.randint(9, 16), random.choice([0, 30])),
                                    tzinfo=hospital_tz)
            if (did, slot) in taken:
                continue
            taken.add((did, slot))
            cur.execute(
                "INSERT INTO appointments (patient_id, doctor_id, slot_start) VALUES (%s,%s,%s)",
                (random.choice(patient_ids), did, slot),
            )
        conn.commit()
    print("Seeded: 7 departments, 7 wards, 14 doctors, 60 patients, 25 admissions, "
          "assignments, prescriptions, 30 appointments.")


if __name__ == "__main__":
    main()