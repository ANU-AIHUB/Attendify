import io
import json
import os
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np


_test_directory = tempfile.TemporaryDirectory()
os.environ["ATTENDIFY_DATABASE_PATH"] = str(
    Path(_test_directory.name) / "attendify-test.db"
)
os.environ["ATTENDIFY_SECRET_KEY"] = "test-only-signing-key-not-for-deployment"
os.environ["ATTENDIFY_FACULTY_REGISTRATION_CODE"] = (
    "test-only-faculty-registration-code-long-enough"
)
os.environ["ATTENDIFY_STUDENT_REGISTRATION_CODES"] = (
    '{"STUDENT003":"test-only-student-registration-code-long-enough"}'
)

from backend.app import (
    app,
    check_password_hash,
    create_attendance_code,
    get_db_connection,
    verify_attendance_code,
    verify_student_attendance_code,
)


class AuthenticationTests(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        self.client = app.test_client()
        conn = get_db_connection()
        for table in (
            "attendance",
            "face_embeddings",
            "lectures",
            "students",
            "faculty",
        ):
            conn.execute(f'DELETE FROM "{table}"')
        conn.commit()
        conn.close()

    def add_legacy_accounts(self):
        conn = get_db_connection()
        conn.execute(
            """
            INSERT INTO students
                (student_id, full_name, branch, semester, section, email, mobile, password)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("STUDENT001", "Legacy Student", "AI", 1, "A", "student@example.test",
             "1234567890", "legacy-student-password"),
        )
        conn.execute(
            "INSERT INTO students VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("STUDENT002", "Other Student", "AI", 1, "A", "other@example.test",
             "1234567891", "leave-this-password", None),
        )
        conn.execute(
            "INSERT INTO faculty (faculty_id, name, password) VALUES (?, ?, ?)",
            ("FACULTY01", "Legacy Faculty", "legacy-faculty-password"),
        )
        conn.execute(
            "INSERT INTO faculty (faculty_id, name, password) VALUES (?, ?, ?)",
            ("FACULTY02", "Other Faculty", "leave-this-faculty-password"),
        )
        conn.commit()
        conn.close()

    def test_legacy_login_upgrades_only_the_authenticated_password(self):
        self.add_legacy_accounts()

        student_response = self.client.post(
            "/login",
            json={
                "student_id": "STUDENT001",
                "password": "legacy-student-password",
            },
        )
        faculty_response = self.client.post(
            "/faculty-login",
            json={
                "faculty_id": "FACULTY01",
                "password": "legacy-faculty-password",
            },
        )

        self.assertEqual(student_response.status_code, 200)
        self.assertEqual(faculty_response.status_code, 200)
        self.assertTrue(student_response.json["access_token"])
        self.assertTrue(faculty_response.json["access_token"])

        conn = get_db_connection()
        student_hash = conn.execute(
            "SELECT password FROM students WHERE student_id = 'STUDENT001'"
        ).fetchone()["password"]
        untouched_student_password = conn.execute(
            "SELECT password FROM students WHERE student_id = 'STUDENT002'"
        ).fetchone()["password"]
        faculty_hash = conn.execute(
            "SELECT password FROM faculty WHERE faculty_id = 'FACULTY01'"
        ).fetchone()["password"]
        untouched_faculty_password = conn.execute(
            "SELECT password FROM faculty WHERE faculty_id = 'FACULTY02'"
        ).fetchone()["password"]
        conn.close()

        self.assertTrue(check_password_hash(student_hash, "legacy-student-password"))
        self.assertEqual(untouched_student_password, "leave-this-password")
        self.assertTrue(check_password_hash(faculty_hash, "legacy-faculty-password"))
        self.assertEqual(
            untouched_faculty_password,
            "leave-this-faculty-password",
        )

    def test_registration_hashes_password_and_returns_student_token(self):
        response = self.client.post(
            "/register-student",
            json={
                "student_id": "STUDENT003",
                "full_name": "New Student",
                "branch": "AI",
                "semester": 1,
                "section": "A",
                "email": "new@example.test",
                "mobile": "1234567890",
                "password": "new-student-password-123",
                "registration_code": (
                    "test-only-student-registration-code-long-enough"
                ),
            },
        )

        self.assertEqual(response.status_code, 200)
        token = response.json["access_token"]
        self.assertTrue(token)
        conn = get_db_connection()
        password_hash = conn.execute(
            "SELECT password FROM students WHERE student_id = 'STUDENT003'"
        ).fetchone()["password"]
        conn.close()
        self.assertTrue(check_password_hash(password_hash, "new-student-password-123"))

        profile = self.client.get(
            "/student/profile/STUDENT003",
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(profile.status_code, 200)
        self.assertEqual(profile.json["student_id"], "STUDENT003")

    def test_student_registration_requires_id_specific_code(self):
        body = {
            "student_id": "STUDENT003",
            "full_name": "New Student",
            "branch": "AI",
            "semester": 1,
            "section": "A",
            "email": "new@example.test",
            "mobile": "1234567890",
            "password": "new-student-password-123",
        }

        missing_code = self.client.post("/register-student", json=body)
        body["registration_code"] = "incorrect"
        incorrect_code = self.client.post("/register-student", json=body)

        self.assertEqual(missing_code.status_code, 403)
        self.assertEqual(incorrect_code.status_code, 403)
        conn = get_db_connection()
        student = conn.execute(
            "SELECT student_id FROM students WHERE student_id = 'STUDENT003'"
        ).fetchone()
        conn.close()
        self.assertIsNone(student)

    def test_attendance_code_expires_after_one_grace_interval(self):
        code = create_attendance_code(17, step=100)

        with patch("backend.app.time.time", return_value=101 * 30):
            self.assertTrue(verify_attendance_code(17, code))
        with patch("backend.app.time.time", return_value=102 * 30):
            self.assertFalse(verify_attendance_code(17, code))

    def test_attendance_code_attempts_are_rate_limited(self):
        student_id = "RATE-LIMIT-STUDENT"
        lecture_id = 18
        code = create_attendance_code(lecture_id)
        incorrect_code = "00000000" if code != "00000000" else "00000001"

        with patch("backend.app.time.monotonic", return_value=100):
            for _ in range(5):
                self.assertFalse(
                    verify_student_attendance_code(
                        student_id,
                        lecture_id,
                        incorrect_code,
                    )
                )
            self.assertFalse(
                verify_student_attendance_code(student_id, lecture_id, code)
            )

        with patch("backend.app.time.monotonic", return_value=161):
            self.assertTrue(
                verify_student_attendance_code(student_id, lecture_id, code)
            )

    def test_attendance_code_is_only_disclosed_to_owning_faculty(self):
        self.add_legacy_accounts()
        conn = get_db_connection()
        cursor = conn.execute(
            """
            INSERT INTO lectures
                (subject, subject_code, start_time, end_time, faculty_id,
                 latitude, longitude, radius, branch, semester, section,
                 lecture_date)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "Artificial Intelligence",
                "AI101",
                "00:00",
                "23:59",
                "FACULTY01",
                0,
                0,
                50,
                "AI",
                1,
                "A",
                date.today().isoformat(),
            ),
        )
        lecture_id = cursor.lastrowid
        conn.commit()
        conn.close()

        owner_token = self.client.post(
            "/faculty-login",
            json={
                "faculty_id": "FACULTY01",
                "password": "legacy-faculty-password",
            },
        ).json["access_token"]
        other_token = self.client.post(
            "/faculty-login",
            json={
                "faculty_id": "FACULTY02",
                "password": "leave-this-faculty-password",
            },
        ).json["access_token"]
        url = f"/faculty/lectures/{lecture_id}/attendance-code"

        owner_response = self.client.get(
            url,
            headers={"Authorization": f"Bearer {owner_token}"},
        )
        other_response = self.client.get(
            url,
            headers={"Authorization": f"Bearer {other_token}"},
        )

        self.assertEqual(owner_response.status_code, 200)
        self.assertTrue(
            verify_attendance_code(
                lecture_id,
                owner_response.json["attendance_code"],
            )
        )
        self.assertEqual(other_response.status_code, 403)

    def test_create_lecture_returns_its_id(self):
        self.add_legacy_accounts()
        token = self.client.post(
            "/faculty-login",
            json={
                "faculty_id": "FACULTY01",
                "password": "legacy-faculty-password",
            },
        ).json["access_token"]

        response = self.client.post(
            "/create-lecture",
            json={
                "subject": "Artificial Intelligence",
                "subject_code": "AI101",
                "branch": "AI",
                "semester": 1,
                "section": "A",
                "lecture_date": date.today().isoformat(),
                "start_time": "00:00",
                "end_time": "23:59",
                "faculty_id": "FACULTY01",
                "latitude": 0,
                "longitude": 0,
                "radius": 50,
            },
            headers={"Authorization": f"Bearer {token}"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertIsInstance(response.json["lecture_id"], int)

    def test_attendance_rejects_a_lecture_outside_student_cohort(self):
        self.add_legacy_accounts()
        conn = get_db_connection()
        cursor = conn.execute(
            """
            INSERT INTO lectures
                (subject, subject_code, start_time, end_time, faculty_id,
                 latitude, longitude, radius, branch, semester, section,
                 lecture_date)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "Biology",
                "BIO101",
                "00:00",
                "23:59",
                "FACULTY01",
                0,
                0,
                50,
                "BIO",
                1,
                "A",
                date.today().isoformat(),
            ),
        )
        lecture_id = cursor.lastrowid
        conn.commit()
        conn.close()

        token = self.client.post(
            "/login",
            json={
                "student_id": "STUDENT001",
                "password": "legacy-student-password",
            },
        ).json["access_token"]

        with patch("backend.app.DeepFace.represent") as represent:
            response = self.client.post(
                "/mark-attendance",
                data={
                    "student_id": "STUDENT001",
                    "lecture_id": str(lecture_id),
                    "latitude": "0",
                    "longitude": "0",
                    "attendance_code": create_attendance_code(lecture_id),
                    "image": (io.BytesIO(b"not decoded"), "capture.jpg"),
                },
                headers={"Authorization": f"Bearer {token}"},
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 403)
        represent.assert_not_called()

    def test_attendance_rejects_lectures_outside_scheduled_date(self):
        self.add_legacy_accounts()
        conn = get_db_connection()
        cursor = conn.execute(
            """
            INSERT INTO lectures
                (subject, subject_code, start_time, end_time, faculty_id,
                 latitude, longitude, radius, branch, semester, section,
                 lecture_date)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "Artificial Intelligence",
                "AI101",
                "00:00",
                "23:59",
                "FACULTY01",
                0,
                0,
                50,
                "AI",
                1,
                "A",
                "2000-01-01",
            ),
        )
        lecture_id = cursor.lastrowid
        conn.commit()
        conn.close()

        token = self.client.post(
            "/login",
            json={
                "student_id": "STUDENT001",
                "password": "legacy-student-password",
            },
        ).json["access_token"]
        with patch("backend.app.DeepFace.represent") as represent:
            response = self.client.post(
                "/mark-attendance",
                data={
                    "student_id": "STUDENT001",
                    "lecture_id": str(lecture_id),
                    "latitude": "0",
                    "longitude": "0",
                    "attendance_code": create_attendance_code(lecture_id),
                    "image": (io.BytesIO(b"not decoded"), "capture.jpg"),
                },
                headers={"Authorization": f"Bearer {token}"},
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 409)
        represent.assert_not_called()

    def test_attendance_uses_liveness_check_and_marks_matching_student(self):
        self.add_legacy_accounts()
        conn = get_db_connection()
        conn.execute(
            "INSERT INTO face_embeddings (student_id, embedding) VALUES (?, ?)",
            ("STUDENT001", json.dumps([1.0, 0.0])),
        )
        cursor = conn.execute(
            """
            INSERT INTO lectures
                (subject, subject_code, start_time, end_time, faculty_id,
                 latitude, longitude, radius, branch, semester, section,
                 lecture_date)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "Artificial Intelligence",
                "AI101",
                "00:00",
                "23:59",
                "FACULTY01",
                0,
                0,
                50,
                "AI",
                1,
                "A",
                date.today().isoformat(),
            ),
        )
        lecture_id = cursor.lastrowid
        conn.commit()
        conn.close()
        token = self.client.post(
            "/login",
            json={
                "student_id": "STUDENT001",
                "password": "legacy-student-password",
            },
        ).json["access_token"]
        success, encoded = cv2.imencode(
            ".jpg",
            np.zeros((100, 100, 3), dtype=np.uint8),
        )
        self.assertTrue(success)

        with patch(
            "backend.app.DeepFace.represent",
            return_value=[{"embedding": [1.0, 0.0]}],
        ) as represent:
            response = self.client.post(
                "/mark-attendance",
                data={
                    "student_id": "STUDENT001",
                    "lecture_id": str(lecture_id),
                    "latitude": "0",
                    "longitude": "0",
                    "attendance_code": create_attendance_code(lecture_id),
                    "image": (io.BytesIO(encoded.tobytes()), "capture.jpg"),
                },
                headers={"Authorization": f"Bearer {token}"},
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json["success"])
        self.assertTrue(represent.call_args.kwargs["anti_spoofing"])

    def test_faculty_registration_requires_invite_and_hashes_password(self):
        body = {
            "faculty_id": "FACULTY03",
            "name": "New Faculty",
            "password": "new-faculty-password-123",
            "registration_code": "incorrect",
        }
        rejected = self.client.post("/register-faculty", json=body)
        self.assertEqual(rejected.status_code, 403)

        body["registration_code"] = os.environ["ATTENDIFY_FACULTY_REGISTRATION_CODE"]
        response = self.client.post("/register-faculty", json=body)
        self.assertEqual(response.status_code, 200)

        conn = get_db_connection()
        password_hash = conn.execute(
            "SELECT password FROM faculty WHERE faculty_id = 'FACULTY03'"
        ).fetchone()["password"]
        conn.close()
        self.assertTrue(check_password_hash(password_hash, body["password"]))

    def test_protected_routes_require_role_and_account_ownership(self):
        self.add_legacy_accounts()
        student = self.client.post(
            "/login",
            json={
                "student_id": "STUDENT001",
                "password": "legacy-student-password",
            },
        ).json["access_token"]
        faculty = self.client.post(
            "/faculty-login",
            json={
                "faculty_id": "FACULTY01",
                "password": "legacy-faculty-password",
            },
        ).json["access_token"]

        no_token = self.client.get("/student/profile/STUDENT001")
        wrong_role = self.client.get(
            "/students",
            headers={"Authorization": f"Bearer {student}"},
        )
        other_student = self.client.get(
            "/student/profile/STUDENT002",
            headers={"Authorization": f"Bearer {student}"},
        )
        other_faculty = self.client.get(
            "/student-report/FACULTY02",
            headers={"Authorization": f"Bearer {faculty}"},
        )

        self.assertEqual(no_token.status_code, 401)
        self.assertEqual(wrong_role.status_code, 403)
        self.assertEqual(other_student.status_code, 403)
        self.assertEqual(other_faculty.status_code, 403)

    def test_credential_urls_are_not_an_api(self):
        self.assertEqual(
            self.client.get("/faculty-login/FACULTY01/secret").status_code,
            404,
        )
        self.assertEqual(
            self.client.post("/faculty-login", data="not-json").status_code,
            400,
        )


if __name__ == "__main__":
    unittest.main()
