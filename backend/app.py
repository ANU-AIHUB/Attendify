import csv
import hashlib
import hmac
import logging
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import datetime
from functools import wraps
from math import radians, sin, cos, sqrt, atan2
import json
import numpy as np
from pathlib import Path
from uuid import uuid4

SECRET_KEY = os.environ.get("ATTENDIFY_SECRET_KEY", "")
if len(SECRET_KEY) < 32:
    raise RuntimeError(
        "Set ATTENDIFY_SECRET_KEY to a random secret of at least 32 characters."
    )

import cv2
from deepface import DeepFace
from flask import Flask, g, jsonify, request
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from scipy.spatial.distance import cosine
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.exceptions import HTTPException


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
logger = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = Path(
    os.environ.get("ATTENDIFY_DATABASE_PATH", str(BASE_DIR / "attendify.db"))
).resolve()
LABEL_MAPPING_PATH = BASE_DIR / "label_mapping.csv"
CASCADE_PATH = BASE_DIR / "models" / "haarcascade_frontalface_default.xml"
TRAINER_PATH = BASE_DIR / "trainer.yml"
CAPTURED_FACE_PATH = BASE_DIR / "captured_face.jpg"
DATA_DIR = Path(
    os.environ.get("ATTENDIFY_DATA_DIR", str(BASE_DIR.parent))
).resolve()
DATASET_PATH = DATA_DIR / "dataset"
PROFILE_IMAGE_PATH = DATA_DIR / "profile_image"
TOKEN_MAX_AGE_SECONDS = 12 * 60 * 60
TOKEN_SALT = "attendify-access-token-v1"
TIME_INPUT_FORMATS = (
    "%H:%M",
    "%H:%M:%S",
    "%I:%M %p",
    "%I:%M:%S %p",
)
ATTENDANCE_CODE_PERIOD_SECONDS = 30
ATTENDANCE_CODE_MAX_FAILED_ATTEMPTS = 5
ATTENDANCE_CODE_ATTEMPT_WINDOW_SECONDS = 60
attendance_code_attempts = {}
attendance_code_attempt_lock = threading.Lock()


def get_db_connection():
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def get_token_serializer():
    return URLSafeTimedSerializer(SECRET_KEY, salt=TOKEN_SALT)


def create_access_token(role, subject):
    serializer = get_token_serializer()
    if serializer is None:
        return None
    return serializer.dumps({"role": role, "sub": subject})


def require_auth(*allowed_roles):
    def decorator(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            serializer = get_token_serializer()
            if serializer is None:
                return {
                    "success": False,
                    "message": "Authentication is not configured."
                }, 503

            authorization = request.headers.get("Authorization", "")
            scheme, _, token = authorization.partition(" ")
            if scheme.lower() != "bearer" or not token:
                return {
                    "success": False,
                    "message": "Authentication required."
                }, 401

            try:
                identity = serializer.loads(
                    token,
                    max_age=TOKEN_MAX_AGE_SECONDS
                )
            except (BadSignature, SignatureExpired):
                return {
                    "success": False,
                    "message": "Invalid or expired authentication token."
                }, 401

            if (
                not isinstance(identity, dict)
                or not isinstance(identity.get("sub"), str)
                or identity.get("role") not in ("student", "faculty")
            ):
                return {
                    "success": False,
                    "message": "Invalid authentication token."
                }, 401

            if allowed_roles and identity["role"] not in allowed_roles:
                return {
                    "success": False,
                    "message": "You are not authorized to access this resource."
                }, 403

            g.current_user = identity
            return view(*args, **kwargs)

        return wrapped

    return decorator


def get_json_object():
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else None


def clean_text(value):
    return value.strip() if isinstance(value, str) else ""


def is_password_hash(value):
    return isinstance(value, str) and value.startswith(("scrypt:", "pbkdf2:"))


def verify_password_and_upgrade(conn, table, id_column, account_id, stored, password):
    if is_password_hash(stored):
        try:
            return check_password_hash(stored, password)
        except ValueError:
            return False

    if not isinstance(stored, str) or not hmac.compare_digest(
        stored.encode("utf-8"),
        password.encode("utf-8")
    ):
        return False

    conn.execute(
        f"UPDATE {table} SET password = ? WHERE {id_column} = ? AND password = ?",
        (generate_password_hash(password), account_id, stored)
    )
    conn.commit()
    return True


def valid_new_password(password):
    return isinstance(password, str) and len(password) >= 12


def student_owns_path(student_id):
    return g.current_user["role"] == "student" and (
        student_id.strip().upper() == g.current_user["sub"]
    )


def faculty_owns_path(faculty_id):
    return g.current_user["role"] == "faculty" and (
        faculty_id.strip().upper() == g.current_user["sub"]
    )


def ensure_column(cursor, table_name, column_name, column_definition):
    cursor.execute(f"PRAGMA table_info({table_name})")
    existing_columns = {row[1] for row in cursor.fetchall()}
    if column_name not in existing_columns:
        cursor.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_definition}")


def normalize_time_value(value):
    if value is None:
        return None

    text = str(value).strip()
    if not text:
        return None

    for time_format in TIME_INPUT_FORMATS:
        try:
            return datetime.strptime(text, time_format).strftime("%H:%M")
        except ValueError:
            continue

    return None

def calculate_distance(lat1, lon1, lat2, lon2):
    R = 6371000

    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)

    a = (
        sin(dlat / 2) ** 2
        + cos(radians(lat1))
        * cos(radians(lat2))
        * sin(dlon / 2) ** 2
    )

    c = 2 * atan2(sqrt(a), sqrt(1 - a))

    return R * c


def load_student_registration_codes():
    raw_codes = os.environ.get("ATTENDIFY_STUDENT_REGISTRATION_CODES", "")
    if not raw_codes:
        return None

    try:
        codes = json.loads(raw_codes)
    except json.JSONDecodeError:
        logger.error("Student registration codes are not valid JSON.")
        return None

    if not isinstance(codes, dict) or not codes:
        logger.error("Student registration codes must be a non-empty JSON object.")
        return None

    normalized_codes = {}
    for student_id, code in codes.items():
        if (
            not isinstance(student_id, str)
            or not re.fullmatch(r"[A-Z0-9._-]{3,32}", student_id.upper())
            or not isinstance(code, str)
            or len(code) < 32
        ):
            logger.error("Student registration code configuration is invalid.")
            return None
        normalized_codes[student_id.upper()] = code

    return normalized_codes


def create_attendance_code(lecture_id, step=None):
    if step is None:
        step = int(time.time()) // ATTENDANCE_CODE_PERIOD_SECONDS
    message = f"{lecture_id}:{step}".encode("utf-8")
    digest = hmac.new(
        SECRET_KEY.encode("utf-8"),
        message,
        hashlib.sha256
    ).digest()
    return f"{int.from_bytes(digest[:4], 'big') % 100_000_000:08d}"


def verify_attendance_code(lecture_id, supplied_code):
    if not isinstance(supplied_code, str) or not re.fullmatch(
        r"\d{8}",
        supplied_code
    ):
        return False

    current_step = int(time.time()) // ATTENDANCE_CODE_PERIOD_SECONDS
    return any(
        hmac.compare_digest(
            create_attendance_code(lecture_id, current_step - offset),
            supplied_code
        )
        for offset in (0, 1)
    )


def verify_student_attendance_code(student_id, lecture_id, supplied_code):
    key = (student_id, lecture_id)
    now = time.monotonic()
    with attendance_code_attempt_lock:
        expired_keys = [
            attempt_key
            for attempt_key, (window_started, _) in attendance_code_attempts.items()
            if now - window_started >= ATTENDANCE_CODE_ATTEMPT_WINDOW_SECONDS
        ]
        for attempt_key in expired_keys:
            del attendance_code_attempts[attempt_key]

        window_started, failed_attempts = attendance_code_attempts.get(
            key,
            (now, 0)
        )
        if failed_attempts >= ATTENDANCE_CODE_MAX_FAILED_ATTEMPTS:
            return False

        if verify_attendance_code(lecture_id, supplied_code):
            attendance_code_attempts.pop(key, None)
            return True

        attendance_code_attempts[key] = (
            window_started,
            failed_attempts + 1
        )
        return False


def normalize_lecture_times(conn):
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT id, start_time, end_time
        FROM lectures
        """
    )

    updates = []
    for lecture_id, start_time, end_time in cursor.fetchall():
        normalized_start = normalize_time_value(start_time)
        normalized_end = normalize_time_value(end_time)

        if normalized_start and normalized_end and (
            normalized_start != start_time or normalized_end != end_time
        ):
            updates.append((normalized_start, normalized_end, lecture_id))

    if updates:
        cursor.executemany(
            """
            UPDATE lectures
            SET start_time = ?, end_time = ?
            WHERE id = ?
            """,
            updates,
        )
        conn.commit()


def initialize_database():
    conn = get_db_connection()
    cursor = conn.cursor()

    # STUDENTS TABLE
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            student_id TEXT PRIMARY KEY,
            full_name TEXT NOT NULL,
            branch TEXT NOT NULL,
            semester INTEGER NOT NULL,
            section TEXT NOT NULL,
            email TEXT,
            mobile TEXT,
            password TEXT NOT NULL,
            profile_image TEXT
        )
    """)

    # FACULTY TABLE
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS faculty (
            faculty_id TEXT PRIMARY KEY,
            name TEXT,
            password TEXT
        )
    """)

    # LECTURES TABLE
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS lectures (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            subject TEXT,
            subject_code TEXT,
            start_time TEXT,
            end_time TEXT,
            faculty_id TEXT,
            latitude REAL,
            longitude REAL,
            radius REAL DEFAULT 50,
            branch TEXT,
            semester INTEGER,
            section TEXT,
            lecture_date TEXT
        )
    """)

    # ATTENDANCE TABLE
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT,
            lecture_id INTEGER,
            date TEXT,
            time TEXT
        )
    """)

    # FACE EMBEDDINGS TABLE
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS face_embeddings (
            student_id TEXT PRIMARY KEY,
            embedding TEXT NOT NULL
        )
    """)

    # EXISTING DATABASE MIGRATIONS
    ensure_column(cursor, "students", "password", "password TEXT")
    ensure_column(cursor, "students", "profile_image", "profile_image TEXT")

    ensure_column(cursor, "lectures", "faculty_id", "faculty_id TEXT")
    ensure_column(cursor, "lectures", "subject_code", "subject_code TEXT")
    ensure_column(cursor, "lectures", "latitude", "latitude REAL")
    ensure_column(cursor, "lectures", "longitude", "longitude REAL")
    ensure_column(cursor, "lectures", "radius", "radius REAL DEFAULT 50")
    ensure_column(cursor, "lectures", "branch", "branch TEXT")
    ensure_column(cursor, "lectures", "semester", "semester INTEGER")
    ensure_column(cursor, "lectures", "section", "section TEXT")
    ensure_column(cursor, "lectures", "lecture_date", "lecture_date TEXT")

    ensure_column(cursor, "attendance", "lecture_id", "lecture_id INTEGER")

    normalize_lecture_times(conn)

    conn.commit()
    conn.close()


if not DATABASE_PATH.exists():
    initialize_database()

def save_face_embedding(student_id, image_path):

    embedding = DeepFace.represent(
        img_path=image_path,
        model_name="Facenet",
        enforce_detection=True,
        anti_spoofing=True
    )

    vector = embedding[0]["embedding"]

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT OR REPLACE INTO face_embeddings
        (student_id, embedding)
        VALUES (?, ?)
    """, (
        student_id,
        json.dumps(vector)
    ))

    conn.commit()
    conn.close()

    return True


@app.route("/students")
@require_auth("faculty")
def get_students():
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT student_id, full_name
        FROM students
        """
    )

    records = cursor.fetchall()
    conn.close()

    return {
        "students": [
            {
                "student_id": row[0],
                "name": row[1]
            }
            for row in records
        ]
    }

@app.route("/attendance/subject/<subject>")
@require_auth("faculty")
def get_subject_attendance(subject):
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT students.full_name, attendance.date, attendance.time
        FROM attendance
        JOIN lectures
        ON attendance.lecture_id = lectures.id
        JOIN students
        ON attendance.student_id = students.student_id
        WHERE lectures.subject = ?
        AND lectures.faculty_id = ?
        """,
        (subject, g.current_user["sub"])
    )

    records = cursor.fetchall()
    conn.close()

    return {
        "attendance": [
            {
                "name": row[0],
                "date": row[1],
                "time": row[2]
            }
            for row in records
        ]
    }


@app.route("/login", methods=["POST"])
def login():
    data = get_json_object()
    if data is None:
        return {
            "success": False,
            "message": "A JSON request body is required."
        }, 400

    student_id = str(data.get("student_id", "")).strip().upper()
    password = data.get("password", "")

    if not student_id or not isinstance(password, str) or not password:
        return {
            "success": False,
            "message": "Student ID and password are required."
        }, 400

    if get_token_serializer() is None:
        return {
            "success": False,
            "message": "Authentication is not configured."
        }, 503

    conn = get_db_connection()

    try:
        cursor = conn.cursor()

        cursor.execute(
            """
            SELECT full_name, password
            FROM students
            WHERE student_id = ?
            """,
            (student_id,)
        )

        student = cursor.fetchone()

        if not student:
            return {
                "success": False,
                "message": "Invalid credentials"
            }, 401

        stored_password = student["password"]
        if not verify_password_and_upgrade(
            conn,
            "students",
            "student_id",
            student_id,
            stored_password,
            password
        ):
            return {
                "success": False,
                "message": "Invalid credentials"
            }, 401

        token = create_access_token("student", student_id)

        return {
            "success": True,
            "name": student["full_name"],
            "access_token": token
        }

    finally:
        conn.close()


@app.route("/faculty-login", methods=["POST"])
def faculty_login():
    data = get_json_object()
    if data is None:
        return {
            "success": False,
            "message": "A JSON request body is required."
        }, 400

    faculty_id = str(data.get("faculty_id", "")).strip().upper()
    password = data.get("password", "")
    if not faculty_id or not isinstance(password, str) or not password:
        return {
            "success": False,
            "message": "Faculty ID and password are required."
        }, 400

    if get_token_serializer() is None:
        return {
            "success": False,
            "message": "Authentication is not configured."
        }, 503

    conn = get_db_connection()
    try:
        faculty = conn.execute(
            "SELECT name, password FROM faculty WHERE faculty_id = ?",
            (faculty_id,)
        ).fetchone()
        if not faculty or not verify_password_and_upgrade(
            conn,
            "faculty",
            "faculty_id",
            faculty_id,
            faculty["password"],
            password
        ):
            return {
                "success": False,
                "message": "Invalid credentials."
            }, 401

        return {
            "success": True,
            "name": faculty["name"],
            "access_token": create_access_token("faculty", faculty_id)
        }
    finally:
        conn.close()


def get_student_id_from_label(label):
    mapping = []
    if LABEL_MAPPING_PATH.exists():
        with open(LABEL_MAPPING_PATH, "r", newline="") as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                mapping.append(row)

    for entry in mapping:
        if str(entry["label"]) == str(label):
            return entry["student_id"]

    return None


@app.route("/mark-attendance", methods=["POST"])
@require_auth("student")
def mark_attendance():
    image = request.files.get("image")
    if image is None:
        return {
            "success": False,
            "message": "No image uploaded."
        }, 400

    authenticated_student_id = g.current_user["sub"]
    submitted_student_id = request.form.get("student_id", "").strip().upper()
    if submitted_student_id and submitted_student_id != authenticated_student_id:
        return {
            "success": False,
            "message": "Student identity does not match the authenticated account."
        }, 403

    try:
        lecture_id = int(request.form.get("lecture_id", ""))
        student_latitude = float(request.form.get("latitude", ""))
        student_longitude = float(request.form.get("longitude", ""))
    except (TypeError, ValueError):
        return {
            "success": False,
            "message": "A valid lecture ID and location are required."
        }, 400

    attendance_code = request.form.get("attendance_code", "").strip()
    if (
        lecture_id <= 0
        or not np.isfinite(student_latitude)
        or not np.isfinite(student_longitude)
        or not -90 <= student_latitude <= 90
        or not -180 <= student_longitude <= 180
        or not re.fullmatch(r"\d{8}", attendance_code)
    ):
        return {
            "success": False,
            "message": "Invalid lecture ID, location, or attendance code."
        }, 400

    conn = get_db_connection()
    cursor = conn.cursor()

    try:
        cursor.execute(
            """
            SELECT full_name, branch, semester, section
            FROM students
            WHERE student_id = ?
            """,
            (authenticated_student_id,)
        )
        student = cursor.fetchone()
        if not student:
            return {
                "success": False,
                "message": "Student not found."
            }, 404

        cursor.execute(
            """
            SELECT id, latitude, longitude, radius, branch, semester,
                   section, lecture_date, start_time, end_time
            FROM lectures
            WHERE id = ?
            """,
            (lecture_id,)
        )
        lecture = cursor.fetchone()
        if not lecture:
            return {
                "success": False,
                "message": "Lecture not found."
            }, 404

        now = datetime.now()
        today = now.strftime("%Y-%m-%d")
        current_time = now.strftime("%H:%M")
        lecture_start = normalize_time_value(lecture["start_time"])
        lecture_end = normalize_time_value(lecture["end_time"])
        if (
            lecture["lecture_date"] != today
            or lecture_start is None
            or lecture_end is None
            or not lecture_start <= current_time <= lecture_end
        ):
            return {
                "success": False,
                "message": "Attendance is available only during the scheduled lecture."
            }, 409

        if (
            str(student["branch"] or "").strip().upper()
            != str(lecture["branch"] or "").strip().upper()
            or student["semester"] != lecture["semester"]
            or str(student["section"] or "").strip().upper()
            != str(lecture["section"] or "").strip().upper()
        ):
            return {
                "success": False,
                "message": "This lecture is not assigned to your cohort."
            }, 403

        if not verify_student_attendance_code(
            authenticated_student_id,
            lecture_id,
            attendance_code
        ):
            return {
                "success": False,
                "message": "Invalid or expired attendance code."
            }, 403

        lecture_lat = lecture["latitude"]
        lecture_lng = lecture["longitude"]
        if lecture_lat is None or lecture_lng is None:
            return {
                "success": False,
                "message": "Lecture location is unavailable."
            }, 409

        distance = calculate_distance(
            student_latitude,
            student_longitude,
            lecture_lat,
            lecture_lng
        )
        if distance > (lecture["radius"] or 50):
            return {
                "success": False,
                "message": "Outside lecture radius."
            }, 403

        file_bytes = np.frombuffer(image.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img is None:
            return {
                "success": False,
                "message": "Invalid image file."
            }, 400

        embedding = DeepFace.represent(
            img_path=img,
            model_name="Facenet",
            detector_backend="retinaface",
            enforce_detection=True,
            align=True,
            anti_spoofing=True
        )
        current_embedding = np.array(embedding[0]["embedding"])

        cursor.execute("""
            SELECT student_id, embedding
            FROM face_embeddings
        """)

        rows = cursor.fetchall()

        if len(rows) == 0:
            return {
                "success": False,
                "message": "No face embeddings found"
            }, 404

        best_student = None
        best_distance = 999

        for row in rows:

            db_student_id = row[0]

            db_embedding = np.array(
                json.loads(row[1])
            )

            distance = cosine(
                current_embedding,
                db_embedding
            )

            if distance < best_distance:

                best_distance = distance
                best_student = db_student_id

        if best_student is None:

            return {
                "success": False,
                "message": "Face not recognized"
            }

        if best_distance > 0.40:

            return {
                "success": False,
                "message": "Face not recognized"
            }

        student_id = best_student

        if str(student_id) != authenticated_student_id:

            return {
                "success": False,
                "message": "Face does not match logged-in student"
            }

        student_name = student["full_name"]

        cursor.execute(
            """
            SELECT id
            FROM attendance
            WHERE student_id = ?
            AND lecture_id = ?
            AND date = ?
            """,
            (
                student_id,
                lecture_id,
                today
            )
        )

        record = cursor.fetchone()

        if record:

            return {
                "success": False,
                "message": "Attendance already marked"
            }

        cursor.execute(
            """
            INSERT INTO attendance
            (
                student_id,
                lecture_id,
                date,
                time
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                student_id,
                lecture_id,
                today,
                current_time
            )
        )

        conn.commit()

        return {
            "success": True,
            "name": student_name,
            "message": "Attendance Marked Successfully"
        }

    except Exception:
        conn.rollback()
        logger.exception("Attendance processing failed")

        return {
            "success": False,
            "message": "Unable to mark attendance. Please try again."
        }, 500

    finally:
        conn.close()

@app.route("/create-lecture", methods=["POST"])
@require_auth("faculty")
def create_lecture():
    data = get_json_object()
    if data is None:
        return {
            "success": False,
            "message": "A JSON request body is required."
        }, 400

    subject = clean_text(data.get("subject"))
    subject_code = clean_text(data.get("subject_code")).upper()
    branch = clean_text(data.get("branch")).upper()

    semester = data.get("semester")
    section = clean_text(data.get("section")).upper()
    lecture_date = data.get("lecture_date")
    raw_start_time = data.get("start_time")
    raw_end_time = data.get("end_time")
    start_time = normalize_time_value(raw_start_time)
    end_time = normalize_time_value(raw_end_time)
    submitted_faculty_id = clean_text(data.get("faculty_id"))
    faculty_id = g.current_user["sub"]
    latitude = data.get("latitude")
    longitude = data.get("longitude")
    radius = data.get("radius", 50)

    if submitted_faculty_id and (
        str(submitted_faculty_id).strip().upper() != faculty_id
    ):
        return {
            "success": False,
            "message": "Faculty identity does not match the authenticated account."
        }, 403

    if (
        not subject
        or not subject_code
        or not start_time
        or not end_time
        or not branch
        or not section
        or not lecture_date
    ):
        return {
            "success": False,
            "message": "Missing required fields."
        }, 400

    if start_time is None:
        return {
            "success": False,
            "message": "Invalid start_time format."
        }, 400

    if end_time is None or start_time >= end_time:
        return {
            "success": False,
            "message": "Invalid end_time format."
        }, 400

    try:
        semester = int(semester)
        latitude = float(latitude)
        longitude = float(longitude)
        radius = float(radius)
        datetime.strptime(lecture_date, "%Y-%m-%d")
    except (TypeError, ValueError):
        return {
            "success": False,
            "message": "Invalid semester, lecture date, or location."
        }, 400

    if (
        semester < 1
        or not np.isfinite(latitude)
        or not np.isfinite(longitude)
        or not np.isfinite(radius)
        or not -90 <= latitude <= 90
        or not -180 <= longitude <= 180
        or radius <= 0
    ):
        return {
            "success": False,
            "message": "Invalid semester, lecture date, or location."
        }, 400

    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute(
        """
        SELECT id
        FROM lectures
        WHERE branch = ?
        AND semester = ?
        AND section = ?
        AND lecture_date = ?
        AND start_time < ?
        AND end_time > ?
        """,
        (
            branch,
            semester,
            section,
            lecture_date,
            end_time,
            start_time
        )
    )

    existing_lecture = cursor.fetchone()
    if existing_lecture:
        conn.close()
        return {
            "success": False,
            "message": "Lecture already exists for this Branch, Semester and Section during this time"
        }, 400

    cursor.execute(
        """
       INSERT INTO lectures
        (
            subject,
            subject_code,
            start_time,
            end_time,
            faculty_id,
            latitude,
            longitude,
            radius,
            branch,
            semester,
            section,
            lecture_date
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            subject,
            subject_code,
            start_time,
            end_time,
            faculty_id,
            latitude,
            longitude,
            radius,
            branch,
            semester,
            section,
            lecture_date
        )
    )

    conn.commit()
    lecture_id = cursor.lastrowid
    conn.close()

    return {
        "success": True,
        "message": "Lecture Created",
        "lecture_id": lecture_id
    }


@app.route(
    "/faculty/lectures/<int:lecture_id>/attendance-code",
    methods=["GET"]
)
@require_auth("faculty")
def get_lecture_attendance_code(lecture_id):
    conn = get_db_connection()
    try:
        lecture = conn.execute(
            """
            SELECT faculty_id, lecture_date, start_time, end_time
            FROM lectures
            WHERE id = ?
            """,
            (lecture_id,)
        ).fetchone()
    finally:
        conn.close()

    if not lecture:
        return {
            "success": False,
            "message": "Lecture not found."
        }, 404

    if lecture["faculty_id"] != g.current_user["sub"]:
        return {
            "success": False,
            "message": "You are not authorized to view this lecture's code."
        }, 403

    now = datetime.now()
    current_time = now.strftime("%H:%M")
    start_time = normalize_time_value(lecture["start_time"])
    end_time = normalize_time_value(lecture["end_time"])
    if (
        lecture["lecture_date"] != now.strftime("%Y-%m-%d")
        or start_time is None
        or end_time is None
        or not start_time <= current_time <= end_time
    ):
        return {
            "success": False,
            "message": "Attendance codes are available only during the scheduled lecture."
        }, 409

    return {
        "success": True,
        "attendance_code": create_attendance_code(lecture_id),
        "valid_for_seconds": (
            ATTENDANCE_CODE_PERIOD_SECONDS
            - int(time.time()) % ATTENDANCE_CODE_PERIOD_SECONDS
        )
    }


@app.route("/student-report")
@require_auth("faculty")
def student_report_all():
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT students.full_name,
               lectures.subject,
               attendance.date,
               attendance.time
        FROM attendance
        JOIN students
        ON attendance.student_id = students.student_id
        JOIN lectures
        ON attendance.lecture_id = lectures.id
        WHERE lectures.faculty_id = ?
        """,
        (g.current_user["sub"],)
    )

    records = cursor.fetchall()
    conn.close()

    return {
        "reports": [
            {
                "name": row[0],
                "subject": row[1],
                "date": row[2],
                "time": row[3]
            }
            for row in records
        ]
    }


@app.route("/export-csv")
@require_auth("faculty")
def export_all_csv():
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT students.full_name,
               lectures.subject,
               attendance.date,
               attendance.time
        FROM attendance
        JOIN students
        ON attendance.student_id = students.student_id
        JOIN lectures
        ON attendance.lecture_id = lectures.id
        WHERE lectures.faculty_id = ?
        """,
        (g.current_user["sub"],)
    )

    records = cursor.fetchall()

    with open(
        BASE_DIR / "attendance_report.csv",
        "w",
        newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow([
            "Student",
            "Subject",
            "Date",
            "Time"
        ])
        writer.writerows(records)

    conn.close()

    return {
        "success": True,
        "message": "CSV Exported"
    }


@app.route("/export-csv/<faculty_id>")
@require_auth("faculty")
def export_faculty_csv(faculty_id):
    if not faculty_owns_path(faculty_id):
        return {
            "success": False,
            "message": "You are not authorized to export this faculty's report."
        }, 403

    faculty_id = g.current_user["sub"]
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT students.full_name,
               lectures.subject,
               attendance.date,
               attendance.time
        FROM attendance
        JOIN students
        ON attendance.student_id = students.student_id
        JOIN lectures
        ON attendance.lecture_id = lectures.id
        WHERE lectures.faculty_id = ?
        """,
        (faculty_id,)
    )

    records = cursor.fetchall()

    with open(
        BASE_DIR / f"{faculty_id}_attendance_report.csv",
        "w",
        newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow([
            "Student",
            "Subject",
            "Date",
            "Time"
        ])
        writer.writerows(records)

    conn.close()

    return {
        "success": True,
        "message": "CSV Exported"
    }
@app.route('/register-faculty', methods=['POST'])
def register_faculty():
    data = get_json_object()
    if data is None:
        return {
            "success": False,
            "message": "A JSON request body is required."
        }, 400

    faculty_id = clean_text(data.get("faculty_id")).upper()
    name = clean_text(data.get("name"))
    password = data.get("password")
    if (
        not re.fullmatch(r"[A-Z0-9._-]{3,32}", faculty_id)
        or not name
        or not valid_new_password(password)
    ):
        return {
            "success": False,
            "message": "Enter a valid faculty ID, name, and password (at least 12 characters)."
        }, 400

    if get_token_serializer() is None:
        return {
            "success": False,
            "message": "Authentication is not configured."
        }, 503

    registration_code = os.environ.get("ATTENDIFY_FACULTY_REGISTRATION_CODE", "")
    supplied_code = data.get("registration_code")
    if len(registration_code) < 32:
        return {
            "success": False,
            "message": "Faculty registration is not configured."
        }, 503
    if (
        not isinstance(supplied_code, str)
        or not hmac.compare_digest(
            registration_code.encode("utf-8"),
            supplied_code.encode("utf-8")
        )
    ):
        return {
            "success": False,
            "message": "Invalid faculty registration code."
        }, 403

    conn = get_db_connection()

    try:
        conn.execute("""
            INSERT INTO faculty
            (faculty_id, name, password)
            VALUES (?, ?, ?)
        """, (
            faculty_id,
            name,
            generate_password_hash(password)
        ))

        conn.commit()

        return {
            "success": True,
            "message": "Faculty registered successfully."
        }

    except sqlite3.IntegrityError:
        conn.rollback()
        return {
            "success": False,
            "message": "Faculty ID already registered."
        }, 409

    except Exception:
        conn.rollback()
        logger.exception("Faculty registration failed")

        return {
            "success": False,
            "message": "Faculty registration failed. Please try again."
        }, 500

    finally:
        conn.close()


@app.route("/student-report/<faculty_id>")
@require_auth("faculty")
def student_report_by_faculty(faculty_id):
    if not faculty_owns_path(faculty_id):
        return {
            "success": False,
            "message": "You are not authorized to view this faculty's report."
        }, 403
    faculty_id = g.current_user["sub"]

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT students.full_name,
               lectures.subject,
               attendance.date,
               attendance.time
        FROM attendance
        JOIN students
        ON attendance.student_id = students.student_id
        JOIN lectures
        ON attendance.lecture_id = lectures.id
        WHERE lectures.faculty_id = ?
        """,
        (faculty_id,)
    )

    records = cursor.fetchall()
    conn.close()

    return {
        "reports": [
            {
                "name": row[0],
                "subject": row[1],
                "date": row[2],
                "time": row[3]
            }
            for row in records
        ]
    }
@app.route('/register-student', methods=['POST'])
def register_student():
    data = get_json_object()
    if data is None:
        return {
            "success": False,
            "message": "A JSON request body is required."
        }, 400

    student_id = clean_text(data.get("student_id")).upper()
    full_name = clean_text(data.get("full_name"))
    branch = clean_text(data.get("branch")).upper()
    section = clean_text(data.get("section")).upper()
    email = clean_text(data.get("email"))
    mobile = clean_text(data.get("mobile"))
    password = data.get("password")
    try:
        semester = int(data.get("semester"))
    except (TypeError, ValueError):
        return {
            "success": False,
            "message": "Semester must be a valid number."
        }, 400

    if (
        not re.fullmatch(r"[A-Z0-9._-]{3,32}", student_id)
        or not full_name
        or not branch
        or not section
        or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email)
        or semester < 1
        or not mobile.isdigit()
        or len(mobile) != 10
        or not valid_new_password(password)
    ):
        return {
            "success": False,
            "message": "Enter valid registration details, a 10-digit mobile number, and a password of at least 12 characters."
        }, 400

    if get_token_serializer() is None:
        return {
            "success": False,
            "message": "Authentication is not configured."
        }, 503

    registration_codes = load_student_registration_codes()
    if registration_codes is None:
        return {
            "success": False,
            "message": "Student registration is not configured."
        }, 503

    expected_code = registration_codes.get(student_id)
    supplied_code = data.get("registration_code")
    if (
        expected_code is None
        or not isinstance(supplied_code, str)
        or not hmac.compare_digest(
            expected_code.encode("utf-8"),
            supplied_code.encode("utf-8")
        )
    ):
        return {
            "success": False,
            "message": "Invalid student registration code."
        }, 403

    conn = get_db_connection()

    try:
        conn.execute("""
            INSERT INTO students
            (student_id, full_name, branch,
             semester, section, email,
             mobile, password)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            student_id,
            full_name,
            branch,
            semester,
            section,
            email,
            mobile,
            generate_password_hash(password)
        ))

        conn.commit()

        return {
            "success": True,
            "message": "Student registered successfully.",
            "access_token": create_access_token("student", student_id)
        }

    except sqlite3.IntegrityError:
        conn.rollback()
        return {
            "success": False,
            "message": "Student ID already registered."
        }, 409

    except Exception:
        conn.rollback()
        logger.exception("Student registration failed")

        return {
            "success": False,
            "message": "Student registration failed. Please try again."
        }, 500

    finally:
        conn.close()


def is_duplicate_face(new_embedding, threshold=0.40):

    conn = get_db_connection()
    try:
        rows = conn.execute("""
            SELECT student_id, embedding
            FROM face_embeddings
        """).fetchall()
    finally:
        conn.close()

    new_embedding = np.array(new_embedding)

    for row in rows:
        stored_embedding = np.array(json.loads(row["embedding"]))
        if cosine(new_embedding, stored_embedding) <= threshold:
            return True, row["student_id"]

    return False, None


@app.route('/upload-face', methods=['POST'])
@require_auth("student")
def upload_face():
    student_id = g.current_user["sub"]
    submitted_student_id = request.form.get("student_id", "").strip().upper()
    image_file = request.files.get("image")
    if submitted_student_id and submitted_student_id != student_id:
        return jsonify({
            "success": False,
            "message": "Student identity does not match the authenticated account."
        }), 403
    if image_file is None:
        return jsonify({
            "success": False,
            "message": "An image is required."
        }), 400

    if not re.fullmatch(r"[A-Z0-9._-]{3,32}", student_id):
        return jsonify({
            "success": False,
            "message": "Invalid student ID."
        }), 400

    image_bytes = image_file.read()
    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[0] < 80 or image.shape[1] < 80:
        return jsonify({
            "success": False,
            "message": "The uploaded file is not a valid face image."
        }), 400

    save_dir = DATASET_PATH / student_id
    save_dir.mkdir(parents=True, exist_ok=True)
    image_path = save_dir / f"{uuid4().hex}.jpg"
    if not cv2.imwrite(str(image_path), image):
        return jsonify({
            "success": False,
            "message": "The image could not be stored."
        }), 500

    try:
        embedding = DeepFace.represent(
            img_path=str(image_path),
            model_name="Facenet",
            detector_backend="retinaface",
            enforce_detection=True,
            align=True,
            anti_spoofing=True
        )
        vector = embedding[0]["embedding"]
        if len(vector) != 128 or not np.isfinite(vector).all():
            raise ValueError("Face model returned an invalid embedding.")

        duplicate, _ = is_duplicate_face(vector)

        if duplicate:
            image_path.unlink(missing_ok=True)
            return jsonify({
                "success": False,
                "message": "This face is already registered."
            }), 409 

        conn = get_db_connection()
        try:
            conn.execute("""
                INSERT OR REPLACE INTO face_embeddings
                (student_id, embedding)
                VALUES (?, ?)
            """, (student_id, json.dumps(vector)))
            conn.commit()
        finally:
            conn.close()

        return jsonify({
            "success": True,
            "message": "Face embedding saved"
        })

    except Exception:
        image_path.unlink(missing_ok=True)
        logger.exception("Face registration failed")
        return jsonify({
            "success": False,
            "message": "Face registration failed. Please try again."
        }), 500


@app.route('/train-model', methods=['POST'])
@require_auth("faculty")
def train_model_api():
    training_script = BASE_DIR / "train_model.py"
    if not training_script.is_file():
        return jsonify({
            "success": False,
            "message": "Model training is unavailable on this installation."
        }), 501
    try:
        result = subprocess.run(
            [sys.executable, str(training_script)],
            capture_output=True,
            text=True,
            cwd=str(BASE_DIR),
            timeout=300,
            check=False
        )
        if result.returncode != 0:
            logger.error("Model training failed: %s", result.stderr[-4000:])
            return jsonify({
                "success": False,
                "message": "Model training failed."
            }), 500
        return jsonify({
            "success": True,
            "output": result.stdout
        })
    except (OSError, subprocess.TimeoutExpired):
        logger.exception("Model training could not be completed")
        return jsonify({
            "success": False,
            "message": "Model training could not be completed."
        }), 500
    
@app.route("/student/live-lectures/<student_id>", methods=["GET"])
@require_auth("student")
def get_live_lectures(student_id):
    if not student_owns_path(student_id):
        return {
            "success": False,
            "message": "You are not authorized to view this student's lectures."
        }, 403
    student_id = g.current_user["sub"]

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT branch, semester, section
        FROM students
        WHERE student_id = ?
    """, (student_id,))

    student = cursor.fetchone()
    if not student:
        conn.close()
        return {
            "success": False,
            "message": "Student not found"
        }, 404

    today = datetime.now().strftime("%Y-%m-%d")
    current_time = datetime.now().strftime("%H:%M")

    cursor.execute("""
        SELECT *
        FROM lectures
        WHERE branch = ?
        AND semester = ?
        AND section = ?
        AND lecture_date = ?
        AND start_time <= ?
        AND end_time >= ?
    """, (
        student["branch"],
        student["semester"],
        student["section"],
        today,
        current_time,
        current_time
    ))

    lectures = [dict(row) for row in cursor.fetchall()]

    conn.close()

    return {
        "success": True,
        "lectures": lectures
    }
@app.route("/student/attendance-summary/<student_id>", methods=["GET"])
@require_auth("student")
def attendance_summary(student_id):
    if not student_owns_path(student_id):
        return {
            "success": False,
            "message": "You are not authorized to view this student's attendance."
        }, 403
    student_id = g.current_user["sub"]

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT COUNT(*)
        FROM attendance
        WHERE student_id = ?
    """, (student_id,))

    total_attended = cursor.fetchone()[0]

    conn.close()

    return {
        "success": True,
        "total_attended": total_attended
    }

@app.route("/faculty/lecture-summary/<faculty_id>", methods=["GET"])
@require_auth("faculty")
def faculty_lecture_summary(faculty_id):
    if not faculty_owns_path(faculty_id):
        return {
            "success": False,
            "message": "You are not authorized to view this faculty's lectures."
        }, 403

    faculty_id = faculty_id.strip().upper()

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
    SELECT subject,
           subject_code,
           COUNT(*) AS total
    FROM lectures
    WHERE faculty_id = ?
    GROUP BY subject, subject_code
""", (faculty_id,))

    rows = cursor.fetchall()

    data = []

    for row in rows:
        data.append({
            "subject": row[0],
            "subject_code": row[1],
            "total": row[2]
        })

    conn.close()

    return {
        "success": True,
        "subjects": data
    }


@app.route("/student/attendance-percentage/<student_id>")
@require_auth("student")
def attendance_percentage(student_id):
    if not student_owns_path(student_id):
        return {
            "success": False,
            "message": "You are not authorized to view this student's attendance."
        }, 403
    student_id = g.current_user["sub"]

    conn = get_db_connection()
    cursor = conn.cursor()

    # Attendance marked by student
    cursor.execute("""
        SELECT COUNT(*)
        FROM attendance
        WHERE student_id = ?
    """, (student_id,))

    attended = cursor.fetchone()[0]

    # Get student's branch, semester, section
    cursor.execute("""
        SELECT branch, semester, section
        FROM students
        WHERE student_id = ?
    """, (student_id,))

    student = cursor.fetchone()

    if not student:

        conn.close()

        return {
            "success": False,
            "message": "Student not found"
        }

    branch, semester, section = student

    # Count only lectures eligible for this student
    cursor.execute("""
        SELECT COUNT(*)
        FROM lectures
        WHERE branch = ?
        AND semester = ?
        AND section = ?
    """, (branch, semester, section))

    total_lectures = cursor.fetchone()[0]

    percentage = 0

    if total_lectures > 0:
        percentage = round(
            (attended * 100) / total_lectures,
            2
        )

    conn.close()

    return {
        "success": True,
        "attended": attended,
        "total_lectures": total_lectures,
        "percentage": percentage,
        "branch": branch,
        "semester": semester,
        "section": section
    }
@app.route("/student/subject-attendance/<student_id>")
@require_auth("student")
def subject_attendance(student_id):
    if not student_owns_path(student_id):
        return {
            "success": False,
            "message": "You are not authorized to view this student's attendance."
        }, 403
    student_id = g.current_user["sub"]

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT branch, semester, section
        FROM students
        WHERE student_id = ?
    """, (student_id,))

    student = cursor.fetchone()

    if not student:

        conn.close()

        return {
            "success": False,
            "message": "Student not found"
        }

    branch, semester, section = student

    cursor.execute("""
        SELECT DISTINCT subject
        FROM lectures
        WHERE branch = ?
        AND semester = ?
        AND section = ?
    """, (branch, semester, section))

    subjects = cursor.fetchall()

    result = []

    for row in subjects:

        subject = row[0]

        # Total lectures of this subject
        cursor.execute("""
            SELECT COUNT(*)
            FROM lectures
            WHERE subject = ?
            AND branch = ?
            AND semester = ?
            AND section = ?
        """, (subject, branch, semester, section))

        total = cursor.fetchone()[0]

        # Attended lectures of this subject
        cursor.execute("""
            SELECT COUNT(*)
            FROM attendance a
            JOIN lectures l
            ON a.lecture_id = l.id
            WHERE a.student_id = ?
            AND l.subject = ?
        """, (student_id, subject))

        attended = cursor.fetchone()[0]

        percentage = 0

        if total > 0:
            percentage = round(
                (attended * 100) / total,
                2
            )

        result.append({
            "subject": subject,
            "attended": attended,
            "total": total,
            "percentage": percentage
        })

    conn.close()

    return {
        "success": True,
        "subjects": result
    }
@app.route("/student/profile/<student_id>")
@require_auth("student")
def student_profile(student_id):
    if not student_owns_path(student_id):
        return {
            "success": False,
            "message": "You are not authorized to view this student's profile."
        }, 403
    student_id = g.current_user["sub"]

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT full_name,
               student_id,
               branch,
               semester,
               section,
               email,
               mobile
        FROM students
        WHERE student_id = ?
    """, (student_id,))

    row = cursor.fetchone()

    conn.close()

    if not row:
        return {"success": False}

    return {
        "success": True,
        "full_name": row[0],
        "student_id": row[1],
        "branch": row[2],
        "semester": row[3],
        "section": row[4],
        "email": row[5],
        "mobile": row[6]
    }

@app.route("/student/upload-profile-image", methods=["POST"])
@require_auth("student")
def upload_profile_image():

    student_id = g.current_user["sub"]
    submitted_student_id = request.form.get("student_id", "").strip().upper()
    if submitted_student_id and submitted_student_id != student_id:
        return {
            "success": False,
            "message": "Student identity does not match the authenticated account."
        }, 403

    image_file = request.files.get("image")
    if image_file is None:
        return {"success": False, "message": "No image uploaded."}, 400
    if not re.fullmatch(r"[A-Z0-9._-]{3,32}", student_id):
        return {"success": False, "message": "Invalid student ID."}, 400

    image = cv2.imdecode(
        np.frombuffer(image_file.read(), np.uint8),
        cv2.IMREAD_COLOR
    )
    if image is None:
        return {"success": False, "message": "Invalid image file."}, 400

    PROFILE_IMAGE_PATH.mkdir(parents=True, exist_ok=True)
    filename = f"{student_id}.jpg"
    save_path = PROFILE_IMAGE_PATH / filename
    if not cv2.imwrite(str(save_path), image):
        return {"success": False, "message": "Image could not be stored."}, 500

    conn = get_db_connection()
    try:
        cursor = conn.execute("""
            UPDATE students
            SET profile_image = ?
            WHERE student_id = ?
        """, (filename, student_id))
        if cursor.rowcount == 0:
            return {"success": False, "message": "Student not found."}, 404
        conn.commit()
    except Exception:
        conn.rollback()
        logger.exception("Profile image update failed")
        return {"success": False, "message": "Image upload failed."}, 500
    finally:
        conn.close()

    return {
        "success": True,
        "filename": filename
    }


@app.route('/test-train')
@require_auth("faculty")
def test_train():
    return train_model_api()


@app.route("/health", methods=["GET"])
def health():
    conn = None
    try:
        conn = get_db_connection()
        conn.execute("SELECT 1").fetchone()
    except sqlite3.Error:
        logger.exception("Health check database query failed")
        return {"success": False, "status": "unavailable"}, 503
    finally:
        if conn is not None:
            conn.close()
    return {"success": True, "status": "ok"}


@app.errorhandler(413)
def request_too_large(_error):
    return {
        "success": False,
        "message": "Uploaded request exceeds the 10 MB limit."
    }, 413


@app.errorhandler(Exception)
def handle_unexpected_error(error):
    if isinstance(error, HTTPException):
        return error
    logger.error(
        "Unhandled API error",
        exc_info=(type(error), error, error.__traceback__)
    )
    return {
        "success": False,
        "message": "An unexpected server error occurred."
    }, 500



if __name__ == "__main__":
    if not os.environ.get("ATTENDIFY_SECRET_KEY"):
        raise RuntimeError("Set ATTENDIFY_SECRET_KEY before starting Attendify.")
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)
