# Attendify

Attendify is a Flask/SQLite attendance API and companion Android application. It retains the existing lecture scheduling, GPS geofencing, attendance reporting, DeepFace/FaceNet recognition, RetinaFace detection, and OpenCV processing flows.

## Backend setup

Use Python 3.10 or another version supported by the pinned TensorFlow release:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Set a stable, private signing key before starting the API. Do not commit the key or put it in Android source:

```powershell
$env:ATTENDIFY_SECRET_KEY = "<generate-and-store-a-long-random-secret>"
$env:ATTENDIFY_FACULTY_REGISTRATION_CODE = "<private-random-invitation-code-of-at-least-32-characters>"
$env:ATTENDIFY_STUDENT_REGISTRATION_CODES = '{"STUDENT001":"<unique-random-code-of-at-least-32-characters>"}'
python backend/app.py
```

Faculty self-registration is gated by this environment-configured invitation code. Provide it only to authorized faculty; it is entered at registration and is never compiled into the APK. Student self-registration requires a separate institution-issued code mapped to that exact student ID in `ATTENDIFY_STUDENT_REGISTRATION_CODES`. Generate a unique, high-entropy code for each student and distribute it through a verified institutional channel. Keep the JSON map in host secrets, not source control; registration is unavailable if the map is missing or invalid.

By default, the API uses `backend/attendify.db` and stores uploaded face/profile images in root-level `dataset/` and `profile_image/` directories. To persist these on a mounted data volume, set `ATTENDIFY_DATABASE_PATH` and `ATTENDIFY_DATA_DIR` to absolute paths on that volume. Keep the database, backups, face images, model weights, and signing key out of public GitHub repositories and image builds. The root `.gitignore` excludes local database files and face datasets.

### Production

Run behind a hosting provider or reverse proxy that terminates HTTPS. Configure `ATTENDIFY_SECRET_KEY`, `ATTENDIFY_FACULTY_REGISTRATION_CODE`, `ATTENDIFY_STUDENT_REGISTRATION_CODES`, `PORT`, `ATTENDIFY_DATABASE_PATH`, and `ATTENDIFY_DATA_DIR` in the host's secret/environment settings. Keep the mounted data paths persistent across restarts and deployments.

```bash
gunicorn -c backend/gunicorn.conf.py backend.app:app
```

The Gunicorn configuration uses one worker because the face-recognition stack is memory-intensive. Do not treat ephemeral free-tier filesystems as persistent SQLite storage. No public deployment is configured by this repository.

## Authentication and API

- Student and faculty registration accept JSON over `POST`.
- Student registration requires the institution-issued code mapped to the submitted student ID; a shared signup code is not accepted.
- Student login is `POST /login`; faculty login is `POST /faculty-login`. Both accept `{"student_id" or "faculty_id": "...", "password": "..."}` and return a short-lived bearer token.
- New passwords are stored as salted password hashes. An existing plaintext password is upgraded only after that account authenticates successfully; other accounts are not changed.
- Existing database files are not automatically schema-migrated at startup. A new database file is initialized with the existing schema.
- Send the returned token as `Authorization: Bearer <access_token>` to protected endpoints. Tokens expire after 12 hours.
- Student routes are restricted to the authenticated student. Faculty reports, exports, lecture creation, and summaries are restricted to the authenticated faculty account.
- `GET /health` is a public process/database health check.

The API also exposes existing registration, live lecture, attendance summary/percentage, subject attendance, profile, attendance marking, face upload, and CSV export operations. Attendance is restricted to the student's branch/semester/section and the lecture's scheduled date/time. Face enrollment and attendance use DeepFace anti-spoofing in addition to FaceNet matching. Attendance also requires an eight-digit classroom code shown to the authenticated faculty member for that active lecture; it rotates every 30 seconds, the immediately prior interval is accepted for network delay, and failed attempts are rate-limited per student and lecture. Client GPS remains an additional geofence check, not proof of location; a classroom code can still be relayed, so production deployments needing stronger presence guarantees should add a device-attestation or equivalent institution-controlled mechanism. Uploads are size-limited, decoded as images, and stored using server-generated paths; FaceNet embeddings remain in SQLite.

## Tests

Backend auth tests use a temporary SQLite database:

```powershell
python -m unittest discover -s backend/tests -v
```

Do not run tests with `ATTENDIFY_DATABASE_PATH` pointed at the live database. Face-recognition endpoints require the DeepFace model weights and a valid face image; run those checks locally and do not upload biometric data to third parties.

## Android

The Android Studio source is maintained as a companion project. It uses a single API base URL configuration and a shared OkHttp client that sends the stored bearer token. Debug builds default to the Android emulator host; release builds require an HTTPS API URL.

```powershell
.\gradlew.bat assembleDebug
.\gradlew.bat assembleRelease -PattendifyApiBaseUrl=https://your-host.example
```

Set `ATTENDIFY_API_BASE_URL` or the `attendifyApiBaseUrl` Gradle property to configure the API URL. Never embed credentials or the backend signing key in the APK.

## Persistent hosting note

Free plans change frequently. Render's free web services use ephemeral filesystems, so they are not suitable for this SQLite database or uploaded images. Google's free e2-micro has a persistent-disk allowance, but its small memory budget is not a practical target for TensorFlow/DeepFace inference.

Oracle Cloud Infrastructure Always Free Ampere A1 is the current candidate worth validating. OCI's current published Always Free allowance is 2 OCPUs and 12 GB RAM total for A1, plus 200 GB of combined boot/block-volume storage in the tenancy's home region; capacity is not guaranteed. PyPI currently lists TensorFlow 2.21.0 CPython 3.10 Linux AArch64 wheels, and the pinned NumPy, SciPy, and OpenCV versions also publish AArch64 wheels. DeepFace 0.0.100 and RetinaFace 0.0.18 publish platform-independent Python wheels; RetinaFace 0.0.16 and later announce TensorFlow 2.16+ compatibility. TensorFlow's install guidance cautions that Linux ARM64 CPU builds are third-party/AWS maintained and provided as-is. These packaging facts do not prove inference compatibility or performance on an OCI VM: install the full pinned stack and run actual FaceNet, RetinaFace, and anti-spoof inference on the target before relying on it. Free capacity, account verification, region availability, egress limits, idle-instance reclamation, and charges outside Always Free limits remain provider constraints. No cloud account, persistent volume, or public deployment has been created.

To continue, create an OCI account and an A1 VM within the Always Free allocation in the account's home region; attach and mount a persistent volume, then set `ATTENDIFY_DATABASE_PATH` and `ATTENDIFY_DATA_DIR` to paths on it. Keep the initial database path nonexistent so the app initializes a clean schema on first startup. Install the pinned requirements on the VM and verify imports plus actual local inference before exposing the API. Configure a domain and HTTPS reverse proxy, open only the necessary public ports, and set all authentication/registration secrets in the host environment. The approved remote database scope is empty; do not copy the local DB, embeddings, or images to the host.

References: [OCI Always Free resources](https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm), [OCI compute shapes](https://docs.oracle.com/en-us/iaas/Content/Compute/References/computeshapes.htm), [OCI block-volume attachment](https://docs.oracle.com/en-us/iaas/Content/Block/Tasks/attach-compute-volume-attachment.htm), [TensorFlow pip installation notes](https://www.tensorflow.org/install/pip), [TensorFlow 2.21.0 wheels](https://pypi.org/project/tensorflow/2.21.0/), [DeepFace 0.0.100](https://pypi.org/project/deepface/0.0.100/), [RetinaFace 0.0.18](https://pypi.org/project/retina-face/0.0.18/), [Certbot instructions](https://certbot.eff.org/instructions), [Render free plan filesystem limits](https://render.com/docs/free), and [Google Cloud Free Tier](https://docs.cloud.google.com/free/docs/free-cloud-features).
