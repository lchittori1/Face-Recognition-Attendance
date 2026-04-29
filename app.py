import re
from datetime import datetime
from pathlib import Path

import cv2
import face_recognition
import numpy as np
import pandas as pd
import streamlit as st


KNOWN_FACES_DIR = Path("known_faces")
ATTENDANCE_CSV = Path("attendance.csv")

# Lower tolerance is stricter (fewer false matches); 0.5 is a balanced default.
RECOGNITION_TOLERANCE = 0.5


def apply_custom_styles() -> None:
    """Apply lightweight UI theme tweaks for a cleaner look."""
    st.markdown(
        """
        <style>
            .hero {
                padding: 1rem 1.25rem;
                border-radius: 12px;
                background: linear-gradient(135deg, #1f2937, #2563eb);
                color: #ffffff;
                margin-bottom: 1rem;
            }
            .metric-card {
                padding: 0.9rem 1rem;
                border: 1px solid rgba(37,99,235,0.2);
                border-radius: 10px;
                background: rgba(37,99,235,0.06);
            }
            .metric-card h4 {
                margin: 0;
                font-size: 0.9rem;
                opacity: 0.9;
            }
            .metric-card p {
                margin: 0.3rem 0 0;
                font-size: 1.3rem;
                font-weight: 700;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def ensure_paths() -> None:
    """Create required folder/file structure if missing."""
    KNOWN_FACES_DIR.mkdir(parents=True, exist_ok=True)
    if not ATTENDANCE_CSV.exists():
        pd.DataFrame(columns=["Name", "Date", "Time"]).to_csv(ATTENDANCE_CSV, index=False)


def sanitize_filename(name: str) -> str:
    """Return filesystem-safe text."""
    clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip())
    return clean.strip("_") or "student"


def register_face(student_name: str, uploaded_file) -> tuple[bool, str]:
    """Validate uploaded face image, encode once, and save to known_faces."""
    if not student_name.strip():
        return False, "Please enter a valid student name."
    if uploaded_file is None:
        return False, "Please upload a JPG or PNG image."

    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    bgr_image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if bgr_image is None:
        return False, "Could not read image. Please upload a valid file."

    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    encodings = face_recognition.face_encodings(rgb_image)

    if len(encodings) == 0:
        return False, "No face detected in the uploaded image."
    if len(encodings) > 1:
        return False, "Multiple faces detected. Upload an image with exactly one face."

    ext = Path(uploaded_file.name).suffix.lower()
    if ext not in [".jpg", ".jpeg", ".png"]:
        ext = ".jpg"

    filename = f"{sanitize_filename(student_name)}{ext}"
    save_path = KNOWN_FACES_DIR / filename
    cv2.imwrite(str(save_path), bgr_image)
    return True, f"Registered {student_name} successfully."


def load_known_faces() -> tuple[list[np.ndarray], list[str]]:
    """Read known face images and convert to encodings."""
    known_encodings: list[np.ndarray] = []
    known_names: list[str] = []

    for image_path in KNOWN_FACES_DIR.glob("*"):
        if image_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue
        image = face_recognition.load_image_file(image_path)
        encodings = face_recognition.face_encodings(image)
        if not encodings:
            continue
        known_encodings.append(encodings[0])
        known_names.append(image_path.stem.replace("_", " "))

    return known_encodings, known_names


@st.cache_data(show_spinner=False)
def load_known_faces_cached(face_files_signature: tuple[str, ...]) -> tuple[list[np.ndarray], list[str]]:
    """Cache face encodings until registered files change."""
    # Signature argument is used to invalidate cache when files are updated.
    _ = face_files_signature
    return load_known_faces()


def known_faces_signature() -> tuple[str, ...]:
    """Return a stable signature for known face files."""
    entries: list[str] = []
    for image_path in KNOWN_FACES_DIR.glob("*"):
        if image_path.suffix.lower() in [".jpg", ".jpeg", ".png"] and image_path.exists():
            stat = image_path.stat()
            entries.append(f"{image_path.name}:{int(stat.st_mtime_ns)}:{stat.st_size}")
    return tuple(sorted(entries))


def mark_attendance(name: str) -> None:
    """Log attendance only once per session per person."""
    if name == "Unknown":
        return

    if name in st.session_state.marked_names:
        return

    now = datetime.now()
    new_entry = pd.DataFrame(
        [{"Name": name, "Date": now.strftime("%Y-%m-%d"), "Time": now.strftime("%H:%M:%S")}]
    )
    new_entry.to_csv(ATTENDANCE_CSV, mode="a", header=False, index=False)
    st.session_state.marked_names.add(name)


def read_attendance() -> pd.DataFrame:
    """Return attendance records from CSV."""
    return pd.read_csv(ATTENDANCE_CSV)


def run_camera_feed(known_encodings: list[np.ndarray], known_names: list[str]) -> None:
    """Run live webcam feed with recognition boxes."""
    frame_placeholder = st.empty()
    status_placeholder = st.empty()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("Could not access webcam.")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    process_this_frame = True
    face_locations = []
    face_names = []

    try:
        for _ in range(300):
            ret, frame = cap.read()
            if not ret:
                status_placeholder.warning("Unable to read frame from webcam.")
                break

            if process_this_frame:
                small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
                rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

                face_locations = face_recognition.face_locations(rgb_small_frame)
                face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

                face_names = []
                for face_encoding in face_encodings:
                    name = "Unknown"
                    if known_encodings:
                        distances = face_recognition.face_distance(known_encodings, face_encoding)
                        best_idx = int(np.argmin(distances))
                        if distances[best_idx] <= RECOGNITION_TOLERANCE:
                            name = known_names[best_idx]
                            mark_attendance(name)
                    face_names.append(name)

            process_this_frame = not process_this_frame

            for (top, right, bottom, left), name in zip(face_locations, face_names):
                top *= 4
                right *= 4
                bottom *= 4
                left *= 4

                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
                cv2.putText(
                    frame,
                    name,
                    (left + 6, bottom - 8),
                    cv2.FONT_HERSHEY_DUPLEX,
                    0.8,
                    (255, 255, 255),
                    1,
                )

            frame_placeholder.image(frame, channels="BGR", use_container_width=True)

    finally:
        cap.release()
        status_placeholder.info("Camera loop ended. Click 'Start Live Attendance' to run again.")


def main() -> None:
    st.set_page_config(page_title="Smart Face Recognition Attendance System", layout="wide")
    apply_custom_styles()
    st.markdown(
        """
        <div class="hero">
            <h2 style="margin:0;">Smart Face Recognition Attendance</h2>
            <p style="margin:0.35rem 0 0; opacity:0.95;">
                Register faces in the sidebar and start live attendance with one click.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ensure_paths()

    if "marked_names" not in st.session_state:
        st.session_state.marked_names = set()

    with st.sidebar:
        st.header("Student Registration")
        student_name = st.text_input("Student Name")
        uploaded_file = st.file_uploader("Upload Face Image", type=["jpg", "jpeg", "png"])

        if st.button("Register", use_container_width=True):
            success, message = register_face(student_name, uploaded_file)
            if success:
                st.success(message)
            else:
                st.error(message)

        st.markdown("---")
        st.write("Registered images are stored in `known_faces/`.")

    known_encodings, known_names = load_known_faces_cached(known_faces_signature())
    attendance_df = read_attendance()

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f"""
            <div class="metric-card">
                <h4>Registered Students</h4>
                <p>{len(known_names)}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class="metric-card">
                <h4>Total Attendance Records</h4>
                <p>{len(attendance_df)}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Live Attendance")

    if st.button("Start Live Attendance", type="primary"):
        run_camera_feed(known_encodings, known_names)

    st.markdown("---")
    st.subheader("Attendance Log")
    st.dataframe(attendance_df, use_container_width=True)
    st.download_button(
        label="Download CSV",
        data=attendance_df.to_csv(index=False).encode("utf-8"),
        file_name="attendance.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
