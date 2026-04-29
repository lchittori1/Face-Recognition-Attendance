# Smart Face Attendance

A Streamlit-based smart attendance system that uses face recognition to register students and mark attendance through a live webcam feed.

## Features

- Register students by uploading a face image (`.jpg`, `.jpeg`, `.png`)
- Live webcam-based face recognition
- Automatic attendance logging to `attendance.csv`
- Duplicate prevention in the same session
- Download attendance log as CSV
- Clean UI with dashboard cards and fast cached known-face loading

## Tech Stack

- Python
- Streamlit
- OpenCV
- face-recognition
- dlib-bin
- NumPy
- Pandas

## Project Structure

```text
smart_face_attendance/
├── app.py
├── requirements.txt
├── attendance.csv
└── known_faces/
```

## Setup (Windows)

### 1) Create and activate virtual environment

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 2) Install dependencies

Install listed dependencies first:

```powershell
pip install -r requirements.txt
```

Then install `face-recognition` separately (important for Windows + Python 3.12):

```powershell
pip install --no-deps face-recognition==1.3.0
```

## Run the App

```powershell
streamlit run app.py
```

The app will open in your browser automatically.

## How to Use

1. Enter student name in the sidebar.
2. Upload one clear face image for that student.
3. Click **Register**.
4. Click **Start Live Attendance**.
5. Attendance entries appear in the log table.
6. Click **Download CSV** to export records.

## Notes

- Store student images in `known_faces/`.
- `attendance.csv` is created automatically if missing.
- Best recognition quality comes from well-lit, front-facing images.

## Troubleshooting

- **Webcam not opening**: close other apps using camera and restart Streamlit.
- **No face detected**: use a clearer image with good lighting.
- **Multiple faces detected**: upload an image with exactly one person.
- **Install issues**: verify Python version and run commands inside the virtual environment.

## License

This project is open source. You can add your preferred license (for example, MIT) before publishing.
