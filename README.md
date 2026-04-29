# Smart Face Attendance

A Streamlit-based smart attendance system that uses face recognition to register students and mark attendance through a live webcam feed.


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







