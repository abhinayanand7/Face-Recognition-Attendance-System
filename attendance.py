# attendance.py
import cv2
import os
import pickle
import pandas as pd
import subprocess
import time
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)

model_path = os.path.join(BASE_DIR, "trainer.yml")
labels_path = os.path.join(BASE_DIR, "labels.pickle")
attendance_file = os.path.join(BASE_DIR, "Attendance.csv")

# Load recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

if not os.path.exists(model_path) or not os.path.exists(labels_path):
    raise SystemExit("Please run train.py first to create trainer.yml and labels.pickle")

recognizer.read(model_path)

with open(labels_path, "rb") as f:
    label_ids = pickle.load(f)

# id -> name
id_to_name = {v: k for k, v in label_ids.items()}

# Create CSV if not exist
if not os.path.exists(attendance_file):
    df = pd.DataFrame(columns=["Name", "Time", "Date"])
    df.to_csv(attendance_file, index=False)

# 10-second interval control
_last_attendance_time = {}  # name -> timestamp
ATTENDANCE_INTERVAL = 10    # seconds

def _speak_mac(text):
    """Speak text using macOS 'say' command."""
    try:
        subprocess.Popen(["say", text])
    except:
        pass

# SAVE ATTENDANCE EVERY 10 SECONDS
def mark_attendance(name):
    now_ts = time.time()
    last_ts = _last_attendance_time.get(name, 0)

    if now_ts - last_ts >= ATTENDANCE_INTERVAL:  # check 10-second gap
        now = datetime.now()
        time_str = now.strftime("%H:%M:%S")
        date_str = now.strftime("%d/%m/%Y")

        df = pd.read_csv(attendance_file)

        new_row = {"Name": name, "Time": time_str, "Date": date_str}
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df.to_csv(attendance_file, index=False)

        print(f"Attendance saved: {name} at {time_str} on {date_str}")

        # Update last saved timestamp
        _last_attendance_time[name] = now_ts

        # Speak confirmation
        _speak_mac(f"Attendance saved for {name}")

# Start webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Could not open webcam. Enable camera access in macOS settings.")

print("Starting attendance. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]

        try:
            roi_resized = cv2.resize(roi_gray, (200, 200))
            roi_resized = cv2.equalizeHist(roi_resized)
        except:
            continue

        id_, conf = recognizer.predict(roi_resized)
        threshold = 95  # flexible threshold for real-time

        if conf < threshold:
            name = id_to_name.get(id_, "Unknown").replace("_", " ")
            mark_attendance(name)
            label_text = f"{name} ({int(conf)})"
        else:
            label_text = f"Unknown ({int(conf)})"

        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, label_text, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("Attendance", frame)
    key = cv2.waitKey(1)

    if key & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
