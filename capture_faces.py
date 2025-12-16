# capture_faces.py
import cv2
import os

# ==== USER SETTINGS ====
person_name = "Amit"   # <-- CHANGE YOUR NAME HERE
num_images = 50           # number of images to capture
# ========================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
save_path = os.path.join(BASE_DIR, "Training_images", person_name)

# Create folder if not exists
os.makedirs(save_path, exist_ok=True)

# Load face detector
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Camera not accessible. Allow camera permissions on macOS.")

count = 0
print(f"Starting face capture for '{person_name}'. Look at the camera...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

    for (x, y, w, h) in faces:
        roi = gray[y:y+h, x:x+w]

        # Resize & normalize
        roi = cv2.resize(roi, (200, 200))
        roi = cv2.equalizeHist(roi)

        count += 1
        file_path = os.path.join(save_path, f"{person_name}_{count}.jpg")
        cv2.imwrite(file_path, roi)

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f"Saved: {count}/{num_images}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("Capturing Faces", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    if count >= num_images:
        break

cap.release()
cv2.destroyAllWindows()

print(f"Finished! {count} images saved to: {save_path}")
print("Now run: python3 train.py")
