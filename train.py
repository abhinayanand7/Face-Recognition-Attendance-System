# train.py
import os
import cv2
import numpy as np
import pickle

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
image_dir = os.path.join(BASE_DIR, "Training_images")
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)

# LBPH recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

current_id = 0
label_ids = {}
y_labels = []
x_train = []

# Walk through folder structure
for root, dirs, files in os.walk(image_dir):
    for file in files:
        if file.lower().endswith(("png", "jpg", "jpeg")):
            path = os.path.join(root, file)
            label = os.path.basename(root).replace(" ", "_")  # folder name is label
            if label not in label_ids:
                label_ids[label] = current_id
                current_id += 1
            id_ = label_ids[label]

            # Read image, convert to grayscale
            img = cv2.imread(path)
            if img is None:
                print("Warning: couldn't read", path)
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

            for (x, y, w, h) in faces:
                roi = gray[y:y+h, x:x+w]
                roi_resized = cv2.resize(roi, (200, 200))
                x_train.append(roi_resized)
                y_labels.append(id_)

# Check we have data
if not x_train:
    print("No training images found. Put images in Training_images/<name>/*.jpg")
    raise SystemExit

# Train recognizer
recognizer.train(x_train, np.array(y_labels))

# Save model and labels
model_path = os.path.join(BASE_DIR, "trainer.yml")
labels_path = os.path.join(BASE_DIR, "labels.pickle")
recognizer.save(model_path)
with open(labels_path, "wb") as f:
    pickle.dump(label_ids, f)

print("Training completed.")
print(f"Model saved to: {model_path}")
print(f"Labels saved to: {labels_path}")
print("Label mapping:", label_ids)
