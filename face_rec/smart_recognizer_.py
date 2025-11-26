import os
import cv2
import torch
import pickle
import time
import numpy as np
import pyttsx3
from facenet_pytorch import MTCNN, InceptionResnetV1
from scipy.spatial.distance import euclidean

# ---------------- CONFIG ----------------
DB_PATH = "face_db.pkl"
THRESHOLD = 0.8
REPEAT_DELAY = 5  # seconds before repeating name again

# ---------------- DEVICE + MODELS ----------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
mtcnn = MTCNN(keep_all=True, device=device)
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

# ---------------- LOAD DATABASE ----------------
with open(DB_PATH, "rb") as f:
    face_db = pickle.load(f)

db_names = list(face_db.keys())
db_embeddings = [torch.tensor(embed) for embed in face_db.values()]

# ---------------- TEXT TO SPEECH ----------------
engine = pyttsx3.init()
spoken_log = {}  # name: last_spoken_time

# ---------------- START VIDEO ----------------
cap = cv2.VideoCapture(0)  # or IP cam URL
cv2.namedWindow("Face Recognizer", cv2.WINDOW_NORMAL)
print("[INFO] Recognition started. Press 'q' or 'Esc' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Failed to read frame.")
        break

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    boxes, _ = mtcnn.detect(img_rgb)

    if boxes is not None:
        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            face_crop = frame[y1:y2, x1:x2]

            if face_crop.size == 0:
                continue

            face_resized = cv2.resize(face_crop, (160, 160))
            face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
            face_tensor = torch.tensor(face_rgb).permute(2, 0, 1).float().unsqueeze(0) / 255.0
            face_tensor = face_tensor.to(device)

            with torch.no_grad():
                embedding = resnet(face_tensor).squeeze(0).cpu()

            label = "Unknown"
            min_dist = float('inf')
            match_name = None

            for name, known in zip(db_names, db_embeddings):
                dist = euclidean(embedding.numpy(), known.numpy())
                if dist < min_dist and dist < THRESHOLD:
                    min_dist = dist
                    match_name = name

            if match_name:
                label = match_name
                last_spoken = spoken_log.get(label, 0)
                if time.time() - last_spoken > REPEAT_DELAY:
                    engine.say(f"Welcome {label}")
                    engine.runAndWait()
                    spoken_log[label] = time.time()

            # Display on frame
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y2 + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("Face Recognizer", frame)

    key = cv2.waitKey(10)
    if key == ord('q') or key == 27:
        print("[INFO] Quit key pressed. Exiting.")
        break

cap.release()
cv2.destroyAllWindows()
