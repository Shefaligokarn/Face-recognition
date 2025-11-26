# smart_enroll_faces_multi.py

import os
import cv2
import torch
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
from time import sleep
from facenet_pytorch import MTCNN, InceptionResnetV1
from scipy.spatial.distance import euclidean

# ----------- CONFIG -----------
DB_PATH = "face_db.pkl"
META_CSV = "face_metadata.csv"
CAPTURE_COUNT = 5
THRESHOLD = 0.8

# ----------- SETUP DEVICE + MODELS -----------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
mtcnn = MTCNN(keep_all=False, device=device)
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

# ----------- LOAD EXISTING DATABASE -----------
if os.path.exists(DB_PATH):
    with open(DB_PATH, "rb") as f:
        face_db = pickle.load(f)
else:
    face_db = {}

if os.path.exists(META_CSV):
    metadata = pd.read_csv(META_CSV)
else:
    metadata = pd.DataFrame(columns=["name", "timestamp", "image_path", "camera_source"])

Path("captured_faces/").mkdir(exist_ok=True)

# ----------- SELECT CAMERA SOURCE -----------
print("Camera source options:")
print("1. Laptop Webcam")
print("2. IP Camera (provide full stream URL)")
source_choice = input("Select camera source (1 or 2): ").strip()

if source_choice == '1':
    cap = cv2.VideoCapture(0)
    source_type = 'webcam'
elif source_choice == '2':
    ip_url = input("Enter full IP camera stream URL: ").strip()
    cap = cv2.VideoCapture(ip_url)
    source_type = ip_url
else:
    print("Invalid choice. Exiting.")
    exit()

# ----------- GET NAME FIRST -----------
person_name = input("\n Enter the name of the person to enroll: ").strip()
timestamp_base = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
img_folder = Path(f"captured_faces/{person_name}")
img_folder.mkdir(parents=True, exist_ok=True)

print(f"\n Capturing {CAPTURE_COUNT} clear face shots for: {person_name}")
sleep(1)

captured_embeddings = []
img_counter = 0

# ----------- CAPTURE LOOP -----------
while img_counter < CAPTURE_COUNT:
    ret, frame = cap.read()
    if not ret:
        print("Frame read failed. Skipping.")
        continue

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face = mtcnn(img_rgb)

    if face is not None:
        face = face.unsqueeze(0).to(device)
        with torch.no_grad():
            embedding = resnet(face).squeeze(0).cpu()

        # Save face image
        face_np = face.squeeze(0).permute(1, 2, 0).mul(255).byte().numpy()
        img_path = img_folder / f"{timestamp_base}_{img_counter + 1}.jpg"
        cv2.imwrite(str(img_path), cv2.cvtColor(face_np, cv2.COLOR_RGB2BGR))

        # Add to DB prep
        captured_embeddings.append(embedding)
        metadata = pd.concat([metadata, pd.DataFrame([{
            "name": person_name,
            "timestamp": timestamp_base,
            "image_path": str(img_path),
            "camera_source": source_type
        }])], ignore_index=True)

        img_counter += 1
        print(f" Captured {img_counter}/{CAPTURE_COUNT}")
        sleep(1.5)  # pause between captures for variety

    # Show frame
    cv2.putText(frame, f"Capturing: {img_counter}/{CAPTURE_COUNT}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 200), 2)
    cv2.imshow("Face Enrollment", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Interrupted by user.")
        break

# ----------- SAVE TO DATABASE -----------
if captured_embeddings:
    final_embedding = torch.stack(captured_embeddings).mean(0)
    face_db[person_name] = final_embedding.numpy()

    with open(DB_PATH, "wb") as f:
        pickle.dump(face_db, f)
    metadata.to_csv(META_CSV, index=False)
    print(f"\n{person_name} enrolled successfully with {CAPTURE_COUNT} captures.")

cap.release()
cv2.destroyAllWindows()
