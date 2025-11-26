# enroll_faces.py

import os
import cv2
import torch
import pickle
import numpy as np
from pathlib import Path
from facenet_pytorch import MTCNN, InceptionResnetV1
from utils.face_utils import get_face_embedding, save_embedding

# Device setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load models
mtcnn = MTCNN(image_size=160, margin=20, keep_all=False, device=device)
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

# 📍 Choose Camera
source = input("Enter 'laptop' for webcam or full IP camera URL: ")
cap = cv2.VideoCapture(0 if source.lower() == 'laptop' else source)

# 📍 Enter person’s name
name = input("Enter name to enroll: ").strip()
save_dir = Path(f"captured_faces/{name}")
save_dir.mkdir(parents=True, exist_ok=True)

# 📍 Capture N face images
NUM_SAMPLES = 5
embeddings = []

print(f"\n[INFO] Starting face capture for '{name}'... Press 's' to save a sample, 'q' to quit.\n")
count = 0

while count < NUM_SAMPLES:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face = mtcnn(img)

    if face is not None:
        # Show preview box
        preview = frame.copy()
        cv2.putText(preview, f"Press 's' to save sample {count+1}/{NUM_SAMPLES}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Face Enrollment", preview)

        key = cv2.waitKey(1)
        if key == ord('s'):
            # Save cropped face image
            face_bgr = cv2.cvtColor(face.permute(1, 2, 0).int().numpy(), cv2.COLOR_RGB2BGR)
            save_path = save_dir / f"{count+1}.jpg"
            cv2.imwrite(str(save_path), face_bgr)

            # Get embedding
            emb = get_face_embedding(face.unsqueeze(0).to(device), resnet)
            embeddings.append(emb)
            count += 1
        elif key == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

# 📍 Save averaged embedding to DB
if embeddings:
    mean_embedding = torch.stack(embeddings).mean(dim=0)
    save_embedding(name, mean_embedding)
    print(f"[SUCCESS] '{name}' enrolled with {count} samples.")
else:
    print("[ERROR] No embeddings captured.")
