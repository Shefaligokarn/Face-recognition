# utils/face_utils.py

import os
import pickle

DB_PATH = "face_db.pkl"

def get_face_embedding(face_tensor, model):
    """Returns 512D embedding from a face tensor"""
    with torch.no_grad():
        embedding = model(face_tensor)
    return embedding.squeeze(0).cpu()

def save_embedding(name, embedding):
    """Save name + embedding to DB"""
    if os.path.exists(DB_PATH):
        with open(DB_PATH, "rb") as f:
            db = pickle.load(f)
    else:
        db = {}

    db[name] = embedding.numpy()

    with open(DB_PATH, "wb") as f:
        pickle.dump(db, f)
