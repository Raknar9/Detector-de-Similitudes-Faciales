import cv2
import numpy as np
from deepface import DeepFace

def load_image(file):
    file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    return img

def extract_embedding(img):
    result = DeepFace.represent(
        img_path=img,
        model_name="Facenet",
        detector_backend="opencv",
        enforce_detection=True
    )
    return np.array(result[0]["embedding"])

def cosine_similarity(v1, v2):
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
