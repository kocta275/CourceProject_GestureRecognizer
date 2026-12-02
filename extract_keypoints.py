import os
import json
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from tqdm import tqdm

DATASET_ROOT = "hagrid_120k"
ANN_DIR = "ann_train_val"
OUTPUT_DIR = "processed"
MODEL_PATH = "hand_landmarker.task"

GESTURES = {
    "stop":  {"folder": "train_val_stop",  "ann": "stop.json",  "class_id": 0},
    "like":  {"folder": "train_val_like",  "ann": "like.json",  "class_id": 1},
    "peace": {"folder": "train_val_peace", "ann": "peace.json", "class_id": 2},
}

NUM_LANDMARKS = 21
CROP_PADDING = 1.8

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.3
)
landmarker = vision.HandLandmarker.create_from_options(options)

def normalize_landmarks(landmarks_xyz):
    pts = landmarks_xyz.astype(np.float64).copy()
    wrist = pts[0]
    pts = pts - wrist
    scale = np.linalg.norm(pts[9])
    if scale < 1e-6:
        scale = 1.0
    pts = pts / scale

    return pts.flatten().astype(np.float32)


def extract_landmarks(image):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    result = landmarker.detect(mp_image)

    if not result.hand_landmarks:
        return None

    h, w = image.shape[:2]
    hand = result.hand_landmarks[0]
    pts = np.array([[lm.x * w, lm.y * h, lm.z * w] for lm in hand],
                   dtype=np.float64)
    return normalize_landmarks(pts)


def crop_bbox(image, bbox):
    h, w = image.shape[:2]
    x, y, bw, bh = bbox

    cx = x * w
    cy = y * h
    side = max(bw * w, bh * h) * CROP_PADDING

    x1 = max(0, int(cx - side / 2))
    y1 = max(0, int(cy - side / 2))
    x2 = min(w, int(cx + side / 2))
    y2 = min(h, int(cy + side / 2))

    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2]


def get_user_id(filename, ann):
    for key in ("user_id", "session_id", "uid"):
        if key in ann and ann[key] is not None:
            return str(ann[key])
    return f"file_{hash(filename) & 0xffffffff}"


def process_gesture(gesture_name, config):
    folder_path = os.path.join(DATASET_ROOT, config["folder"])
    ann_path = os.path.join(ANN_DIR, config["ann"])

    if not os.path.isdir(folder_path):
        print(f"  Помилка: папку не знайдено — {folder_path}")
        return [], [], [], []
    if not os.path.isfile(ann_path):
        print(f"  Помилка: Анотація не знайдена — {ann_path}")
        return [], [], [], []

    with open(ann_path, 'r') as f:
        annotations = json.load(f)

    X_list, y_list, users_list, files_list = [], [], [], []
    skipped_no_hand = 0
    skipped_no_bbox = 0
    skipped_missing_file = 0

    items = list(annotations.items())
    for filename, ann in tqdm(items, desc=f"  {gesture_name}", unit="img"):
        target_bbox = None
        for bbox, label in zip(ann["bboxes"], ann["labels"]):
            if label == gesture_name:
                target_bbox = bbox
                break

        if target_bbox is None:
            skipped_no_bbox += 1
            continue

        img_path = None
        for ext in ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'):
            candidate = os.path.join(folder_path, filename + ext)
            if os.path.isfile(candidate):
                img_path = candidate
                break

        if img_path is None:
            skipped_missing_file += 1
            continue

        image = cv2.imread(img_path)
        if image is None:
            skipped_missing_file += 1
            continue

        cropped = crop_bbox(image, target_bbox)
        if cropped is None:
            skipped_no_bbox += 1
            continue

        landmarks = extract_landmarks(cropped)
        if landmarks is None:
            skipped_no_hand += 1
            continue

        X_list.append(landmarks)
        y_list.append(config["class_id"])
        users_list.append(get_user_id(filename, ann))
        files_list.append(filename)

    total = len(X_list) + skipped_no_hand + skipped_no_bbox + skipped_missing_file
    if total > 0:
        found_pct = 100 * len(X_list) / total
        print(f"  {gesture_name}: знайдено {len(X_list)} з {total} "
              f"({found_pct:.1f}%) | "
              f"без руки={skipped_no_hand}, без bbox={skipped_no_bbox}, "
              f"немає файлу={skipped_missing_file}")
    return X_list, y_list, users_list, files_list


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_X, all_y, all_users, all_files = [], [], [], []

    for gesture_name, config in GESTURES.items():
        print(f"\nОбробка жесту: {gesture_name}")
        X_part, y_part, u_part, f_part = process_gesture(gesture_name, config)
        all_X.extend(X_part)
        all_y.extend(y_part)
        all_users.extend(u_part)
        all_files.extend(f_part)

    landmarker.close()

    X = np.array(all_X, dtype=np.float32)
    y = np.array(all_y, dtype=np.int64)
    users = np.array(all_users, dtype=object)
    files = np.array(all_files, dtype=object)

    np.save(os.path.join(OUTPUT_DIR, "X.npy"), X)
    np.save(os.path.join(OUTPUT_DIR, "y.npy"), y)
    np.save(os.path.join(OUTPUT_DIR, "users.npy"), users, allow_pickle=True)
    np.save(os.path.join(OUTPUT_DIR, "files.npy"), files, allow_pickle=True)

    print(f"\nГотово. Всього прикладів: {len(X)}")
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    print(f"users: {users.shape}, files: {files.shape}")
    print(f"Розподіл класів (0=stop, 1=like, 2=peace): {np.bincount(y)}")
    print(f"Унікальних користувачів: {len(np.unique(users))}")


if __name__ == "__main__":
    main()