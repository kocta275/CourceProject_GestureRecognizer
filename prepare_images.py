# prepare_images.py
# Готує processed/X_img.npy, processed/y_img.npy, processed/img_indices.npy
# img_indices.npy — індекси тих самих прикладів у processed/X.npy

import os, json
import numpy as np
import cv2
from tqdm import tqdm

DATASET_ROOT = "hagrid_120k"
ANN_DIR = "ann_train_val"
OUTPUT_DIR = "processed"
IMG_SIZE = 64
CROP_PADDING = 1.8

GESTURES = {
    "stop":  {"folder": "train_val_stop",  "ann": "stop.json",  "class_id": 0},
    "like":  {"folder": "train_val_like",  "ann": "like.json",  "class_id": 1},
    "peace": {"folder": "train_val_peace", "ann": "peace.json", "class_id": 2},
}


def crop_bbox(image, bbox):
    h, w = image.shape[:2]
    x, y, bw, bh = bbox
    cx, cy = x * w, y * h
    side = max(bw * w, bh * h) * CROP_PADDING
    x1 = max(0, int(cx - side / 2))
    y1 = max(0, int(cy - side / 2))
    x2 = min(w, int(cx + side / 2))
    y2 = min(h, int(cy + side / 2))
    if x2 <= x1 or y2 <= y1:
        return None
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    crop = cv2.resize(crop, (IMG_SIZE, IMG_SIZE))
    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return crop


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    files_path = os.path.join(OUTPUT_DIR, "files.npy")
    y_landmarks = np.load(os.path.join(OUTPUT_DIR, "y.npy"))

    if os.path.isfile(files_path):
        files = np.load(files_path, allow_pickle=True)
        print(f"Використовуємо files.npy: {len(files)} прикладів")
    else:
        print("[!] files.npy немає — обхід за анотаціями")
        files = None

    X_img, y_img, img_indices = [], [], []

    if files is not None:
        folder_by_gesture = {g: cfg["folder"] for g, cfg in GESTURES.items()}
        ann_by_gesture = {g: cfg["ann"] for g, cfg in GESTURES.items()}
        cls_by_gesture = {g: cfg["class_id"] for g, cfg in GESTURES.items()}

        anns_all = {}
        for g, ann_file in ann_by_gesture.items():
            with open(os.path.join(ANN_DIR, ann_file)) as f:
                anns_all[g] = json.load(f)

        idx = {}
        for g in GESTURES:
            for fname, ann in anns_all[g].items():
                bbox = next((b for b, l in zip(ann["bboxes"], ann["labels"])
                             if l == g), None)
                if bbox is not None:
                    idx[fname] = (g, bbox)

        for i, fname in enumerate(tqdm(files, desc="images", unit="img")):
            if fname not in idx:
                continue
            g, bbox = idx[fname]
            folder = folder_by_gesture[g]
            path = None
            for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
                cand = os.path.join(DATASET_ROOT, folder, fname + ext)
                if os.path.isfile(cand):
                    path = cand; break
            if path is None:
                continue
            img = cv2.imread(path)
            if img is None:
                continue
            crop = crop_bbox(img, bbox)
            if crop is None:
                continue
            X_img.append(crop)
            y_img.append(cls_by_gesture[g])
            img_indices.append(i)

    X_img = np.array(X_img, dtype=np.float32)
    y_img = np.array(y_img, dtype=np.int64)
    img_indices = np.array(img_indices, dtype=np.int64)

    np.save(os.path.join(OUTPUT_DIR, "X_img.npy"), X_img)
    np.save(os.path.join(OUTPUT_DIR, "y_img.npy"), y_img)
    np.save(os.path.join(OUTPUT_DIR, "img_indices.npy"), img_indices)

    print(f"\nГотово: {len(X_img)} зображень")
    print(f"Розподіл класів: {np.bincount(y_img)}")


if __name__ == "__main__":
    main()