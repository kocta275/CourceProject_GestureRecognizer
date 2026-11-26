# compare_mlp_cnn.py
# Класичне порівняння: MLP на landmarks vs CNN на зображеннях
# Результат: compare_results.json, fig_compare.png

import os, json, time
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
CLASS_NAMES = ["stop", "like", "peace"]

# ---------- завантаження landmarks ----------
X = np.load("processed/X.npy").astype(np.float32)
y_raw = np.load("processed/y.npy")
y = keras.utils.to_categorical(y_raw, 3)

X_tr, X_val, y_tr, y_val, yr_tr, yr_val = train_test_split(
    X, y, y_raw, test_size=0.2, random_state=SEED, stratify=y_raw)

# ---------- завантаження зображень ----------
def load_images(root="hagrid_120k", ann_dir="ann_train_val",
                img_size=64, max_per_class=1500):
    import cv2
    gestures = {
        "stop":  ("train_val_stop",  "stop.json"),
        "like":  ("train_val_like",  "like.json"),
        "peace": ("train_val_peace", "peace.json"),
    }
    X_img, y_img = [], []
    for cls_id, (name, (folder, ann_file)) in enumerate(gestures.items()):
        folder_path = os.path.join(root, folder)
        ann_path = os.path.join(ann_dir, ann_file)
        if not (os.path.isdir(folder_path) and os.path.isfile(ann_path)):
            print(f"  [!] пропущено {name}: немає {folder_path} або {ann_path}")
            continue
        with open(ann_path) as f:
            anns = json.load(f)
        n = 0
        for fname, ann in anns.items():
            if n >= max_per_class:
                break
            bbox = next((b for b, l in zip(ann["bboxes"], ann["labels"])
                         if l == name), None)
            if bbox is None:
                continue
            path = None
            for ext in (".jpg", ".jpeg", ".png"):
                cand = os.path.join(folder_path, fname + ext)
                if os.path.isfile(cand):
                    path = cand; break
            if path is None:
                continue
            img = cv2.imread(path)
            if img is None:
                continue
            h, w = img.shape[:2]
            x, y_, bw, bh = bbox
            cx, cy = x * w, y_ * h
            side = max(bw * w, bh * h) * 1.8
            x1 = max(0, int(cx - side / 2)); y1 = max(0, int(cy - side / 2))
            x2 = min(w, int(cx + side / 2)); y2 = min(h, int(cy + side / 2))
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            crop = cv2.resize(crop, (img_size, img_size))
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            X_img.append(crop); y_img.append(cls_id)
            n += 1
        print(f"  {name}: {n} зображень")
    return np.array(X_img, np.float32), np.array(y_img, np.int64)


print("\nЗавантаження зображень для CNN…")
X_img, y_img = load_images()
if len(X_img) == 0:
    raise SystemExit("Не вдалося завантажити зображення — перевірте шляхи.")
y_img_oh = keras.utils.to_categorical(y_img, 3)
Xi_tr, Xi_val, yi_tr, yi_val, yir_tr, yir_val = train_test_split(
    X_img, y_img_oh, y_img, test_size=0.2, random_state=SEED, stratify=y_img)

# ---------- MLP на landmarks ----------
def build_mlp():
    reg = keras.regularizers.l2(1e-4)
    return keras.Sequential([
        keras.layers.Input((63,)),
        keras.layers.Dense(128, kernel_regularizer=reg),
        keras.layers.BatchNormalization(), keras.layers.Activation("relu"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64, kernel_regularizer=reg),
        keras.layers.BatchNormalization(), keras.layers.Activation("relu"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(3, activation="softmax"),
    ])

# ---------- CNN на зображеннях ----------
def build_cnn(size=64):
    return keras.Sequential([
        keras.layers.Input((size, size, 3)),
        keras.layers.Conv2D(16, 3, padding="same", activation="relu"),
        keras.layers.MaxPooling2D(),
        keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        keras.layers.MaxPooling2D(),
        keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
        keras.layers.MaxPooling2D(),
        keras.layers.Flatten(),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(3, activation="softmax"),
    ])

def train_and_measure(name, model, Xtr, ytr, Xval, yval, epochs=30):
    model.compile(optimizer="adam",
                  loss="categorical_crossentropy", metrics=["accuracy"])
    t0 = time.time()
    hist = model.fit(Xtr, ytr, validation_data=(Xval, yval),
                     epochs=epochs, batch_size=64, verbose=0,
                     callbacks=[keras.callbacks.EarlyStopping(
                         monitor="val_loss", patience=8,
                         restore_best_weights=True)])
    train_s = time.time() - t0
    val_acc = float(max(hist.history["val_accuracy"]))

    # Час інференсу на одне зображення (batch=1)
    sample = Xval[:1]
    model.predict(sample, verbose=0)  # прогрів
    t0 = time.time()
    for _ in range(100):
        model.predict(sample, verbose=0)
    infer_ms = (time.time() - t0) / 100 * 1000

    # Розмір моделі
    p = f"{name}.keras"
    model.save(p)
    size_kb = os.path.getsize(p) / 1024

    print(f"  {name}: acc={val_acc*100:.2f}%  "
          f"train={train_s:.1f}s  infer={infer_ms:.2f}ms  "
          f"size={size_kb:.1f}KB")
    return {
        "name": name, "val_acc": val_acc,
        "train_seconds": round(train_s, 1),
        "infer_ms": round(infer_ms, 2),
        "size_kb": round(size_kb, 1),
        "history": {k: [float(v) for v in vals]
                    for k, vals in hist.history.items()},
    }

print("\nНавчання MLP на landmarks…")
mlp = train_and_measure("MLP (landmarks)", build_mlp(),
                        X_tr, y_tr, X_val, y_val, epochs=40)

print("\nНавчання CNN на зображеннях…")
cnn = train_and_measure("CNN (64×64)", build_cnn(),
                        Xi_tr, yi_tr, Xi_val, yi_val, epochs=15)

# ---------- графік ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].plot(mlp["history"]["val_accuracy"], label="MLP (landmarks)")
axes[0].plot(cnn["history"]["val_accuracy"], label="CNN (64×64)")
axes[0].set_xlabel("Епоха"); axes[0].set_ylabel("Валідаційна точність")
axes[0].grid(alpha=0.3); axes[0].legend()

axes[1].bar(["MLP", "CNN"],
            [mlp["val_acc"]*100, cnn["val_acc"]*100])
axes[1].set_ylabel("Точність, %")
axes[1].set_ylim(0, 105)
for i, v in enumerate([mlp["val_acc"]*100, cnn["val_acc"]*100]):
    axes[1].text(i, v + 1, f"{v:.2f}%", ha="center")

plt.tight_layout()
plt.savefig("fig_compare.png", dpi=150)

# ---------- звіт ----------
report = {"mlp": {k: v for k, v in mlp.items() if k != "history"},
          "cnn": {k: v for k, v in cnn.items() if k != "history"}}
with open("compare_results.json", "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print("\nЗбережено: compare_results.json, fig_compare.png")