# Порівняння MLP на landmarks і CNN на зображеннях + оцінка агрегації по N кадрах.
# Передумови:
#   - processed/X.npy, y.npy, users.npy, files.npy  (extract_keypoints.py)
#   - processed/X_img.npy, y_img.npy, img_indices.npy (prepare_images.py)
#   - assets/hand_landmarker.task, assets/gesture_mlp.tflite
#   - test_sequences/<stop|like|peace>/*.jpg  (для агрегації)
# Результати: compare_results.json, fig_compare.png, fig_N.png

import os
import json
import time
import glob
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
from train_mlp import augment_batch

SEED = 42
rng = np.random.default_rng(SEED)
CLASS_NAMES = ["stop", "like", "peace"]


def load_all():
    X = np.load("processed/X.npy").astype(np.float32)
    y = np.load("processed/y.npy").astype(np.int64)
    users = np.load("processed/users.npy", allow_pickle=True)

    if not os.path.isfile("processed/X_img.npy"):
        raise FileNotFoundError(
            "Немає processed/X_img.npy")
    if not os.path.isfile("processed/img_indices.npy"):
        raise FileNotFoundError(
            "Немає processed/img_indices.npy. ")

    X_img = np.load("processed/X_img.npy").astype(np.float32)
    y_img = np.load("processed/y_img.npy").astype(np.int64)
    img_idx = np.load("processed/img_indices.npy").astype(np.int64)

    print(f"Landmarks: {X.shape}, зображення: {X_img.shape}")
    print(f"img_indices: {len(img_idx)} (перші 3: {img_idx[:3]}, "
          f"останні 3: {img_idx[-3:]})")
    return X, y, users, X_img, y_img, img_idx


def sync_mlp_to_cnn(X, y, users, img_idx):
    X_sync = X[img_idx]
    y_sync = y[img_idx]
    users_sync = users[img_idx]
    print(f"Синхронізовано MLP: {len(X_sync)} прикладів")
    print(f"Розподіл класів MLP: {np.bincount(y_sync)}")
    return X_sync, y_sync, users_sync


def split_indices(n, users, test_size=0.3, val_ratio=0.5, seed=SEED):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size,
                            random_state=seed)
    tr_idx, tmp_idx = next(gss.split(np.zeros(n), np.zeros(n), groups=users))

    tmp_users = users[tmp_idx]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=val_ratio,
                             random_state=seed + 1)
    val_rel, test_rel = next(gss2.split(
        np.zeros(len(tmp_idx)), np.zeros(len(tmp_idx)), groups=tmp_users))

    val_idx = tmp_idx[val_rel]
    test_idx = tmp_idx[test_rel]
    return tr_idx, val_idx, test_idx


def augment_landmarks_one(x, rng):
    return augment_batch(x[None, :], rng)[0]


def augment_images_one(x, rng):
    out = x.copy()
    if rng.random() < 0.5:
        out = out[:, ::-1, :]
    dx = int(rng.integers(-4, 5))
    dy = int(rng.integers(-4, 5))
    out = np.roll(out, (dy, dx), axis=(0, 1))
    out += rng.normal(0, 0.02, out.shape).astype(np.float32)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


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


def train_model(name, model, X_tr, y_tr, X_val, y_val,
                augment_fn, feature_shape, epochs=50):
    y_tr_oh = keras.utils.to_categorical(y_tr, 3)
    y_val_oh = keras.utils.to_categorical(y_val, 3)

    classes = np.unique(y_tr)
    w = compute_class_weight("balanced", classes=classes, y=y_tr)
    cw = {int(c): float(wi) for c, wi in zip(classes, w)}
    print(f"  {name}: train={len(X_tr)}, val={len(X_val)}, "
          f"class_weight={ {k: round(v, 3) for k, v in cw.items()} }")

    model.compile(optimizer="adam",
                  loss="categorical_crossentropy", metrics=["accuracy"])

    def make_ds(Xd, yd, training):
        ds = tf.data.Dataset.from_tensor_slices((Xd, yd))
        if training:
            ds = ds.shuffle(min(len(Xd), 10000), seed=SEED)

        def _map(x, y_):
            if training:
                x = tf.numpy_function(
                    lambda xx: augment_fn(xx, rng),
                    [x], tf.float32)
                x.set_shape(feature_shape)
            return x, y_

        return ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE) \
                 .batch(64).prefetch(tf.data.AUTOTUNE)

    train_ds = make_ds(X_tr, y_tr_oh, True)
    val_ds   = make_ds(X_val, y_val_oh, False)

    t0 = time.time()
    hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                     class_weight=cw, verbose=0,
                     callbacks=[
                         keras.callbacks.EarlyStopping(
                             monitor="val_loss", patience=15,
                             restore_best_weights=True),
                         keras.callbacks.ReduceLROnPlateau(
                             monitor="val_loss", factor=0.5,
                             patience=5, min_lr=1e-6),
                         keras.callbacks.ModelCheckpoint(
                             f"best_{name}.keras",
                             monitor="val_accuracy", save_best_only=True),
                     ])
    train_s = time.time() - t0
    model.save(f"{name}.keras")
    print(f"  {name}: навчання {train_s:.1f} с, "
          f"best val_acc={max(hist.history['val_accuracy'])*100:.2f}%")
    return model, hist, train_s


def evaluate(name, model, X_te, y_te, is_mlp):
    if not is_mlp:
        model.predict(X_te[:1], verbose=0)
        t0 = time.time()
        n_iter = min(200, len(X_te))
        for i in range(n_iter):
            model.predict(X_te[i:i + 1], verbose=0)
        infer_ms = (time.time() - t0) / n_iter * 1000
    else:
        infer_ms = None

    probs = model.predict(X_te, verbose=0)
    pred = np.argmax(probs, axis=1)
    correct = int(np.sum(pred == y_te))
    total = int(len(y_te))
    acc = correct / total
    print(f"  {name}: test {correct}/{total} = {acc*100:.2f}%")
    return {"name": name, "correct": correct, "total": total,
            "acc": acc, "infer_ms": infer_ms}


def measure_mlp_full_inference(n_images=50):
    from gesture_classifier import GestureClassifier
    clf = GestureClassifier("assets/hand_landmarker.task",
                            "assets/gesture_mlp.tflite")
    try:
        paths = sorted(glob.glob("test_sequences/*/*.jpg"))[:n_images]
        if not paths:
            print("  Немає test_sequences для виміру часу MLP")
            return None
        imgs = [cv2.imread(p) for p in paths]
        imgs = [im for im in imgs if im is not None]
        for im in imgs[:3]:
            clf.classify_frame(im)  # прогрів
        t0 = time.time()
        for im in imgs:
            clf.classify_frame(im)
        ms = (time.time() - t0) / len(imgs) * 1000
        print(f"  MLP full inference: {ms:.2f} мс/зображення "
              f"(MediaPipe + TFLite + argmax)")
        return ms
    finally:
        clf.close()


def evaluate_aggregation(seq_len=10):
    from gesture_classifier import GestureClassifier
    EXPECTED = {
        "test_sequences/stop":  "Stop (долоня)",
        "test_sequences/like":  "Like (великий палець вгору)",
        "test_sequences/peace": "Peace (два пальці)",
    }
    clf = GestureClassifier("assets/hand_landmarker.task",
                            "assets/gesture_mlp.tflite")
    try:
        ns = [1, 3, 5, 7, 10]
        acc_by_n = {n: [] for n in ns}
        ref_by_n = {n: [] for n in ns}
        n_series = 0

        for folder, expected in EXPECTED.items():
            if not os.path.isdir(folder):
                print(f"  [!] {folder} відсутня — пропущено")
                continue
            paths = sorted(glob.glob(f"{folder}/*.jpg")
                           + glob.glob(f"{folder}/*.jpeg")
                           + glob.glob(f"{folder}/*.png"))
            imgs = [cv2.imread(p) for p in paths]
            imgs = [im for im in imgs if im is not None]
            if len(imgs) < seq_len:
                print(f"  [!] {folder}: {len(imgs)} кадрів < {seq_len}, "
                      f"пропущено")
                continue

            n_full = len(imgs) // seq_len
            for s in range(n_full):
                series = imgs[s * seq_len:(s + 1) * seq_len]
                n_series += 1
                for n in ns:
                    r = clf.classify_sequence(series[:n])
                    refused = r["label"] in (clf.UNKNOWN_LABEL,
                                             clf.NO_HAND_LABEL)
                    ref_by_n[n].append(refused)
                    if not refused:
                        acc_by_n[n].append(r["label"] == expected)

        print(f"  Всього серій: {n_series}")
        result = []
        for n in ns:
            total = len(acc_by_n[n]) + sum(ref_by_n[n])
            correct = sum(acc_by_n[n])
            acc = (correct / total) if total else 0.0
            refusal = float(np.mean(ref_by_n[n])) if ref_by_n[n] else 0.0
            result.append({
                "n": n, "correct": correct, "total": total,
                "acc": acc, "refusal": refusal,
            })
            print(f"  N={n:2d}: {correct}/{total} = "
                  f"{acc*100:.1f}%  відмови={refusal*100:.1f}%")
        return result
    finally:
        clf.close()


def main():
    X, y, users, X_img, y_img, img_idx = load_all()
    X_mlp, y_mlp, users_mlp = sync_mlp_to_cnn(X, y, users, img_idx)

    n = len(X_mlp)
    tr_idx, val_idx, test_idx = split_indices(
        n, users_mlp, test_size=0.3, val_ratio=0.5, seed=SEED)
    print(f"\nРозбиття (спільне для MLP і CNN): "
          f"train={len(tr_idx)}, val={len(val_idx)}, test={len(test_idx)}")
    print(f"  train розподіл: {np.bincount(y_mlp[tr_idx])}")
    print(f"  val   розподіл: {np.bincount(y_mlp[val_idx])}")
    print(f"  test  розподіл: {np.bincount(y_mlp[test_idx])}")

    X_tr_m, X_val_m, X_te_m = X_mlp[tr_idx], X_mlp[val_idx], X_mlp[test_idx]
    y_tr_m, y_val_m, y_te_m = y_mlp[tr_idx], y_mlp[val_idx], y_mlp[test_idx]

    X_tr_c, X_val_c, X_te_c = X_img[tr_idx], X_img[val_idx], X_img[test_idx]
    y_tr_c, y_val_c, y_te_c = y_img[tr_idx], y_img[val_idx], y_img[test_idx]

    print("\nНавчання MLP…")
    mlp, mlp_hist, mlp_time = train_model(
        "MLP", build_mlp(),
        X_tr_m, y_tr_m, X_val_m, y_val_m,
        augment_fn=augment_landmarks_one,
        feature_shape=(63,),
        epochs=30)
    mlp_res = evaluate("MLP", mlp, X_te_m, y_te_m, is_mlp=True)
    mlp_res["train_seconds"] = round(mlp_time, 1)
    mlp_res["size_kb"] = round(os.path.getsize("MLP.keras") / 1024, 1)

    print("\nНавчання CNN…")
    cnn, cnn_hist, cnn_time = train_model(
        "CNN", build_cnn(),
        X_tr_c, y_tr_c, X_val_c, y_val_c,
        augment_fn=augment_images_one,
        feature_shape=(64, 64, 3),
        epochs=30)
    cnn_res = evaluate("CNN", cnn, X_te_c, y_te_c, is_mlp=False)
    cnn_res["train_seconds"] = round(cnn_time, 1)
    cnn_res["size_kb"] = round(os.path.getsize("CNN.keras") / 1024, 1)

    print("\nВимірювання часу MLP разом із MediaPipe…")
    mlp_full_ms = measure_mlp_full_inference()
    if mlp_full_ms is not None:
        mlp_res["infer_ms"] = round(mlp_full_ms, 2)

    print("\nОцінка агрегації по N кадрах…")
    agg = evaluate_aggregation(seq_len=10)

    report = {"mlp": mlp_res, "cnn": cnn_res, "aggregation": agg}
    with open("compare_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(mlp_hist.history["val_accuracy"], label="MLP (val)")
    axes[0].plot(cnn_hist.history["val_accuracy"], label="CNN (val)")
    axes[0].set_xlabel("Епоха")
    axes[0].set_ylabel("Валідаційна точність")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    labels = ["MLP", "CNN"]
    values = [mlp_res["acc"] * 100, cnn_res["acc"] * 100]
    axes[1].bar(labels, values)
    for i, v in enumerate(values):
        axes[1].text(i, v + 1, f"{v:.2f}%", ha="center")
    axes[1].set_ylabel("Точність на test, %")
    axes[1].set_ylim(0, 105)
    plt.tight_layout()
    plt.savefig("fig_compare.png", dpi=150)
    plt.close()

    if agg:
        plt.figure(figsize=(8, 4.5))
        plt.plot([a["n"] for a in agg], [a["acc"] * 100 for a in agg],
                 marker="o", label="Точність, %")
        plt.plot([a["n"] for a in agg], [a["refusal"] * 100 for a in agg],
                 marker="s", label="Частка відмов, %")
        plt.xlabel("Кількість кадрів N")
        plt.ylabel("Відсоток")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig("fig_N.png", dpi=150)
        plt.close()

    print("\nГотово: compare_results.json, fig_compare.png, fig_N.png")
    print(f"MLP: {mlp_res['correct']}/{mlp_res['total']} = "
          f"{mlp_res['acc']*100:.2f}%")
    print(f"CNN: {cnn_res['correct']}/{cnn_res['total']} = "
          f"{cnn_res['acc']*100:.2f}%")


if __name__ == "__main__":
    main()