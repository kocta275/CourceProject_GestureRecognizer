import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

# ==================================
PROCESSED_DIR = "processed"
NUM_FEATURES = 63
NUM_CLASSES = 3
BATCH_SIZE = 64
EPOCHS = 50
CLASS_NAMES = ["stop", "like", "peace"]
SEED = 42
# ============================================

rng = np.random.default_rng(SEED)


# ============================================================
# Аугментація на рівні landmarks
# ============================================================
def augment_batch(X, rng):
    B = X.shape[0]
    pts = X.reshape(B, 21, 3).astype(np.float32)
    pts = pts + rng.normal(0, 0.008, pts.shape).astype(np.float32)
    theta = rng.uniform(-np.pi / 12, np.pi / 12, size=B).astype(np.float32)
    c, s = np.cos(theta), np.sin(theta)
    zeros = np.zeros_like(c)
    ones = np.ones_like(c)
    rot = np.stack([
        np.stack([c, -s, zeros], axis=1),
        np.stack([s,  c, zeros], axis=1),
        np.stack([zeros, zeros, ones], axis=1),
    ], axis=1)
    pts = np.einsum('bij,bpj->bpi', rot, pts)
    scale = rng.uniform(0.9, 1.1, size=(B, 1, 1)).astype(np.float32)
    pts = pts * scale
    mirror_mask = rng.random(B) < 0.3
    pts[mirror_mask, :, 0] *= -1.0
    return pts.reshape(B, 63).astype(np.float32)


# ============================================================
# Завантаження
# ============================================================
def load_data():
    X = np.load(f"{PROCESSED_DIR}/X.npy").astype(np.float32)
    y = np.load(f"{PROCESSED_DIR}/y.npy")

    lb = LabelBinarizer()
    y_onehot = lb.fit_transform(y)

    print(f"X shape: {X.shape}, y shape: {y_onehot.shape}")
    return X, y_onehot, y


# ============================================================
# Модель: BatchNorm + L2
# ============================================================
def build_model():
    reg = keras.regularizers.l2(1e-4)
    model = keras.Sequential([
        keras.layers.Input(shape=(NUM_FEATURES,)),
        keras.layers.Dense(128, kernel_regularizer=reg),
        keras.layers.BatchNormalization(),
        keras.layers.Activation('relu'),
        keras.layers.Dropout(0.3),

        keras.layers.Dense(64, kernel_regularizer=reg),
        keras.layers.BatchNormalization(),
        keras.layers.Activation('relu'),
        keras.layers.Dropout(0.3),

        keras.layers.Dense(NUM_CLASSES, activation='softmax'),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )
    return model


# ============================================================
# tf.data з аугментацією на льоту
# ============================================================
def make_dataset(X, y, training=False):
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if training:
        ds = ds.shuffle(buffer_size=min(len(X), 10000), seed=SEED)

    def _map(x, y_):
        if training:
            x = tf.numpy_function(lambda xx: augment_batch(
                xx[None, :], rng)[0], [x], tf.float32)
            x.set_shape([NUM_FEATURES])
        return x, y_

    ds = ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


# ============================================================
# Main
# ============================================================
def main():
    X, y_onehot, y_raw = load_data()

    X_train, X_val, y_train, y_val, y_raw_train, y_raw_val = train_test_split(
        X, y_onehot, y_raw, test_size=0.2, random_state=SEED, stratify=y_raw
    )

    # class_weight для дисбалансу
    classes = np.unique(y_raw_train)
    weights = compute_class_weight('balanced', classes=classes, y=y_raw_train)
    class_weight = {int(c): float(w) for c, w in zip(classes, weights)}
    print(f"Class weights: {class_weight}")

    train_ds = make_dataset(X_train, y_train, training=True)
    val_ds = make_dataset(X_val, y_val, training=False)

    model = build_model()
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=15, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            'best_model.keras', monitor='val_accuracy',
            save_best_only=True, verbose=1
        ),
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        class_weight=class_weight,
        verbose=1,
    )

    # Оцінка
    y_pred = np.argmax(model.predict(val_ds), axis=1)
    print("\nЗвіт по класах:")
    print(classification_report(y_raw_val, y_pred, target_names=CLASS_NAMES))
    print("Матриця помилок (рядки-істина, стовпці-передбачення):")
    print(confusion_matrix(y_raw_val, y_pred))

    model.save('gesture_mlp.keras')
    print("\nМодель збережена у файл gesture_mlp.keras")


if __name__ == "__main__":
    main()