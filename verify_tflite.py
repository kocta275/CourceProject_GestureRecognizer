import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

PROCESSED_DIR = "processed"
TFLITE_PATH = "gesture_mlp.tflite"
NUM_FEATURES = 63
CLASS_NAMES = ["stop", "like", "peace"]

# Завантажуємо дані
X = np.load(f"{PROCESSED_DIR}/X.npy").astype(np.float32)
y = np.load(f"{PROCESSED_DIR}/y.npy")

# Розбиття
_, X_val, _, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Завантажуємо TFLite-модель
interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print(f"Вход: {input_details[0]['shape']} ({input_details[0]['dtype']})")
print(f"Выход: {output_details[0]['shape']} ({output_details[0]['dtype']})")

# Проганяємо валідацію по одному прикладу (TFLite не підтримує батчі без пересборкі)
correct = 0
confusion = np.zeros((3, 3), dtype=int)

for i in range(len(X_val)):
    inp = X_val[i:i + 1].astype(input_details[0]['dtype'])
    interpreter.set_tensor(input_details[0]['index'], inp)
    interpreter.invoke()
    pred = np.argmax(interpreter.get_tensor(output_details[0]['index'])[0])

    confusion[y_val[i], pred] += 1
    if pred == y_val[i]:
        correct += 1

acc = correct / len(X_val)
print(f"\nTFLite точність на валідації: {acc:.4f} ({correct}/{len(X_val)})")
print("\nМатриця помилок TFLite (рядки-істина, стовпці-передбачення):")
print(confusion)