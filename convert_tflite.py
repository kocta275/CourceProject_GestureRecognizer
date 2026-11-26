import tensorflow as tf

MODEL_PATH = 'gesture_mlp.keras'
TFLITE_PATH = 'gesture_mlp.tflite'

model = tf.keras.models.load_model(MODEL_PATH)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]

tflite_model = converter.convert()

with open(TFLITE_PATH, 'wb') as f:
    f.write(tflite_model)

print(f"Конвертація завершена: {TFLITE_PATH}")
print(f"Розмір моделі: {len(tflite_model) / 1024:.1f} КБ")