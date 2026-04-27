import tensorflow as tf

# Load trained model
model = tf.keras.models.load_model("model/model.h5")

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)

# 🔥 Optimization for edge devices (IMPORTANT)
converter.optimizations = [tf.lite.Optimize.DEFAULT]

# Optional: reduce size further (quantization)
# Uncomment if needed
# converter.target_spec.supported_types = [tf.float16]

tflite_model = converter.convert()

# Save model
with open("model/model.tflite", "wb") as f:
    f.write(tflite_model)

print("✅ Optimized TFLite model created!")