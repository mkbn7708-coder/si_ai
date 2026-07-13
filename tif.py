import tensorflow as tf
model = tf.keras.models.load_model('medical_sign_model_final.h5')
run_model = tf.function(lambda x: model(x))
concrete_func = run_model.get_concrete_function(tf.TensorSpec([1, 12, 126], tf.float32))
converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func])
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()
with open('model_final.tflite', 'wb') as f:
    f.write(tflite_model)
print("✅ تم")