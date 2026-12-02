from pathlib import Path

import numpy as np
import tensorflow as tf


BASE_DIR = Path(__file__).resolve().parent
UMBRAL_ALERTA = 25.0
TEMPERATURAS_PRUEBA = (23.0, 24.9, 25.0, 25.1, 25.3)


def puntaje_tflite(interpreter, temperatura):
    input_info = interpreter.get_input_details()[0]
    output_info = interpreter.get_output_details()[0]
    entrada = np.array([[temperatura]], dtype=input_info["dtype"])
    interpreter.set_tensor(input_info["index"], entrada)
    interpreter.invoke()
    return float(interpreter.get_tensor(output_info["index"])[0][0])


def main():
    np.random.seed(42)
    tf.keras.utils.set_random_seed(42)
    rng = np.random.default_rng(42)

    temperaturas = rng.uniform(10.0, 40.0, size=1000).astype(np.float32)
    etiquetas = (temperaturas >= UMBRAL_ALERTA).astype(np.float32).reshape(-1, 1)
    indices = rng.permutation(len(temperaturas))
    temperaturas = temperaturas[indices].reshape(-1, 1)
    etiquetas = etiquetas[indices]
    x_entrenamiento, x_evaluacion = temperaturas[:800], temperaturas[800:]
    y_entrenamiento, y_evaluacion = etiquetas[:800], etiquetas[800:]

    modelo = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(1,)),
            tf.keras.layers.Rescaling(1.0, offset=-UMBRAL_ALERTA),
            tf.keras.layers.Dense(8, activation="relu"),
            tf.keras.layers.Dense(8, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    modelo.fit(
        x_entrenamiento,
        y_entrenamiento,
        epochs=150,
        batch_size=32,
        verbose=0,
        shuffle=True,
    )
    evaluacion = modelo.evaluate(x_evaluacion, y_evaluacion, verbose=0, return_dict=True)

    ruta_modelo = BASE_DIR / "modelo.tflite"
    conversor = tf.lite.TFLiteConverter.from_keras_model(modelo)
    ruta_modelo.write_bytes(conversor.convert())
    print(f"Exactitud en evaluación: {evaluacion['accuracy']:.4f}")
    print(f"Tamaño de modelo.tflite: {ruta_modelo.stat().st_size} bytes")

    interpreter = tf.lite.Interpreter(model_path=str(ruta_modelo))
    interpreter.allocate_tensors()
    print("\nTemperatura | Estado esperado | Puntaje real | Estado mostrado")
    for temperatura in TEMPERATURAS_PRUEBA:
        puntaje = puntaje_tflite(interpreter, temperatura)
        esperado = "ALERTA" if temperatura >= UMBRAL_ALERTA else "NORMAL"
        mostrado = "ALERTA" if puntaje >= 0.5 else "NORMAL"
        print(f"{temperatura:11.1f} | {esperado:15} | {puntaje:12.6f} | {mostrado}")


if __name__ == "__main__":
    main()
