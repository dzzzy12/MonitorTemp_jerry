import csv
import math
import time
import webbrowser
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf


BASE_DIR = Path(__file__).resolve().parent
RUTA_MODELO = BASE_DIR / "modelo.tflite"
RUTA_EVIDENCIAS = BASE_DIR / "evidencias"
RUTA_TABLERO = BASE_DIR / "tablero.html"
RUTA_HISTORIAL = BASE_DIR / "historial_temperatura.csv"
ZONAS = ("Recepción", "Almacenamiento", "Despacho")
ZONAS_VISUALES = ("RECEPCION", "ALMACENAMIENTO", "DESPACHO")
TEMPERATURAS_PRUEBA = (23.0, 24.9, 25.0, 25.1, 25.3)
UMBRAL_PUNTAJE = 0.5
ANCHO_PANEL = 1100
ALTO_PANEL = 640
ANCHO_LATERAL = 320

FONDO = (245, 247, 250)
BLANCO = (255, 255, 255)
AZUL_MARINO = (110, 55, 20)
AZUL = (200, 110, 30)
AZUL_SUAVE = (252, 242, 230)
TEXTO = (43, 52, 63)
TEXTO_SUAVE = (112, 124, 137)
LINEA = (226, 231, 236)
VERDE = (70, 165, 35)
ROJO = (45, 45, 215)


def puntaje_tflite(interpreter, temperatura):
    input_info = interpreter.get_input_details()[0]
    output_info = interpreter.get_output_details()[0]
    entrada = np.array([[temperatura]], dtype=input_info["dtype"])
    interpreter.set_tensor(input_info["index"], entrada)
    interpreter.invoke()
    return float(interpreter.get_tensor(output_info["index"])[0][0])


def imprimir_pruebas(interpreter):
    print("\nTemperatura | Estado esperado | Puntaje real | Estado mostrado")
    for temperatura in TEMPERATURAS_PRUEBA:
        puntaje = puntaje_tflite(interpreter, temperatura)
        esperado = "ALERTA" if temperatura >= 25.0 else "NORMAL"
        mostrado = "ALERTA" if puntaje >= UMBRAL_PUNTAJE else "NORMAL"
        print(f"{temperatura:11.1f} | {esperado:15} | {puntaje:12.6f} | {mostrado}")


def escribir(panel, texto, origen, escala=0.55, color=TEXTO, grosor=1):
    cv2.putText(
        panel,
        texto,
        origen,
        cv2.FONT_HERSHEY_SIMPLEX,
        escala,
        color,
        grosor,
        cv2.LINE_AA,
    )


def texto_centrado(panel, texto, centro_x, y, escala, color, grosor=1):
    ancho = cv2.getTextSize(
        texto, cv2.FONT_HERSHEY_SIMPLEX, escala, grosor
    )[0][0]
    escribir(panel, texto, (centro_x - ancho // 2, y), escala, color, grosor)


def dibujar_grados(panel, x, y, escala, color):
    radio = max(3, round(4 * escala))
    cv2.circle(panel, (x, y), radio, color, max(1, round(2 * escala)), cv2.LINE_AA)


def dibujar_panel(zona_indice, temperaturas, puntajes, historial, modo_auto):
    panel = np.full((ALTO_PANEL, ANCHO_PANEL, 3), FONDO, dtype=np.uint8)
    cv2.rectangle(panel, (0, 0), (ANCHO_LATERAL - 1, ALTO_PANEL - 1), BLANCO, -1)
    cv2.line(panel, (ANCHO_LATERAL, 0), (ANCHO_LATERAL, ALTO_PANEL), LINEA, 1)

    escribir(panel, "PIAD-530", (24, 42), 0.52, AZUL, 2)
    escribir(panel, "MONITOR DE TEMPERATURA", (24, 66), 0.47, TEXTO, 1)
    escribir(panel, "ZONAS", (24, 97), 0.43, TEXTO_SUAVE, 1)

    for indice, zona_visual in enumerate(ZONAS_VISUALES):
        y1 = 109 + indice * 78
        y2 = y1 + 68
        activa = indice == zona_indice
        fondo_fila = AZUL_SUAVE if activa else BLANCO
        borde = AZUL if activa else LINEA
        cv2.rectangle(panel, (22, y1), (298, y2), fondo_fila, -1)
        cv2.rectangle(panel, (22, y1), (298, y2), borde, 2 if activa else 1)

        escribir(panel, f"{indice + 1}. {zona_visual}", (35, y1 + 25), 0.48, TEXTO, 1)
        temp_text = f"{temperaturas[indice]:.1f} C"
        escribir(panel, temp_text, (35, y1 + 51), 0.55, TEXTO_SUAVE, 1)
        text_width = cv2.getTextSize(
            temp_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
        )[0][0]
        dibujar_grados(panel, 35 + text_width - 12, y1 + 37, 0.62, TEXTO_SUAVE)
        color_punto = ROJO if puntajes[indice] >= UMBRAL_PUNTAJE else VERDE
        cv2.circle(panel, (271, y1 + 35), 8, color_punto, -1, cv2.LINE_AA)

    escribir(panel, "CONTROLES", (24, 358), 0.43, TEXTO_SUAVE, 1)
    controles = (
        ("[W / S]", "Subir / bajar temp."),
        ("[1 / 2 / 3]", "Cambiar zona"),
        ("[A]", "Modo Auto / Manual"),
        ("[T]", "Ejecutar 5 pruebas"),
        ("[H]", "Abrir tablero HTML"),
        ("[E]", "Exportar CSV"),
        ("[G]", "Guardar captura"),
        ("[Q]", "Salir"),
    )
    for indice, (teclas, descripcion) in enumerate(controles):
        y = 388 + indice * 29
        escribir(panel, teclas, (24, y), 0.42, AZUL_MARINO, 2)
        escribir(panel, descripcion, (112, y), 0.42, TEXTO, 1)

    cv2.rectangle(panel, (ANCHO_LATERAL, 0), (ANCHO_PANEL, 76), AZUL_MARINO, -1)
    escribir(panel, "Monitor de Temperatura", (344, 34), 0.69, BLANCO, 2)
    escribir(panel, "PIAD-530  /  CONTROL AMBIENTAL", (345, 57), 0.38, (225, 233, 241), 1)
    ahora = datetime.now().strftime("%d/%m/%Y  %H:%M:%S")
    ancho_fecha = cv2.getTextSize(ahora, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0]
    escribir(panel, ahora, (1080 - ancho_fecha, 43), 0.45, BLANCO, 1)

    zona_actual = ZONAS_VISUALES[zona_indice]
    temperatura = temperaturas[zona_indice]
    puntaje = puntajes[zona_indice]
    alerta = puntaje >= UMBRAL_PUNTAJE
    estado = "ALERTA" if alerta else "NORMAL"
    color_estado = ROJO if alerta else VERDE

    cv2.rectangle(panel, (340, 96), (1080, 405), BLANCO, -1)
    escribir(panel, "ZONA ACTIVA", (370, 130), 0.42, TEXTO_SUAVE, 1)
    escribir(panel, zona_actual, (370, 166), 0.72, AZUL_MARINO, 2)
    escribir(panel, f"{temperatura:.1f} C", (370, 252), 2.05, TEXTO, 2)
    ancho_temp = cv2.getTextSize(
        f"{temperatura:.1f} ", cv2.FONT_HERSHEY_SIMPLEX, 2.05, 2
    )[0][0]
    dibujar_grados(panel, 370 + ancho_temp - 4, 195, 1.0, TEXTO)
    escribir(panel, f"Score TFLite: {puntaje:.3f}", (372, 291), 0.54, TEXTO_SUAVE, 1)
    modo = "AUTO" if modo_auto else "MANUAL"
    escribir(panel, f"MODO {modo}", (940, 291), 0.43, AZUL_MARINO, 1)

    badge = (884, 113, 1045, 171)
    cv2.rectangle(panel, (badge[0], badge[1]), (badge[2], badge[3]), color_estado, -1)
    texto_centrado(panel, estado, (badge[0] + badge[2]) // 2, 150, 0.67, BLANCO, 2)

    barra_x1, barra_x2, barra_y = 372, 1048, 334
    cv2.rectangle(panel, (barra_x1, barra_y - 7), (barra_x2, barra_y + 7), LINEA, -1)
    proporcion = min(max((temperatura - 10.0) / 30.0, 0.0), 1.0)
    actual_x = round(barra_x1 + (barra_x2 - barra_x1) * proporcion)
    cv2.rectangle(panel, (barra_x1, barra_y - 7), (actual_x, barra_y + 7), AZUL, -1)
    umbral_x = round(barra_x1 + (barra_x2 - barra_x1) * ((25.0 - 10.0) / 30.0))
    cv2.line(panel, (umbral_x, barra_y - 16), (umbral_x, barra_y + 16), AZUL_MARINO, 2)
    cv2.circle(panel, (actual_x, barra_y), 10, BLANCO, -1, cv2.LINE_AA)
    cv2.circle(panel, (actual_x, barra_y), 6, AZUL, -1, cv2.LINE_AA)
    escribir(panel, "10 C", (barra_x1, 366), 0.39, TEXTO_SUAVE, 1)
    escribir(panel, "25.0 C  UMBRAL", (umbral_x - 48, 366), 0.39, AZUL_MARINO, 1)
    escribir(panel, "40 C", (barra_x2 - 35, 366), 0.39, TEXTO_SUAVE, 1)
    dibujar_grados(panel, barra_x1 + 20, 352, 0.5, TEXTO_SUAVE)
    dibujar_grados(panel, barra_x2 - 13, 352, 0.5, TEXTO_SUAVE)

    cv2.rectangle(panel, (340, 422), (1080, 620), BLANCO, -1)
    escribir(panel, "HISTORIAL EN VIVO", (365, 452), 0.52, TEXTO, 2)
    escribir(panel, "ULTIMAS 5 LECTURAS", (365, 473), 0.37, TEXTO_SUAVE, 1)

    cv2.rectangle(panel, (360, 483), (1060, 508), FONDO, -1)
    escribir(panel, "HORA", (372, 500), 0.37, TEXTO_SUAVE, 1)
    escribir(panel, "ZONA", (505, 500), 0.37, TEXTO_SUAVE, 1)
    escribir(panel, "TEMPERATURA", (805, 500), 0.37, TEXTO_SUAVE, 1)
    escribir(panel, "ESTADO", (973, 500), 0.37, TEXTO_SUAVE, 1)

    filas = list(reversed(historial[-5:]))
    for indice in range(5):
        y1 = 509 + indice * 21
        y2 = y1 + 21
        cv2.rectangle(panel, (360, y1), (1060, y2), BLANCO if indice % 2 == 0 else FONDO, -1)
        if indice < len(filas):
            lectura = filas[indice]
            color = ROJO if lectura["estado"] == "ALERTA" else VERDE
            escribir(panel, lectura["hora"], (372, y1 + 15), 0.36, TEXTO, 1)
            escribir(panel, ZONAS_VISUALES[lectura["zona_indice"]], (505, y1 + 15), 0.36, TEXTO, 1)
            escribir(panel, f'{lectura["temperatura"]:.1f} C', (805, y1 + 15), 0.36, TEXTO, 1)
            escribir(panel, lectura["estado"], (973, y1 + 15), 0.36, color, 2)

    return panel


def main():
    if not RUTA_MODELO.is_file():
        raise FileNotFoundError(
            f"No se encontró {RUTA_MODELO}. Ejecuta primero entrenar.py."
        )

    interpreter = tf.lite.Interpreter(model_path=str(RUTA_MODELO))
    interpreter.allocate_tensors()
    imprimir_pruebas(interpreter)

    RUTA_EVIDENCIAS.mkdir(parents=True, exist_ok=True)
    zona_indice = 0
    temperaturas = [23.0, 23.0, 23.0]
    puntajes = [puntaje_tflite(interpreter, temperatura) for temperatura in temperaturas]
    historial = []
    modo_auto = False
    direccion_auto = 1
    ultimo_cambio_auto = time.monotonic()
    ultima_lectura = 0.0
    nombre_ventana = "MonitorTemperatura - PIAD-530"

    while True:
        ahora = time.monotonic()
        if modo_auto and ahora - ultimo_cambio_auto >= 0.25:
            temperaturas[zona_indice] = round(
                temperaturas[zona_indice] + 0.1 * direccion_auto, 1
            )
            if temperaturas[zona_indice] >= 40.0:
                temperaturas[zona_indice] = 40.0
                direccion_auto = -1
            elif temperaturas[zona_indice] <= 10.0:
                temperaturas[zona_indice] = 10.0
                direccion_auto = 1
            ultimo_cambio_auto = ahora

        puntajes = [puntaje_tflite(interpreter, temperatura) for temperatura in temperaturas]
        if ahora - ultima_lectura >= 1.0:
            historial.append(
                {
                    "fecha": datetime.now(),
                    "hora": datetime.now().strftime("%H:%M:%S"),
                    "zona_indice": zona_indice,
                    "temperatura": temperaturas[zona_indice],
                    "estado": "ALERTA" if puntajes[zona_indice] >= UMBRAL_PUNTAJE else "NORMAL",
                }
            )
            ultima_lectura = ahora

        cv2.imshow(
            nombre_ventana,
            dibujar_panel(zona_indice, temperaturas, puntajes, historial, modo_auto),
        )
        tecla = cv2.waitKey(30) & 0xFF

        if tecla in (ord("q"), ord("Q")):
            break
        if tecla in (ord("w"), ord("W")):
            temperaturas[zona_indice] = round(temperaturas[zona_indice] + 0.1, 1)
        elif tecla in (ord("s"), ord("S")):
            temperaturas[zona_indice] = round(temperaturas[zona_indice] - 0.1, 1)
        elif tecla in (ord("1"), ord("2"), ord("3")):
            zona_indice = tecla - ord("1")
        elif tecla in (ord("a"), ord("A")):
            modo_auto = not modo_auto
            ultimo_cambio_auto = time.monotonic()
        elif tecla in (ord("t"), ord("T")):
            imprimir_pruebas(interpreter)
        elif tecla in (ord("h"), ord("H")):
            if not RUTA_TABLERO.is_file():
                raise FileNotFoundError(f"No se encontró el tablero HTML: {RUTA_TABLERO}")
            if not webbrowser.open(RUTA_TABLERO.as_uri()):
                raise OSError(f"No se pudo abrir el tablero HTML: {RUTA_TABLERO}")
        elif tecla in (ord("e"), ord("E")):
            with RUTA_HISTORIAL.open("w", newline="", encoding="utf-8-sig") as archivo:
                escritor = csv.writer(archivo)
                escritor.writerow(("Hora", "Zona", "Temperatura (°C)", "Estado"))
                for lectura in historial:
                    escritor.writerow(
                        (
                            lectura["fecha"].strftime("%Y-%m-%d %H:%M:%S"),
                            ZONAS[lectura["zona_indice"]],
                            f'{lectura["temperatura"]:.1f}',
                            lectura["estado"],
                        )
                    )
            print(f"Historial exportado: {RUTA_HISTORIAL}")
        elif tecla in (ord("g"), ord("G")):
            nombre = f"captura_{datetime.now():%Y%m%d_%H%M%S_%f}.png"
            ruta = RUTA_EVIDENCIAS / nombre
            imagen = dibujar_panel(zona_indice, temperaturas, puntajes, historial, modo_auto)
            if not cv2.imwrite(str(ruta), imagen):
                raise OSError(f"No se pudo guardar la captura: {ruta}")
            print(f"Captura guardada: {ruta}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
