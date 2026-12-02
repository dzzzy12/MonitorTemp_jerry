# MonitorTemp_jerry

Monitor de temperatura simulado en Python con OpenCV y TensorFlow Lite, junto con un tablero HTML para registrar lecturas por zona.

## Contenido

- `MonitorTemperatura/entrenar.py`: genera datos simulados, entrena el clasificador y guarda `modelo.tflite`.
- `MonitorTemperatura/monitor.py`: ejecuta la inferencia y dibuja el panel de OpenCV.
- `MonitorTemperatura/tablero.html`: permite registrar lecturas, filtrar alertas y exportar el historial a CSV.
- `MonitorTemperatura/evidencias/`: capturas del panel.
- `MonitorTemperatura/historial_temperatura.csv`: historial exportado desde el monitor.

El umbral de referencia es **25,0 °C** inclusive. El tablero web y el monitor de OpenCV mantienen sus historiales por separado.

## Preparar y ejecutar en Windows

Desde la carpeta del repositorio:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install opencv-python numpy pandas tensorflow
.\.venv\Scripts\python.exe .\MonitorTemperatura\entrenar.py
.\.venv\Scripts\python.exe .\MonitorTemperatura\monitor.py
```

Abre `MonitorTemperatura/tablero.html` en un navegador para usar el tablero web. En el panel OpenCV, pulsa `1`, `2` o `3` para cambiar de zona; `W` y `S` ajustan la temperatura; `H` abre el tablero; `E` exporta el historial del monitor; `G` guarda una captura y `Q` cierra la ventana.
