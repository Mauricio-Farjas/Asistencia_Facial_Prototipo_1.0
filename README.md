# Sistema de asistencia con reconocimiento facial

Proyecto 1 de Visión por computadora. Usa DeepFace (Facenet512), FastAPI y SQLite.

## Cómo ejecutarlo
Requiere **Python 3.12** y una cámara.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app
```
En Linux/macOS: `python3.12 -m venv .venv && source .venv/bin/activate`.

Abre http://127.0.0.1:8000 y permite el uso de la cámara.
La primera vez se descargan los pesos del modelo, así que tarda.

## Uso
1. Escribe un nombre y pulsa **Registrar rostro** (solo una persona frente a la cámara).
2. Pulsa **Iniciar asistencia**: revisa la cámara cada 2 segundos y registra una vez por día.
3. **Notificar ausentes** simula el aviso imprimiéndolo en la terminal.
4. **Descargar CSV** genera el reporte del día.

## Cómo funciona
Cada rostro se convierte en un vector (embedding). Se compara con los registrados usando
distancia coseno; si es menor o igual a 0.30, es la misma persona. No se guardan fotos.

## Limitaciones
No detecta suplantación (una foto del rostro podría engañarlo).
