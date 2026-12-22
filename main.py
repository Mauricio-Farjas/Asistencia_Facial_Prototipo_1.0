import base64
import csv
import io
import json
import sqlite3
from contextlib import closing
from datetime import date, datetime

import cv2
import numpy as np
from deepface import DeepFace
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

MODELO = "Facenet512"
UMBRAL = 0.30  # distancia coseno máxima para aceptar que es la misma persona
DB = "asistencia.db"

app = FastAPI(title="Asistencia facial")


def conectar():
    return sqlite3.connect(DB)


with closing(conectar()) as con, con:
    con.executescript("""
        CREATE TABLE IF NOT EXISTS personas(
            id INTEGER PRIMARY KEY, nombre TEXT UNIQUE, embedding TEXT);
        CREATE TABLE IF NOT EXISTS asistencias(
            persona_id INTEGER, fecha TEXT, hora TEXT,
            UNIQUE(persona_id, fecha));
    """)


class Foto(BaseModel):
    imagen: str  # data URL que manda el navegador


class Registro(Foto):
    nombre: str


def rostros(data_url):
    """Regresa un embedding normalizado por cada rostro detectado."""
    try:
        crudo = base64.b64decode(data_url.split(",")[-1])
        img = cv2.imdecode(np.frombuffer(crudo, np.uint8), cv2.IMREAD_COLOR)
        assert img is not None
    except Exception:
        raise HTTPException(400, "Imagen inválida")
    try:
        res = DeepFace.represent(img, model_name=MODELO, detector_backend="opencv")
    except ValueError:  # no se detectó ningún rostro
        return []
    vectores = [np.array(r["embedding"]) for r in res]
    return [v / np.linalg.norm(v) for v in vectores]


@app.get("/")
def inicio():
    return FileResponse("static/index.html")


@app.post("/registrar")
def registrar(r: Registro):
    nombre = r.nombre.strip()
    if not nombre:
        raise HTTPException(400, "Escribe un nombre")
    caras = rostros(r.imagen)
    if len(caras) != 1:
        raise HTTPException(400, f"Debe haber exactamente 1 rostro (detecté {len(caras)})")
    with closing(conectar()) as con, con:
        con.execute(
            "INSERT INTO personas(nombre, embedding) VALUES(?, ?) "
            "ON CONFLICT(nombre) DO UPDATE SET embedding = excluded.embedding",
            (nombre, json.dumps(caras[0].tolist())),
        )
    return {"mensaje": f"{nombre} registrado"}


@app.post("/reconocer")
def reconocer(f: Foto):
    caras = rostros(f.imagen)
    ahora = datetime.now()
    nombres = []
    with closing(conectar()) as con, con:
        personas = con.execute("SELECT id, nombre, embedding FROM personas").fetchall()
        for cara in caras:
            if not personas:
                break
            distancia, pid, nombre = min(
                (1 - float(cara @ np.array(json.loads(e))), i, n) for i, n, e in personas
            )
            if distancia > UMBRAL:
                nombres.append("Desconocido")
                continue
            con.execute(
                "INSERT OR IGNORE INTO asistencias VALUES(?, ?, ?)",
                (pid, ahora.date().isoformat(), ahora.strftime("%H:%M:%S")),
            )
            nombres.append(nombre)
    return {"rostros": len(caras), "nombres": nombres}


def lista_de_hoy():
    with closing(conectar()) as con:
        return con.execute(
            "SELECT p.nombre, a.hora FROM personas p "
            "LEFT JOIN asistencias a ON a.persona_id = p.id AND a.fecha = ? "
            "ORDER BY p.nombre",
            (date.today().isoformat(),),
        ).fetchall()


@app.get("/hoy")
def hoy():
    return [{"nombre": n, "hora": h} for n, h in lista_de_hoy()]


@app.post("/notificar")
def notificar():
    ausentes = [n for n, h in lista_de_hoy() if h is None]
    for n in ausentes:
        print(f"[NOTIFICACIÓN SIMULADA] {n} no asistió el {date.today()}")
    return {"mensaje": f"{len(ausentes)} notificación(es) simulada(s), revisa la terminal"}


@app.get("/reporte.csv")
def reporte():
    salida = io.StringIO()
    w = csv.writer(salida)
    w.writerow(["nombre", "fecha", "estado", "hora"])
    for n, h in lista_de_hoy():
        w.writerow([n, date.today(), "presente" if h else "ausente", h or ""])
    return Response(
        salida.getvalue().encode("utf-8-sig"),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=reporte.csv"},
    )
