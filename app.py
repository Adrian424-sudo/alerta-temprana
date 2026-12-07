"""
Backend de "Alerta Temprana": API en Flask que recibe los datos del estudiante,
los valida, consulta el modelo de IA y devuelve el resultado en JSON.

Ejecutar:  python app.py   ->  http://localhost:5000
"""
import os
import logging
import joblib
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

logging.basicConfig(level=logging.INFO)
app = Flask(__name__, static_folder="static", static_url_path="")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "modelo_abandono.joblib")
try:
    _bundle = joblib.load(MODEL_PATH)
    MODELO, FEATURES = _bundle["modelo"], _bundle["features"]
    app.logger.info("Modelo cargado correctamente")
except Exception as e:  # el servidor arranca, pero /api/predict responderá 503
    MODELO, FEATURES = None, []
    app.logger.error("No se pudo cargar el modelo: %s", e)

# Reglas de validación: (tipo, mínimo, máximo, etiqueta para mensajes)
CAMPOS = {
    "promedio":             (float, 0, 10, "Promedio general"),
    "materias_reprobadas":  (int,   0, 15, "Materias reprobadas"),
    "asistencia":           (float, 0, 100, "Asistencia (%)"),
    "edad":                 (int,  13, 30, "Edad"),
    "semestre":             (int,   1, 6, "Semestre"),
    "trabaja":              (int,   0, 1, "¿Trabaja?"),
    "horas_trabajo":        (int,   0, 60, "Horas de trabajo por semana"),
    "nivel_socioeconomico": (int,   0, 2, "Nivel socioeconómico"),
    "tiempo_traslado":      (int,   0, 240, "Tiempo de traslado (min)"),
    "apoyo_familiar":       (int,   0, 1, "Apoyo familiar"),
    "beca":                 (int,   0, 1, "¿Tiene beca?"),
}

# Valor "favorable" de referencia para explicar cada factor
REFERENCIA = {
    "promedio": 8.5, "materias_reprobadas": 0, "asistencia": 95, "trabaja": 0,
    "horas_trabajo": 0, "nivel_socioeconomico": 1, "tiempo_traslado": 20,
    "apoyo_familiar": 1, "beca": 1,
}

DESCRIPCION_FACTOR = {
    "promedio": "Promedio general bajo",
    "materias_reprobadas": "Materias reprobadas",
    "asistencia": "Asistencia baja",
    "trabaja": "Trabaja mientras estudia",
    "horas_trabajo": "Muchas horas de trabajo",
    "nivel_socioeconomico": "Situación económica",
    "tiempo_traslado": "Tiempo de traslado largo",
    "apoyo_familiar": "Poco apoyo familiar",
    "beca": "No cuenta con beca",
}

RECOMENDACION = {
    "promedio": "Canalizar a asesorías académicas en las materias con menor calificación.",
    "materias_reprobadas": "Elaborar un plan de regularización y dar seguimiento a exámenes extraordinarios.",
    "asistencia": "Contactar al estudiante y a su familia para conocer la causa de las faltas.",
    "trabaja": "Explorar horarios flexibles o modalidad mixta compatibles con su trabajo.",
    "horas_trabajo": "Revisar la carga laboral y orientar sobre opciones de apoyo económico.",
    "nivel_socioeconomico": "Informar sobre becas y apoyos disponibles (p. ej. Beca Benito Juárez).",
    "tiempo_traslado": "Orientar sobre apoyos de transporte o cambio de turno.",
    "apoyo_familiar": "Programar una entrevista con la familia y ofrecer apoyo psicológico.",
    "beca": "Acompañar al estudiante en el trámite de una beca.",
}


def validar(datos):
    """Devuelve (valores_limpios, errores)."""
    if not isinstance(datos, dict):
        return None, {"general": "El formato de los datos no es válido."}
    limpios, errores = {}, {}
    for campo, (tipo, mn, mx, etiqueta) in CAMPOS.items():
        valor = datos.get(campo)
        if valor is None or str(valor).strip() == "":
            errores[campo] = f"{etiqueta}: este campo es obligatorio."
            continue
        try:
            v = tipo(float(valor)) if tipo is int else float(valor)
        except (TypeError, ValueError):
            errores[campo] = f"{etiqueta}: debe ser un número."
            continue
        if not (mn <= v <= mx):
            errores[campo] = f"{etiqueta}: debe estar entre {mn} y {mx}."
            continue
        limpios[campo] = v
    # Regla de coherencia
    if not errores and limpios["trabaja"] == 0 and limpios["horas_trabajo"] > 0:
        errores["horas_trabajo"] = "Si el estudiante no trabaja, las horas de trabajo deben ser 0."
    return limpios, errores


def explicar(fila, prob_base):
    """Explicación local: cuánto bajaría el riesgo si cada factor tuviera un valor favorable."""
    impactos = []
    for f, ref in REFERENCIA.items():
        if fila[f] == ref:
            continue
        alterada = dict(fila)
        alterada[f] = ref
        if f == "trabaja":
            alterada["horas_trabajo"] = 0
        p = MODELO.predict_proba(pd.DataFrame([alterada])[FEATURES])[0, 1]
        delta = prob_base - p
        if delta > 0.02:
            impactos.append({"factor": f, "descripcion": DESCRIPCION_FACTOR[f],
                             "impacto": round(delta * 100, 1)})
    impactos.sort(key=lambda x: x["impacto"], reverse=True)
    return impactos[:4]


@app.get("/")
def inicio():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/health")
def health():
    return jsonify({"estado": "ok", "modelo_cargado": MODELO is not None})


@app.post("/api/predict")
def predecir():
    if MODELO is None:
        return jsonify({"ok": False, "mensaje": "El modelo de IA no está disponible en este momento. Intenta más tarde."}), 503
    datos = request.get_json(silent=True)
    if datos is None:
        return jsonify({"ok": False, "mensaje": "No se recibieron datos o el formato no es JSON."}), 400

    limpios, errores = validar(datos)
    if errores:
        return jsonify({"ok": False, "mensaje": "Revisa los campos marcados.", "errores": errores}), 422

    try:
        fila = {f: limpios[f] for f in FEATURES}
        prob = float(MODELO.predict_proba(pd.DataFrame([fila])[FEATURES])[0, 1])
        nivel = "alto" if prob >= 0.6 else "medio" if prob >= 0.3 else "bajo"
        factores = explicar(fila, prob)
        recomendaciones = [RECOMENDACION[x["factor"]] for x in factores]
        if not recomendaciones:
            recomendaciones = ["Mantener el seguimiento habitual y reconocer el buen desempeño del estudiante."]
        return jsonify({
            "ok": True,
            "probabilidad": round(prob * 100, 1),
            "nivel": nivel,
            "factores": factores,
            "recomendaciones": recomendaciones,
            "mensaje": "Análisis completado correctamente.",
        })
    except Exception:
        app.logger.exception("Error al predecir")
        return jsonify({"ok": False, "mensaje": "Ocurrió un error al procesar la predicción."}), 500


@app.errorhandler(404)
def no_encontrado(_):
    return jsonify({"ok": False, "mensaje": "Recurso no encontrado."}), 404


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
