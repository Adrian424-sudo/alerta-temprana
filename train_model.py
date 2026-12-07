"""
Entrena el modelo de IA (Random Forest) que estima el riesgo de abandono escolar.

NOTA: para que el prototipo funcione sin datos personales reales, este script
genera un conjunto de datos SINTÉTICO con relaciones realistas entre las
variables. En la versión final se debe sustituir por datos reales anonimizados
de la escuela o por el dataset público "Predict Students' Dropout and Academic
Success" (UCI Machine Learning Repository).

Uso:  python train_model.py
Salida: model/modelo_abandono.joblib
"""
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score

FEATURES = [
    "promedio", "materias_reprobadas", "asistencia", "edad", "semestre",
    "trabaja", "horas_trabajo", "nivel_socioeconomico", "tiempo_traslado",
    "apoyo_familiar", "beca",
]

rng = np.random.default_rng(42)


def generar_datos(n=6000):
    semestre = rng.integers(1, 7, n)
    edad = np.clip(14 + semestre // 2 + rng.integers(0, 4, n), 14, 22)
    nivel = rng.choice([0, 1, 2], n, p=[0.45, 0.4, 0.15])  # 0 bajo, 1 medio, 2 alto
    trabaja = (rng.random(n) < 0.15 + 0.15 * (nivel == 0) + 0.03 * (edad - 15)).astype(int)
    horas = np.where(trabaja == 1, rng.integers(5, 41, n), 0)
    apoyo = (rng.random(n) < 0.55 + 0.15 * nivel).astype(int)
    beca = (rng.random(n) < 0.6).astype(int)
    traslado = np.clip(rng.gamma(2.2, 18, n), 5, 180).round()
    asistencia = np.clip(rng.normal(88 - 6 * trabaja - 0.06 * traslado + 4 * apoyo, 9, n), 30, 100).round()
    promedio = np.clip(rng.normal(6.2 + 0.03 * asistencia + 0.4 * apoyo - 0.02 * horas, 0.9, n), 5, 10).round(1)
    reprobadas = np.clip(rng.poisson(np.maximum(0.1, (8.3 - promedio) * 1.1)), 0, 10)

    logit = (
        -2.3
        + 0.55 * reprobadas
        - 0.9 * (promedio - 7.5)
        - 0.06 * (asistencia - 85)
        + 0.12 * (edad - 16)
        + 0.6 * trabaja + 0.03 * horas
        - 0.45 * nivel
        + 0.008 * traslado
        - 0.7 * apoyo
        - 0.4 * beca
    )
    p = 1 / (1 + np.exp(-logit))
    abandono = (rng.random(n) < p).astype(int)

    return pd.DataFrame({
        "promedio": promedio, "materias_reprobadas": reprobadas, "asistencia": asistencia,
        "edad": edad, "semestre": semestre, "trabaja": trabaja, "horas_trabajo": horas,
        "nivel_socioeconomico": nivel, "tiempo_traslado": traslado,
        "apoyo_familiar": apoyo, "beca": beca, "abandono": abandono,
    })


def main():
    df = generar_datos()
    X, y = df[FEATURES], df["abandono"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    base = LogisticRegression(max_iter=2000).fit(X_tr, y_tr)
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=5,
        class_weight="balanced", random_state=42, n_jobs=-1,
    ).fit(X_tr, y_tr)

    for nombre, m in [("Regresión logística (base)", base), ("Random Forest", rf)]:
        pred, prob = m.predict(X_te), m.predict_proba(X_te)[:, 1]
        print(f"{nombre:28s} exactitud={accuracy_score(y_te, pred):.3f} "
              f"recall={recall_score(y_te, pred):.3f} AUC={roc_auc_score(y_te, prob):.3f}")

    os.makedirs("model", exist_ok=True)
    joblib.dump({"modelo": rf, "features": FEATURES, "version": "1.0"}, "model/modelo_abandono.joblib")
    print("Modelo guardado en model/modelo_abandono.joblib")


if __name__ == "__main__":
    main()
