# Alerta Temprana: prevención del abandono escolar con IA

Aplicación web inteligente que estima el riesgo de abandono escolar de un estudiante de bachillerato con un modelo **Random Forest**, explica qué factores influyen y sugiere acciones de apoyo.

## Estructura

```
alerta-temprana/
├── app.py               # Backend (Flask): API REST + validación + modelo
├── train_model.py       # Entrena y guarda el modelo de IA
├── requirements.txt     # Dependencias
├── Procfile             # Arranque para despliegue en la nube
├── model/
│   └── modelo_abandono.joblib
├── static/              # Frontend
│   ├── index.html       # Pantallas: inicio, cómo funciona, módulo de análisis
│   ├── styles.css       # Estilos + diseño adaptable (móvil)
│   └── app.js           # Validación, llamada a la API, resultados y mensajes
└── capturas/            # Capturas de las pantallas
```

## Cómo ejecutarlo

```bash
pip install -r requirements.txt
python train_model.py      # crea model/modelo_abandono.joblib
python app.py              # abre http://localhost:5000
```

## API

`POST /api/predict` (JSON)

```json
{ "promedio": 6.4, "materias_reprobadas": 3, "asistencia": 68, "semestre": 3,
  "edad": 17, "nivel_socioeconomico": 0, "trabaja": 1, "horas_trabajo": 30,
  "tiempo_traslado": 75, "apoyo_familiar": 0, "beca": 0 }
```

Respuesta 200:

```json
{ "ok": true, "probabilidad": 98.2, "nivel": "alto",
  "factores": [{"descripcion": "Promedio general bajo", "impacto": 26.1}, ...],
  "recomendaciones": ["Canalizar a asesorías académicas...", ...] }
```

Errores: `400` sin datos / no JSON · `422` campos inválidos (con detalle por campo) · `500` error interno · `503` modelo no disponible.

`GET /api/health` indica si el modelo está cargado.

## Despliegue en la nube (ej. Render)

1. Subir el proyecto a GitHub (incluyendo `model/modelo_abandono.joblib`).
2. En Render: *New → Web Service* y conectar el repositorio.
3. Build command: `pip install -r requirements.txt`
4. Start command: `gunicorn app:app`

## Nota sobre los datos

El modelo del prototipo se entrena con **datos sintéticos** generados en `train_model.py`, para no usar información personal real. En la versión final debe reentrenarse con datos reales anonimizados o con el dataset público *Predict Students' Dropout and Academic Success* (UCI).
