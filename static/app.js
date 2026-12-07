// Lógica del frontend: validación, comunicación con la API y despliegue de resultados.
const API_URL = "/api/predict";
const TIMEOUT_MS = 15000;

const form = document.getElementById("form");
const btnAnalizar = document.getElementById("btnAnalizar");
const toast = document.getElementById("toast");
const vistas = {
  vacio: document.getElementById("resVacio"),
  cargando: document.getElementById("resCargando"),
  contenido: document.getElementById("resContenido"),
};

const REGLAS = {
  promedio: [0, 10, "Promedio general"],
  materias_reprobadas: [0, 15, "Materias reprobadas"],
  asistencia: [0, 100, "Asistencia"],
  semestre: [1, 6, "Semestre"],
  edad: [13, 30, "Edad"],
  nivel_socioeconomico: [0, 2, "Nivel socioeconómico"],
  trabaja: [0, 1, "¿Trabaja?"],
  horas_trabajo: [0, 60, "Horas de trabajo"],
  tiempo_traslado: [0, 240, "Tiempo de traslado"],
  apoyo_familiar: [0, 1, "Apoyo familiar"],
  beca: [0, 1, "¿Tiene beca?"],
};

const EJEMPLO = {
  promedio: 6.4, materias_reprobadas: 3, asistencia: 68, semestre: 3, edad: 17,
  nivel_socioeconomico: 0, trabaja: 1, horas_trabajo: 30, tiempo_traslado: 75,
  apoyo_familiar: 0, beca: 0,
};

// ---------- Utilidades de interfaz ----------
function mostrarToast(texto, tipo = "info") {
  toast.textContent = texto;
  toast.className = `toast ${tipo}`;
  clearTimeout(mostrarToast.t);
  mostrarToast.t = setTimeout(() => toast.classList.add("hidden"), 4500);
}

function mostrarVista(nombre) {
  Object.entries(vistas).forEach(([k, el]) => el.classList.toggle("hidden", k !== nombre));
}

function marcarError(campo, mensaje) {
  const control = form.elements[campo];
  if (!control) return;
  const label = control.closest("label");
  label.classList.add("invalid");
  label.querySelector(".err").textContent = mensaje;
}

function limpiarErrores() {
  form.querySelectorAll("label").forEach((l) => {
    l.classList.remove("invalid");
    const e = l.querySelector(".err");
    if (e) e.textContent = "";
  });
}

// ---------- Validación en el navegador ----------
function leerYValidar() {
  const datos = {};
  let valido = true;
  for (const [campo, [min, max, etiqueta]] of Object.entries(REGLAS)) {
    const valor = form.elements[campo].value.trim();
    if (valor === "") { marcarError(campo, "Campo obligatorio"); valido = false; continue; }
    const n = Number(valor);
    if (Number.isNaN(n)) { marcarError(campo, "Debe ser un número"); valido = false; continue; }
    if (n < min || n > max) { marcarError(campo, `${etiqueta}: entre ${min} y ${max}`); valido = false; continue; }
    datos[campo] = n;
  }
  if (valido && datos.trabaja === 0 && datos.horas_trabajo > 0) {
    marcarError("horas_trabajo", "Si no trabaja, debe ser 0");
    valido = false;
  }
  return valido ? datos : null;
}

// ---------- Comunicación con el modelo (API REST) ----------
async function consultarModelo(datos) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  try {
    const resp = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(datos),
      signal: controller.signal,
    });
    const json = await resp.json().catch(() => ({ ok: false, mensaje: "Respuesta inválida del servidor." }));
    return { status: resp.status, ...json };
  } finally {
    clearTimeout(timer);
  }
}

// ---------- Mostrar resultados ----------
function pintarResultado(r) {
  const colores = { bajo: "var(--low)", medio: "var(--mid)", alto: "var(--high)" };
  const gauge = document.getElementById("gauge");
  gauge.style.setProperty("--p", r.probabilidad);
  gauge.style.setProperty("--c", colores[r.nivel]);
  document.getElementById("resProb").textContent = `${r.probabilidad}%`;
  const badge = document.getElementById("resNivel");
  badge.textContent = `Riesgo ${r.nivel}`;
  badge.className = `badge ${r.nivel}`;

  const ulF = document.getElementById("resFactores");
  ulF.innerHTML = "";
  if (r.factores.length === 0) {
    ulF.innerHTML = "<li>No se detectaron factores de riesgo relevantes.</li>";
  }
  const max = Math.max(...r.factores.map((f) => f.impacto), 1);
  r.factores.forEach((f) => {
    const li = document.createElement("li");
    li.innerHTML = `${f.descripcion} <strong>(+${f.impacto} pts)</strong><div class="bar"><span style="width:${(f.impacto / max) * 100}%"></span></div>`;
    ulF.appendChild(li);
  });

  const olR = document.getElementById("resRecs");
  olR.innerHTML = "";
  r.recomendaciones.forEach((t) => {
    const li = document.createElement("li");
    li.textContent = t;
    olR.appendChild(li);
  });
  mostrarVista("contenido");
}

// ---------- Eventos ----------
form.addEventListener("submit", async (e) => {
  e.preventDefault();
  limpiarErrores();
  const datos = leerYValidar();
  if (!datos) {
    mostrarToast("⚠️ Revisa los campos marcados en rojo.", "error");
    form.querySelector(".invalid input, .invalid select")?.focus();
    return;
  }

  btnAnalizar.disabled = true;
  btnAnalizar.textContent = "Analizando…";
  mostrarVista("cargando");
  try {
    const r = await consultarModelo(datos);
    if (r.ok) {
      pintarResultado(r);
      mostrarToast("✅ Análisis completado correctamente.", "success");
      if (window.innerWidth < 900) document.getElementById("resultado").scrollIntoView({ behavior: "smooth" });
    } else {
      if (r.errores) Object.entries(r.errores).forEach(([c, m]) => marcarError(c, m));
      mostrarVista("vacio");
      mostrarToast(`❌ ${r.mensaje || "No fue posible completar el análisis."}`, "error");
    }
  } catch (err) {
    mostrarVista("vacio");
    const msg = err.name === "AbortError"
      ? "El modelo tardó demasiado en responder. Intenta de nuevo."
      : "No hay conexión con el servidor. Verifica tu internet.";
    mostrarToast(`❌ ${msg}`, "error");
  } finally {
    btnAnalizar.disabled = false;
    btnAnalizar.textContent = "Analizar riesgo";
  }
});

form.addEventListener("reset", () => {
  limpiarErrores();
  mostrarVista("vacio");
  mostrarToast("Formulario limpio.", "info");
});

form.addEventListener("input", (e) => {
  const label = e.target.closest("label");
  if (label?.classList.contains("invalid")) {
    label.classList.remove("invalid");
    label.querySelector(".err").textContent = "";
  }
});

document.getElementById("btnEjemplo").addEventListener("click", () => {
  limpiarErrores();
  Object.entries(EJEMPLO).forEach(([k, v]) => (form.elements[k].value = v));
  mostrarToast("Datos de ejemplo cargados.", "info");
});

// Menú en móviles
const menuBtn = document.getElementById("menuBtn");
const menu = document.getElementById("menu");
menuBtn.addEventListener("click", () => {
  const abierto = menu.classList.toggle("open");
  menuBtn.setAttribute("aria-expanded", abierto);
});
menu.querySelectorAll("a").forEach((a) => a.addEventListener("click", () => menu.classList.remove("open")));

// Estado de la conexión con el modelo al cargar la página
(async () => {
  const s = document.getElementById("apiStatus");
  try {
    const r = await (await fetch("/api/health")).json();
    s.textContent = r.modelo_cargado ? "Modelo de IA conectado y listo" : "El modelo no está disponible";
    s.className = `status ${r.modelo_cargado ? "ok" : "fail"}`;
  } catch {
    s.textContent = "Sin conexión con el servidor";
    s.className = "status fail";
  }
})();
