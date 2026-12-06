"""API Multi-Modelo para Gestión Inteligente de Gimnasio (6 modelos + asistente LangChain).

Arrancar (desde la carpeta backend):   uvicorn app.main:app --reload --port 8000
"""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BACKEND = Path(__file__).resolve().parent.parent

try:  # permite guardar OPENAI_API_KEY en backend/.env (opcional)
    from dotenv import load_dotenv
    load_dotenv(BACKEND / ".env")
except ImportError:
    pass
MODELOS_DIR = BACKEND / "models"
FRONTEND = Path(os.getenv("FRONTEND_DIR", BACKEND.parent / "frontend"))

ml = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    ficha = json.loads((MODELOS_DIR / "metadata.json").read_text(encoding="utf-8"))
    ml["ficha"] = ficha
    ml["modelos"] = {}
    for modelo_id, info in ficha["modelos"].items():
        ml["modelos"][modelo_id] = joblib.load(MODELOS_DIR / info["archivo"])
    yield
    ml.clear()


app = FastAPI(
    title="FitData Gym · Plataforma Predictiva Multi-Modelo",
    version="3.0",
    lifespan=lifespan,
)


# -------------------- Esquemas de entrada --------------------
class EntradaAbandono(BaseModel):
    visitas_mes: float = Field(ge=0, le=31, examples=[3])
    clases_grupales_mes: int = Field(ge=0, le=30, examples=[0])
    quejas_6m: int = Field(ge=0, le=20, examples=[2])
    cuota_mensual: float = Field(ge=30, le=400, examples=[79])
    meses_antiguedad: float = Field(ge=0, le=120, examples=[4])
    edad: float = Field(ge=14, le=90, examples=[28])
    plan: Literal["Basico", "Estandar", "Premium"] = Field(examples=["Basico"])
    pago_automatico: Literal["Si", "No"] = Field(examples=["No"])
    sede: Literal["Miraflores", "Lima Centro", "Surco", "San Borja", "Los Olivos", "Callao", "Otra"] = Field(
        examples=["Miraflores"]
    )


class EntradaCuota(BaseModel):
    visitas_mes: float = Field(ge=0, le=31, examples=[12])
    clases_grupales_mes: int = Field(ge=0, le=30, examples=[4])
    quejas_6m: int = Field(ge=0, le=20, examples=[0])
    meses_antiguedad: float = Field(ge=0, le=120, examples=[10])
    edad: float = Field(ge=14, le=90, examples=[31])
    plan: Literal["Basico", "Estandar", "Premium"] = Field(examples=["Premium"])
    pago_automatico: Literal["Si", "No"] = Field(examples=["Si"])
    sede: Literal["Miraflores", "Lima Centro", "Surco", "San Borja", "Los Olivos", "Callao", "Otra"] = Field(
        examples=["Surco"]
    )


class EntradaIMC(BaseModel):
    peso_kg: float = Field(ge=35, le=200, examples=[78.5])
    talla_m: float = Field(ge=1.35, le=2.15, examples=[1.72])
    edad: float = Field(ge=14, le=90, examples=[29])
    visitas_mes: float = Field(ge=0, le=31, examples=[8])
    clases_grupales_mes: int = Field(ge=0, le=30, examples=[2])
    objetivo: Literal["Bajar de peso", "Ganar musculo", "Salud general", "Competencia"] = Field(
        examples=["Bajar de peso"]
    )
    plan: Literal["Basico", "Estandar", "Premium"] = Field(examples=["Estandar"])


class EntradaSegmento(BaseModel):
    visitas_mes: float = Field(ge=0, le=31, examples=[10])
    clases_grupales_mes: int = Field(ge=0, le=30, examples=[3])
    meses_antiguedad: float = Field(ge=0, le=120, examples=[12])
    cuota_mensual: float = Field(ge=30, le=400, examples=[119])
    edad: float = Field(ge=14, le=90, examples=[30])


class EntradaNutricion(BaseModel):
    peso_kg: float = Field(ge=35, le=200, examples=[78.5])
    talla_m: float = Field(ge=1.35, le=2.15, examples=[1.72])
    edad: float = Field(ge=14, le=90, examples=[29])
    objetivo: Literal["Bajar de peso", "Ganar musculo", "Salud general", "Competencia"] = Field(
        examples=["Bajar de peso"]
    )


class MensajeChat(BaseModel):
    mensaje: str = Field(min_length=1, max_length=500)
    session_id: str = Field(default="anonimo", max_length=64)


# -------------------- Endpoints generales --------------------
@app.get("/health")
def health():
    return {
        "estado": "ok",
        "modelos_cargados": list(ml.get("modelos", {}).keys()),
        "total_modelos": len(ml.get("modelos", {})),
    }


@app.get("/model-info")
def model_info():
    """Devuelve la ficha completa y las metricas de los 4 modelos."""
    return ml["ficha"]


# -------------------- Endpoints de los 4 modelos --------------------
@app.post("/predict/abandono-logreg")
def predict_abandono_logreg(socio: EntradaAbandono):
    info = ml["ficha"]["modelos"]["abandono_logreg"]
    X = pd.DataFrame([socio.model_dump()])[info["variables"]]
    prob = float(ml["modelos"]["abandono_logreg"].predict_proba(X)[0, 1])
    return {
        "modelo": info["nombre"],
        "abandona": prob >= 0.5,
        "probabilidad": round(prob, 4),
        "nivel_riesgo": "ALTO" if prob >= 0.6 else ("MODERADO" if prob >= 0.35 else "BAJO"),
        "metricas_modelo": info["metricas"],
    }


@app.post("/predict/abandono-rf")
def predict_abandono_rf(socio: EntradaAbandono):
    info = ml["ficha"]["modelos"]["abandono_rf"]
    X = pd.DataFrame([socio.model_dump()])[info["variables"]]
    prob = float(ml["modelos"]["abandono_rf"].predict_proba(X)[0, 1])
    return {
        "modelo": info["nombre"],
        "abandona": prob >= 0.5,
        "probabilidad": round(prob, 4),
        "nivel_riesgo": "ALTO" if prob >= 0.6 else ("MODERADO" if prob >= 0.35 else "BAJO"),
        "metricas_modelo": info["metricas"],
    }


@app.post("/predict/cuota-gbr")
def predict_cuota_gbr(socio: EntradaCuota):
    info = ml["ficha"]["modelos"]["cuota_gbr"]
    X = pd.DataFrame([socio.model_dump()])[info["variables"]]
    cuota = float(ml["modelos"]["cuota_gbr"].predict(X)[0])
    segmento = "Ticket Alto (VIP)" if cuota >= 130 else ("Ticket Medio" if cuota >= 95 else "Ticket Económico")
    return {
        "modelo": info["nombre"],
        "cuota_estimada": round(cuota, 2),
        "moneda": "S/",
        "segmento": segmento,
        "metricas_modelo": info["metricas"],
    }


@app.post("/predict/imc-dt")
def predict_imc_dt(socio: EntradaIMC):
    info = ml["ficha"]["modelos"]["imc_dt"]
    X = pd.DataFrame([socio.model_dump()])[info["variables"]]
    imc = float(ml["modelos"]["imc_dt"].predict(X)[0])
    if imc < 18.5:
        categoria = "Bajo peso"
    elif imc < 25.0:
        categoria = "Peso saludable"
    elif imc < 30.0:
        categoria = "Sobrepeso"
    else:
        categoria = "Obesidad"
    return {
        "modelo": info["nombre"],
        "imc_estimado": round(imc, 2),
        "categoria_oms": categoria,
        "metricas_modelo": info["metricas"],
    }


@app.post("/predict/segmentos-kmeans")
def predict_segmento(socio: EntradaSegmento):
    info = ml["ficha"]["modelos"]["segmentos_kmeans"]
    pipe = ml["modelos"]["segmentos_kmeans"]
    X = pd.DataFrame([socio.model_dump()])[info["variables"]]
    distancias = pipe.named_steps["km"].transform(pipe[:-1].transform(X))[0]
    seg = str(int(distancias.argmin()))
    datos = info["segmentos"][seg]
    return {
        "modelo": info["nombre"],
        "segmento": datos["nombre"],
        "distancia_centroide": round(float(distancias.min()), 3),
        "perfil_promedio": datos["perfil"],
        "socios_en_segmento": datos["socios"],
        "metricas_modelo": info["metricas"],
    }


@app.post("/predict/nutricion-svm")
def predict_nutricion(socio: EntradaNutricion):
    info = ml["ficha"]["modelos"]["nutricion_svm"]
    pipe = ml["modelos"]["nutricion_svm"]
    X = pd.DataFrame([socio.model_dump()])[info["variables"]]
    probs = pipe.predict_proba(X)[0]
    por_clase = {str(c): round(float(p), 3) for c, p in zip(pipe.classes_, probs)}
    return {
        "modelo": info["nombre"],
        "estado_nutricional": max(por_clase, key=por_clase.get),
        "probabilidades": por_clase,
        "metricas_modelo": info["metricas"],
    }


# -------------------- Asistente: LangChain (+ respaldo por reglas) --------------------
INSTRUCCIONES = (
    "Eres el asistente analítico de FitData Gym (Perú). Responde SIEMPRE en español, de forma clara y breve. "
    "Usa únicamente la información de la ficha de modelos de abajo para hablar de métricas de entrenamiento y prueba, sobreajuste, hiperparámetros, por qué se eligió cada algoritmo y variables; "
    "si no está en la ficha, dilo con honestidad en lugar de inventar. Explica con palabras simples. "
    "Si el usuario quiere una predicción, indícale que use la tarjeta del modelo correspondiente en la página.\n\n"
    "FICHA DE MODELOS:\n{contexto}"
)
HISTORIAL: dict[str, list] = {}
MAX_MENSAJES = 12  # memoria corta: ultimos 6 turnos por sesion


def obtener_llm():
    """Devuelve el modelo de lenguaje de LangChain, o None si no hay clave/paquetes."""
    if not os.getenv("OPENAI_API_KEY"):
        return None
    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        return None
    return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0.2, timeout=30)


def contexto_modelos() -> str:
    lineas = []
    for mod in ml["ficha"]["modelos"].values():
        lineas.append(
            f"- {mod['nombre']} | {mod['algoritmo']} | hiperparámetros: {mod.get('hiperparametros')} | "
            f"métricas entrenamiento: {mod.get('metricas_train')} | métricas prueba: {mod.get('metricas_test')} | "
            f"diagnóstico: {mod.get('diagnostico', {}).get('texto')} | por qué este algoritmo: {mod.get('por_que_este_algoritmo')} | "
            f"variables: {', '.join(mod['variables'])}"
        )
    return f"Dataset: {ml['ficha']['total_socios_limpios']} socios.\n" + "\n".join(lineas)


def responder_con_langchain(texto: str, session_id: str) -> str | None:
    llm = obtener_llm()
    if llm is None:
        return None
    from langchain_core.messages import AIMessage, HumanMessage
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

    prompt = ChatPromptTemplate.from_messages([
        ("system", INSTRUCCIONES),
        MessagesPlaceholder("historial"),
        ("human", "{pregunta}"),
    ])
    cadena = prompt | llm | StrOutputParser()
    historial = HISTORIAL.setdefault(session_id, [])
    respuesta = cadena.invoke({"contexto": contexto_modelos(), "historial": historial, "pregunta": texto})
    historial += [HumanMessage(content=texto), AIMessage(content=respuesta)]
    del historial[:-MAX_MENSAJES]
    return respuesta


def responder_por_reglas(texto: str) -> str:
    """Respaldo sin IA externa: respuestas fijas segun palabras clave."""
    texto = texto.lower()
    ficha = ml["ficha"]
    m = ficha["modelos"]

    if any(k in texto for k in ["metrica", "precis", "accuracy", "r2", "modelo", "desempe", "error"]):
        return (
            f"Contamos con {len(m)} modelos entrenados sobre {ficha['total_socios_limpios']} socios:\n"
            f"1) Abandono (Regresión Logística): Accuracy {m['abandono_logreg']['metricas']['Accuracy']*100:.1f}%, ROC-AUC {m['abandono_logreg']['metricas']['ROC-AUC']}.\n"
            f"2) Auditoría Retención (Random Forest): Accuracy {m['abandono_rf']['metricas']['Accuracy']*100:.1f}%, ROC-AUC {m['abandono_rf']['metricas']['ROC-AUC']}.\n"
            f"3) Cuota (Gradient Boosting): R² {m['cuota_gbr']['metricas']['R2']}, MAE S/ {m['cuota_gbr']['metricas']['MAE (S/)']}.\n"
            f"4) IMC (Árbol de Decisión): R² {m['imc_dt']['metricas']['R2']}, MAE {m['imc_dt']['metricas']['MAE (IMC)']}.\n"
            f"5) Segmentación (K-Means): Silhouette {m['segmentos_kmeans']['metricas']['Silhouette (test)']}.\n"
            f"6) Estado nutricional (SVM): Accuracy {m['nutricion_svm']['metricas']['Accuracy']*100:.1f}%."
        )
    if any(k in texto for k in ["abandono", "fuga", "cancel", "retencion", "retención", "queja"]):
        return "Según los modelos de abandono, los factores que más pesan son: pocas visitas al mes, 2 o más quejas en 6 meses y no tener débito automático."
    if any(k in texto for k in ["segment", "cluster", "grupo"]):
        return "El Modelo 5 (K-Means) agrupa a los socios en 4 segmentos según asistencia, antigüedad, edad y cuota. Pruébalo en su tarjeta."
    if any(k in texto for k in ["plan", "precio", "cuota", "tarifa", "sede"]):
        return f"Operamos en 6 sedes con planes Básico (~S/ 79), Estándar (~S/ 109-119) y Premium (~S/ 149+). El Modelo 3 estima la tarifa con R² {m['cuota_gbr']['metricas']['R2']}."
    if any(k in texto for k in ["imc", "peso", "salud", "rutina", "objetivo", "nutri"]):
        return "El Modelo 4 estima el IMC y el Modelo 6 clasifica el estado nutricional (Bajo peso, Saludable, Sobrepeso, Obesidad) a partir de peso, talla, edad y objetivo."
    return "Soy el asistente analítico de FitData Gym. Pregúntame por las métricas de los 6 modelos, abandono, tarifas, segmentos o IMC."


@app.post("/chat")
def chat_asistente(req: MensajeChat):
    """Asistente FitData: usa LangChain (OpenAI) si hay OPENAI_API_KEY; si no, respuestas por reglas."""
    try:
        respuesta = responder_con_langchain(req.mensaje, req.session_id)
        if respuesta:
            return {"respuesta": respuesta, "motor": "langchain"}
    except Exception as exc:  # clave invalida, sin saldo, sin internet...
        return {"respuesta": responder_por_reglas(req.mensaje) + "\n\n(Modo respaldo: no se pudo usar LangChain.)",
                "motor": "reglas", "aviso": type(exc).__name__}
    return {"respuesta": responder_por_reglas(req.mensaje), "motor": "reglas"}


if FRONTEND.exists():
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
