"""Entrena los 4 modelos predictivos del gimnasio y guarda sus artefactos y metricas en backend/models/.

Uso (desde la carpeta backend):   python train.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    silhouette_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

# ---------- Rutas ----------
RAIZ = Path(__file__).parent
DATOS = RAIZ / "data" / "gimnasio_socios.csv"
SALIDA = RAIZ / "models"


def limpiar(df: pd.DataFrame) -> pd.DataFrame:
    """Limpieza integral de gimnasio_socios.csv: duplicados, texto, formatos y valores atipicos."""
    df = df.drop_duplicates(subset="id_socio").copy()

    df["plan"] = (
        df["plan"].astype(str).str.strip().str.lower()
        .str.replace("á", "a").str.replace("é", "e")
        .map({"basico": "Basico", "estandar": "Estandar", "premium": "Premium"})
    )
    df["pago_automatico"] = (
        df["pago_automatico"].astype(str).str.strip().str.lower()
        .map({"si": "Si", "sí": "Si", "s": "Si", "no": "No", "n": "No"})
    )

    sede_clean = (
        df["sede"].astype(str).str.strip().str.lower()
        .str.replace("á", "a").str.replace("é", "e").str.replace("í", "i").str.replace("ó", "o")
    )
    mapa_sede = {
        "miraflores": "Miraflores",
        "lima centro": "Lima Centro",
        "surco": "Surco",
        "san borja": "San Borja",
        "los olivos": "Los Olivos",
        "callao": "Callao",
    }
    df["sede"] = sede_clean.map(mapa_sede).fillna("Otra")

    obj_clean = (
        df["objetivo"].astype(str).str.strip().str.lower()
        .str.replace("ú", "u").str.replace("ó", "o").str.replace("á", "a")
    )
    mapa_obj = {
        "bajar de peso": "Bajar de peso",
        "ganar musculo": "Ganar musculo",
        "salud general": "Salud general",
        "competencia": "Competencia",
    }
    df["objetivo"] = obj_clean.map(mapa_obj)

    df["cuota_mensual"] = pd.to_numeric(
        df["cuota_mensual"].astype(str).str.replace("S/", "", regex=False).str.strip(),
        errors="coerce",
    )

    rangos = {
        "edad": (14, 90),
        "visitas_mes": (0, 31),
        "clases_grupales_mes": (0, 30),
        "quejas_6m": (0, 20),
        "cuota_mensual": (30, 400),
        "meses_antiguedad": (0, 120),
        "peso_kg": (35, 200),
        "talla_m": (1.35, 2.15),
        "imc": (14, 55),
    }
    for columna, (minimo, maximo) in rangos.items():
        df.loc[~df[columna].between(minimo, maximo), columna] = np.nan

    mask_imc = df["imc"].isna() & df["peso_kg"].notna() & df["talla_m"].notna()
    df.loc[mask_imc, "imc"] = (df.loc[mask_imc, "peso_kg"] / (df.loc[mask_imc, "talla_m"] ** 2)).round(1)
    return df


def crear_preprocesador(numericas: list[str], categoricas: list[str]) -> ColumnTransformer:
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), numericas),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]), categoricas),
    ])


def err_clas(pipe, X_tr, y_tr, X_te, y_te) -> dict:
    """Error de entrenamiento y de test para clasificadores (1 - accuracy)."""
    return {
        "metrica": "Error de clasificación (1 − Accuracy)",
        "entrenamiento": round(1 - float(accuracy_score(y_tr, pipe.predict(X_tr))), 4),
        "test": round(1 - float(accuracy_score(y_te, pipe.predict(X_te))), 4),
    }


def err_reg(pipe, X_tr, y_tr, X_te, y_te, unidad: str = "") -> dict:
    """Error de entrenamiento y de test para regresores (RMSE)."""
    return {
        "metrica": f"RMSE {unidad}".strip(),
        "entrenamiento": round(float(root_mean_squared_error(y_tr, pipe.predict(X_tr))), 4),
        "test": round(float(root_mean_squared_error(y_te, pipe.predict(X_te))), 4),
    }


def m_clas(pipe, X, y, binario: bool) -> dict:
    """Metricas de un clasificador sobre (X, y): se usa igual para entrenamiento y prueba."""
    pred = pipe.predict(X)
    if binario:
        return {
            "Accuracy": round(float(accuracy_score(y, pred)), 4),
            "ROC-AUC": round(float(roc_auc_score(y, pipe.predict_proba(X)[:, 1])), 4),
            "F1-Score": round(float(f1_score(y, pred)), 4),
        }
    return {
        "Accuracy": round(float(accuracy_score(y, pred)), 4),
        "F1 (macro)": round(float(f1_score(y, pred, average="macro")), 4),
    }


def m_reg(pipe, X, y, u: str) -> dict:
    pred = pipe.predict(X)
    return {
        "R2": round(float(r2_score(y, pred)), 4),
        f"MAE ({u})": round(float(mean_absolute_error(y, pred)), 2),
        f"RMSE ({u})": round(float(root_mean_squared_error(y, pred)), 2),
    }


def hiperparametros(estimador, claves: list[str]) -> dict:
    params = estimador.get_params()
    return {k: params[k] for k in claves if k in params}


def completar(ficha: dict, m_train: dict, m_test: dict, hp: dict, por_que: str, brecha: float, umbral: float, detalle: str) -> None:
    """Agrega a la ficha: metricas train/test, hiperparametros, justificacion y diagnostico de sobreajuste."""
    sobreajuste = brecha > umbral
    ficha["metricas_train"] = m_train
    ficha["metricas_test"] = m_test
    ficha["hiperparametros"] = hp
    ficha["por_que_este_algoritmo"] = por_que
    ficha["diagnostico"] = {
        "estado": "alerta" if sobreajuste else "ok",
        "texto": ("⚠️ Posible sobreajuste: " if sobreajuste else "✅ Sin sobreajuste notable: ") + detalle,
    }


def main() -> None:
    df = limpiar(pd.read_csv(DATOS))
    SALIDA.mkdir(exist_ok=True)
    catalogo_modelos = {}

    # -------------------------------------------------------------------------
    # MODELO 1: Clasificacion Lineal (Regresion Logistica) - Riesgo de Abandono
    # -------------------------------------------------------------------------
    m1_num = ["visitas_mes", "clases_grupales_mes", "quejas_6m", "cuota_mensual", "meses_antiguedad", "edad"]
    m1_cat = ["plan", "pago_automatico", "sede"]
    X1, y1 = df[m1_num + m1_cat], df["abandono"]
    X1_tr, X1_te, y1_tr, y1_te = train_test_split(X1, y1, test_size=0.3, random_state=42, stratify=y1)

    pipe1 = Pipeline([
        ("pre", crear_preprocesador(m1_num, m1_cat)),
        ("modelo", LogisticRegression(max_iter=1000)),
    ]).fit(X1_tr, y1_tr)
    y1_pred = pipe1.predict(X1_te)
    y1_prob = pipe1.predict_proba(X1_te)[:, 1]

    joblib.dump(pipe1, SALIDA / "modelo_abandono_logreg.joblib")
    catalogo_modelos["abandono_logreg"] = {
        "id": "abandono_logreg",
        "nombre": "Modelo 1 · Riesgo de Abandono (Regresión Logística)",
        "tipo": "Clasificación Binaria",
        "algoritmo": "LogisticRegression",
        "descripcion": "Estima la probabilidad base de deserción de un socio a partir de su asistencia, quejas y modalidad de pago.",
        "archivo": "modelo_abandono_logreg.joblib",
        "variables": m1_num + m1_cat,
        "metricas": {
            "Accuracy": round(float(accuracy_score(y1_te, y1_pred)), 4),
            "ROC-AUC": round(float(roc_auc_score(y1_te, y1_prob)), 4),
            "F1-Score": round(float(f1_score(y1_te, y1_pred)), 4),
        },
        "registros_entrenamiento": int(len(X1_tr)),
        "registros_prueba": int(len(X1_te)),
    }

    # -------------------------------------------------------------------------
    # MODELO 2: Clasificacion Ensamble (Random Forest) - Riesgo de Abandono
    # -------------------------------------------------------------------------
    pipe2 = Pipeline([
        ("pre", crear_preprocesador(m1_num, m1_cat)),
        ("modelo", RandomForestClassifier(n_estimators=150, max_depth=7, random_state=42)),
    ]).fit(X1_tr, y1_tr)
    y2_pred = pipe2.predict(X1_te)
    y2_prob = pipe2.predict_proba(X1_te)[:, 1]

    joblib.dump(pipe2, SALIDA / "modelo_abandono_rf.joblib")
    catalogo_modelos["abandono_rf"] = {
        "id": "abandono_rf",
        "nombre": "Modelo 2 · Auditoría de Retención (Random Forest)",
        "tipo": "Clasificación por Árboles",
        "algoritmo": "RandomForestClassifier (150 árboles)",
        "descripcion": "Captura interacciones no lineales entre sede, plan y hábitos de uso para validar alertas de fuga.",
        "archivo": "modelo_abandono_rf.joblib",
        "variables": m1_num + m1_cat,
        "metricas": {
            "Accuracy": round(float(accuracy_score(y1_te, y2_pred)), 4),
            "ROC-AUC": round(float(roc_auc_score(y1_te, y2_prob)), 4),
            "F1-Score": round(float(f1_score(y1_te, y2_pred)), 4),
        },
        "registros_entrenamiento": int(len(X1_tr)),
        "registros_prueba": int(len(X1_te)),
    }

    # -------------------------------------------------------------------------
    # MODELO 3: Regresion Boosting (Gradient Boosting) - Cuota Mensual Esperada
    # -------------------------------------------------------------------------
    df_c = df.dropna(subset=["cuota_mensual"]).copy()
    m3_num = ["visitas_mes", "clases_grupales_mes", "quejas_6m", "meses_antiguedad", "edad"]
    m3_cat = ["plan", "pago_automatico", "sede"]
    X3, y3 = df_c[m3_num + m3_cat], df_c["cuota_mensual"]
    X3_tr, X3_te, y3_tr, y3_te = train_test_split(X3, y3, test_size=0.3, random_state=42)

    pipe3 = Pipeline([
        ("pre", crear_preprocesador(m3_num, m3_cat)),
        ("modelo", GradientBoostingRegressor(n_estimators=120, max_depth=4, random_state=42)),
    ]).fit(X3_tr, y3_tr)
    y3_pred = pipe3.predict(X3_te)

    joblib.dump(pipe3, SALIDA / "modelo_cuota_gbr.joblib")
    catalogo_modelos["cuota_gbr"] = {
        "id": "cuota_gbr",
        "nombre": "Modelo 3 · Estimación de Ticket / Cuota Mensual (Boosting)",
        "tipo": "Regresión (Gradient Boosting)",
        "algoritmo": "GradientBoostingRegressor",
        "descripcion": "Calcula la tarifa mensual óptima (en S/) según el perfil de consumo, plan contratado y sede.",
        "archivo": "modelo_cuota_gbr.joblib",
        "variables": m3_num + m3_cat,
        "metricas": {
            "R2": round(float(r2_score(y3_te, y3_pred)), 4),
            "MAE (S/)": round(float(mean_absolute_error(y3_te, y3_pred)), 2),
            "RMSE (S/)": round(float(root_mean_squared_error(y3_te, y3_pred)), 2),
        },
        "registros_entrenamiento": int(len(X3_tr)),
        "registros_prueba": int(len(X3_te)),
    }

    # -------------------------------------------------------------------------
    # MODELO 4: Arbol de Decision Regresor - Estimacion de IMC y Perfil Fisico
    # -------------------------------------------------------------------------
    df_i = df.dropna(subset=["imc", "peso_kg", "talla_m"]).copy()
    m4_num = ["peso_kg", "talla_m", "edad", "visitas_mes", "clases_grupales_mes"]
    m4_cat = ["objetivo", "plan"]
    X4, y4 = df_i[m4_num + m4_cat], df_i["imc"]
    X4_tr, X4_te, y4_tr, y4_te = train_test_split(X4, y4, test_size=0.3, random_state=42)

    pipe4 = Pipeline([
        ("pre", crear_preprocesador(m4_num, m4_cat)),
        ("modelo", DecisionTreeRegressor(max_depth=6, random_state=42)),
    ]).fit(X4_tr, y4_tr)
    y4_pred = pipe4.predict(X4_te)

    joblib.dump(pipe4, SALIDA / "modelo_imc_dt.joblib")
    catalogo_modelos["imc_dt"] = {
        "id": "imc_dt",
        "nombre": "Modelo 4 · Evaluación de IMC y Perfil Físico (Árbol de Decisión)",
        "tipo": "Regresión (Decision Tree)",
        "algoritmo": "DecisionTreeRegressor (profundidad 6)",
        "descripcion": "Predice el Índice de Masa Corporal (IMC) y clasifica el estado nutricional para orientar rutinas.",
        "archivo": "modelo_imc_dt.joblib",
        "variables": m4_num + m4_cat,
        "metricas": {
            "R2": round(float(r2_score(y4_te, y4_pred)), 4),
            "MAE (IMC)": round(float(mean_absolute_error(y4_te, y4_pred)), 2),
            "RMSE (IMC)": round(float(root_mean_squared_error(y4_te, y4_pred)), 2),
        },
        "registros_entrenamiento": int(len(X4_tr)),
        "registros_prueba": int(len(X4_te)),
    }

    # -------------------------------------------------------------------------
    # MODELO 5: Clustering (K-Means) - Segmentacion de socios
    # -------------------------------------------------------------------------
    m5_num = ["visitas_mes", "clases_grupales_mes", "meses_antiguedad", "cuota_mensual", "edad"]
    X5 = df[m5_num]
    X5_tr, X5_te = train_test_split(X5, test_size=0.3, random_state=42)
    pipe5 = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("km", KMeans(n_clusters=4, n_init=10, random_state=42)),
    ]).fit(X5_tr)

    def dist_centroide(X):
        Z = pipe5[:-1].transform(X)
        return float(pipe5.named_steps["km"].transform(Z).min(axis=1).mean())

    Z5_tr = pipe5[:-1].transform(X5_tr)
    Z5_te = pipe5[:-1].transform(X5_te)
    etiq_tr = pipe5.named_steps["km"].labels_
    etiq_te = pipe5.named_steps["km"].predict(Z5_te)

    # Perfil de cada segmento (promedios en unidades originales) y nombre descriptivo
    perfil = X5_tr.assign(seg=etiq_tr).groupby("seg").mean().round(1)
    media_g, desv_g = X5_tr.mean(), X5_tr.std()
    textos = {
        ("visitas_mes", 1): "Muy asiduos (muchas visitas)",
        ("visitas_mes", -1): "Poco asiduos (pocas visitas)",
        ("clases_grupales_mes", 1): "Amantes de clases grupales",
        ("clases_grupales_mes", -1): "Sin clases grupales",
        ("meses_antiguedad", 1): "Socios antiguos",
        ("meses_antiguedad", -1): "Socios nuevos",
        ("cuota_mensual", 1): "Ticket alto (planes premium)",
        ("cuota_mensual", -1): "Ticket económico",
        ("edad", 1): "Socios de mayor edad",
        ("edad", -1): "Socios jóvenes",
    }
    segmentos = {}
    for seg, fila in perfil.iterrows():
        z = (fila - media_g) / desv_g          # que tan distinto es el segmento del promedio general
        rasgo = z.abs().idxmax()               # variable que mas lo distingue
        segmentos[str(int(seg))] = {
            "nombre": f"Segmento {int(seg) + 1}: {textos[(rasgo, 1 if z[rasgo] > 0 else -1)]}",
            "perfil": {k: float(v) for k, v in fila.items()},
            "socios": int((etiq_tr == seg).sum()),
        }

    joblib.dump(pipe5, SALIDA / "modelo_segmentos_kmeans.joblib")
    catalogo_modelos["segmentos_kmeans"] = {
        "id": "segmentos_kmeans",
        "nombre": "Modelo 5 · Segmentación de Socios (K-Means)",
        "tipo": "Clustering (No supervisado)",
        "algoritmo": "KMeans (4 clústeres)",
        "descripcion": "Agrupa a los socios en 4 segmentos según su asistencia, antigüedad, edad y cuota para orientar campañas.",
        "archivo": "modelo_segmentos_kmeans.joblib",
        "variables": m5_num,
        "metricas": {
            "Silhouette (test)": round(float(silhouette_score(Z5_te, etiq_te)), 4),
            "Inercia por socio": round(float(pipe5.named_steps["km"].inertia_ / len(X5_tr)), 4),
        },
        "segmentos": segmentos,
        "registros_entrenamiento": int(len(X5_tr)),
        "registros_prueba": int(len(X5_te)),
    }

    # -------------------------------------------------------------------------
    # MODELO 6: Clasificacion multiclase (SVM) - Estado nutricional
    # -------------------------------------------------------------------------
    df_n = df.dropna(subset=["peso_kg", "talla_m"]).copy()
    imc_calc = df_n["peso_kg"] / (df_n["talla_m"] ** 2)
    df_n["estado_nutricional"] = pd.cut(
        imc_calc, bins=[0, 18.5, 25.0, 30.0, 100], right=False,
        labels=["Bajo peso", "Peso saludable", "Sobrepeso", "Obesidad"],
    ).astype(str)
    m6_num = ["peso_kg", "talla_m", "edad"]
    m6_cat = ["objetivo"]
    X6, y6 = df_n[m6_num + m6_cat], df_n["estado_nutricional"]
    X6_tr, X6_te, y6_tr, y6_te = train_test_split(X6, y6, test_size=0.3, random_state=42, stratify=y6)
    pipe6 = Pipeline([
        ("pre", crear_preprocesador(m6_num, m6_cat)),
        ("modelo", SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42)),
    ]).fit(X6_tr, y6_tr)
    y6_pred = pipe6.predict(X6_te)

    joblib.dump(pipe6, SALIDA / "modelo_nutricion_svm.joblib")
    catalogo_modelos["nutricion_svm"] = {
        "id": "nutricion_svm",
        "nombre": "Modelo 6 · Clasificación del Estado Nutricional (SVM)",
        "tipo": "Clasificación Multiclase (SVM)",
        "algoritmo": "SVC (kernel RBF, C=10)",
        "descripcion": "Clasifica al socio en Bajo peso, Peso saludable, Sobrepeso u Obesidad con una frontera curva (kernel RBF) aprendida a partir de peso, talla, edad y objetivo.",
        "archivo": "modelo_nutricion_svm.joblib",
        "variables": m6_num + m6_cat,
        "metricas": {
            "Accuracy": round(float(accuracy_score(y6_te, y6_pred)), 4),
            "F1 (macro)": round(float(f1_score(y6_te, y6_pred, average="macro")), 4),
        },
        "registros_entrenamiento": int(len(X6_tr)),
        "registros_prueba": int(len(X6_te)),
    }

    # -------------------------------------------------------------------------
    # TRAIN vs TEST, HIPERPARAMETROS y DIAGNOSTICO DE SOBREAJUSTE (los 6 modelos)
    # -------------------------------------------------------------------------
    def det_clas(tr, te):
        return f"Accuracy entrenamiento {tr['Accuracy']} vs prueba {te['Accuracy']} (brecha {(tr['Accuracy'] - te['Accuracy']) * 100:.1f} puntos)."

    def det_reg(tr, te):
        return f"R² entrenamiento {tr['R2']} vs prueba {te['R2']} (brecha {tr['R2'] - te['R2']:.3f})."

    t1, e1 = m_clas(pipe1, X1_tr, y1_tr, True), m_clas(pipe1, X1_te, y1_te, True)
    completar(catalogo_modelos["abandono_logreg"], t1, e1,
              hiperparametros(pipe1.steps[-1][1], ["C", "solver", "max_iter"]),
              "Modelo lineal: cada variable empuja el riesgo en una dirección fija. Es simple, rápido e interpretable; sirve como punto de partida cuando la relación es aproximadamente lineal.",
              t1["Accuracy"] - e1["Accuracy"], 0.05, det_clas(t1, e1))

    t2, e2 = m_clas(pipe2, X1_tr, y1_tr, True), m_clas(pipe2, X1_te, y1_te, True)
    completar(catalogo_modelos["abandono_rf"], t2, e2,
              hiperparametros(pipe2.steps[-1][1], ["n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "max_features"]),
              "Ensamble de árboles (bagging): captura interacciones no lineales entre sede, plan y hábitos, y al promediar muchos árboles reduce la varianza.",
              t2["Accuracy"] - e2["Accuracy"], 0.05, det_clas(t2, e2))

    t3, e3 = m_reg(pipe3, X3_tr, y3_tr, "S/"), m_reg(pipe3, X3_te, y3_te, "S/")
    completar(catalogo_modelos["cuota_gbr"], t3, e3,
              hiperparametros(pipe3.steps[-1][1], ["n_estimators", "learning_rate", "max_depth", "subsample"]),
              "Boosting: construye árboles en secuencia y cada uno corrige el error del anterior. Logra gran precisión en regresión con relaciones no lineales.",
              t3["R2"] - e3["R2"], 0.05, det_reg(t3, e3))

    t4, e4 = m_reg(pipe4, X4_tr, y4_tr, "IMC"), m_reg(pipe4, X4_te, y4_te, "IMC")
    completar(catalogo_modelos["imc_dt"], t4, e4,
              hiperparametros(pipe4.steps[-1][1], ["max_depth", "criterion", "min_samples_leaf"]),
              "Árbol de decisión de profundidad limitada: genera reglas del tipo 'si peso > X y talla < Y'. Es muy interpretable y la profundidad 6 evita memorizar los datos.",
              t4["R2"] - e4["R2"], 0.05, det_reg(t4, e4))

    d_tr, d_te = dist_centroide(X5_tr), dist_centroide(X5_te)
    t5 = {"Silhouette": round(float(silhouette_score(Z5_tr, etiq_tr)), 4), "Distancia media al centroide": round(d_tr, 4)}
    e5 = {"Silhouette": round(float(silhouette_score(Z5_te, etiq_te)), 4), "Distancia media al centroide": round(d_te, 4)}
    completar(catalogo_modelos["segmentos_kmeans"], t5, e5,
              hiperparametros(pipe5.named_steps["km"], ["n_clusters", "init", "n_init", "max_iter"]),
              "Aprendizaje no supervisado: no necesita etiqueta; agrupa socios parecidos. Aquí el 'error' es la distancia media de cada socio al centro de su segmento.",
              abs(d_te - d_tr) / d_tr, 0.10,
              f"distancia al centroide {d_tr:.3f} en entrenamiento vs {d_te:.3f} en prueba.")

    t6, e6 = m_clas(pipe6, X6_tr, y6_tr, False), m_clas(pipe6, X6_te, y6_te, False)
    completar(catalogo_modelos["nutricion_svm"], t6, e6,
              hiperparametros(pipe6.steps[-1][1], ["kernel", "C", "gamma", "probability"]),
              "SVM con kernel RBF: encuentra fronteras curvas entre clases. Es apropiado porque las categorías de IMC se separan por curvas no lineales de peso y talla.",
              t6["Accuracy"] - e6["Accuracy"], 0.05, det_clas(t6, e6))

    ficha_general = {
        "version_plataforma": "3.0",
        "negocio": "Gimnasio FitData Perú",
        "dataset": "gimnasio_socios.csv",
        "total_socios_limpios": int(len(df)),
        "sklearn": sklearn.__version__,
        "modelos": catalogo_modelos,
    }
    (SALIDA / "metadata.json").write_text(json.dumps(ficha_general, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(catalogo_modelos)} modelos entrenados y guardados en:", SALIDA)
    for k, v in catalogo_modelos.items():
        print(f" - {v['nombre']} -> {v['metricas']}")


if __name__ == "__main__":
    main()
