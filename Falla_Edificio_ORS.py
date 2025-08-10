import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import sqlite3  # Para conexión a DB (opcional)
from io import StringIO
import json

# Configuración de la página
st.set_page_config(
    page_title="Detección de Fallas en Edificios | Carga Multi-Formato",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.title("🏗️ Detección de Fallas Estructurales con ML")
st.markdown("Carga datos de sensores desde **CSV, Excel, JSON o SQL** y predice fallas.")

# --- Sidebar: Carga de Datos ---
st.sidebar.header("📤 Cargar Datos")
opcion_carga = st.sidebar.radio(
    "Selecciona el origen de los datos:",
    ["CSV", "Excel", "JSON", "SQLite"],
    index=0
)

df = None

# Función para generar datos sintéticos (si no se cargan datos)
def generar_datos_sinteticos():
    np.random.seed(42)
    num_muestras = 500
    data = {
        "VIBRACION_X": np.random.normal(0.5, 0.2, num_muestras),
        "VIBRACION_Y": np.random.normal(0.4, 0.15, num_muestras),
        "HUMEDAD": np.random.uniform(30, 80, num_muestras),
        "TEMPERATURA": np.random.uniform(10, 40, num_muestras),
        "GRIETAS_MM": np.random.uniform(0, 5, num_muestras),
        "CARGA_KG": np.random.uniform(1000, 5000, num_muestras),
    }
    data["FALLA"] = np.where(
        (data["GRIETAS_MM"] > 3) & (data["VIBRACION_X"] > 0.7) & (data["HUMEDAD"] > 60),
        1, 0
    )
    return pd.DataFrame(data)

# Lógica de carga por formato
if opcion_carga == "CSV":
    archivo_csv = st.sidebar.file_uploader("Sube un archivo CSV", type=["csv"])
    if archivo_csv:
        df = pd.read_csv(archivo_csv)
        st.sidebar.success("CSV cargado correctamente!")

elif opcion_carga == "Excel":
    archivo_excel = st.sidebar.file_uploader("Sube un archivo Excel", type=["xlsx", "xls"])
    if archivo_excel:
        df = pd.read_excel(archivo_excel)
        st.sidebar.success("Excel cargado correctamente!")

elif opcion_carga == "JSON":
    archivo_json = st.sidebar.file_uploader("Sube un archivo JSON", type=["json"])
    if archivo_json:
        json_data = json.load(archivo_json)
        df = pd.json_normalize(json_data)
        st.sidebar.success("JSON cargado correctamente!")

elif opcion_carga == "SQLite":
    st.sidebar.info("Ejemplo: Conexión a SQLite. Configura tu conexión.")
    db_file = st.sidebar.file_uploader("Sube tu archivo SQLite (.db)", type=["db"])
    if db_file:
        conn = sqlite3.connect(db_file)
        query = st.sidebar.text_input("Ejecuta una consulta SQL:", "SELECT * FROM sensores")
        try:
            df = pd.read_sql(query, conn)
            st.sidebar.success("Datos de SQLite cargados!")
        except Exception as e:
            st.sidebar.error(f"Error: {e}")

# Si no se cargó nada, usar datos sintéticos
if df is None:
    st.warning("Usando datos sintéticos de ejemplo. Sube tus datos arriba.")
    df = generar_datos_sinteticos()

# --- Visualización de Datos ---
st.subheader("📊 Datos Cargados")
st.write(f"Filas: {df.shape[0]}, Columnas: {df.shape[1]}")
st.dataframe(df.head())

# Selector de columnas para el target
columnas = df.columns.tolist()
target_col = st.selectbox("Selecciona la columna objetivo (FALLA):", columnas, index=len(columnas)-1)

# --- Análisis Exploratorio ---
st.subheader("🔍 Análisis Exploratorio")
if st.checkbox("Mostrar estadísticas descriptivas"):
    st.write(df.describe())

if st.checkbox("Mostrar correlaciones"):
    fig, ax = plt.subplots()
    sns.heatmap(df.corr(), annot=True, ax=ax)
    st.pyplot(fig)

# --- Entrenamiento del Modelo ---
st.subheader("🤖 Modelo de Detección de Fallas")
if st.button("Entrenar Modelo"):
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    st.success("Modelo entrenado!")
    st.write(f"**Precisión:** {accuracy_score(y_test, y_pred):.2f}")
    st.write("**Reporte de Clasificación:**")
    st.code(classification_report(y_test, y_pred))
    
    # Matriz de confusión
    st.write("**Matriz de Confusión:**")
    conf_mat = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots()
    sns.heatmap(conf_mat, annot=True, fmt="d", ax=ax)
    st.pyplot(fig)
    
    # Guardar modelo (opcional)
    # import joblib
    # joblib.dump(model, "modelo_fallas.pkl")

# --- Predicción en Tiempo Real ---
st.subheader("🔮 Predecir con Nuevos Datos")
with st.expander("Ingresar datos manualmente"):
    with st.form("Formulario de Predicción"):
        inputs = {}
        for col in df.columns:
            if col != target_col:
                inputs[col] = st.number_input(f"{col}", value=float(df[col].mean()))
        submit = st.form_submit_button("Predecir")
        
        if submit:
            try:
                X_new = pd.DataFrame([inputs])
                if "model" in globals():
                    prediccion = model.predict(X_new)[0]
                    st.success(f"**Predicción:** {'🚨 FALLA' if prediccion == 1 else '✅ Seguro'}")
                else:
                    st.error("Entrena el modelo primero!")
            except Exception as e:
                st.error(f"Error: {e}")

# --- Descargar Datos Procesados ---
st.subheader("📥 Exportar Datos")
if st.button("Generar CSV de Resultados"):
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Descargar CSV",
        data=csv,
        file_name="datos_fallas_procesados.csv",
        mime="text/csv"
    )