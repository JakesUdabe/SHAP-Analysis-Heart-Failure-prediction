# /src/shap_analysis.py - SCRIPT FINAL SIN ERRORES

import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

shap.initjs()
plt.style.use('ggplot')

# --- Crear carpeta RESULTS ---
RESULTS_DIR = '../results'
os.makedirs(RESULTS_DIR, exist_ok=True)

# --- Carga de datos ---
DATA_PATH = '../data/c_CF.csv'
TARGET = 'DEATH_EVENT'

PREDICTORS = [
    'age', 'anaemia', 'creatinine_phosphokinase', 'diabetes',
    'ejection_fraction', 'high_blood_pressure', 'platelets',
    'serum_creatinine', 'serum_sodium', 'sex', 'smoking', 'time'
]

df = pd.read_csv(DATA_PATH)
df_clean = df[PREDICTORS + [TARGET]].dropna()

X = df_clean[PREDICTORS]
y = df_clean[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"Dataset cargado y limpio. Dimensiones de entrenamiento: {X_train.shape}")

# --- Entrenar modelo ---
rf_model = RandomForestClassifier(
    n_estimators=500,
    max_depth=7,
    min_samples_split=5,
    class_weight='balanced',
    random_state=42
)

rf_model.fit(X_train, y_train)

y_pred_proba = rf_model.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, y_pred_proba)
print(f"Random Forest (Baseline) Test AUC: {auc:.4f}")

# --- SHAP (nuevo API) ---
explainer = shap.Explainer(rf_model, X_train)
shap_values = explainer(X_test)

print("SHAP calculado correctamente. Dimensiones originales:", shap_values.values.shape)

# --- Usar solo clase positiva (colapsar) ---
shap_matrix = shap_values.values[..., 1]
print("SHAP corregido para dependence_plot:", shap_matrix.shape)

# --- A: Summary Plot ---
plt.figure(figsize=(12,8))
shap.summary_plot(shap_matrix, X_test, show=False)
plt.savefig(f"{RESULTS_DIR}/shap_summary_beeswarm.png", bbox_inches="tight")
plt.close()

# --- A: Dependence Plots ---
key_features = ['time', 'ejection_fraction', 'serum_creatinine']

for f in key_features:
    plt.figure(figsize=(8,6))
    shap.dependence_plot(f, shap_matrix, X_test, show=False)
    plt.title(f"SHAP Dependence: {f}")
    plt.savefig(f"{RESULTS_DIR}/shap_dependence_{f}.png", bbox_inches="tight")
    plt.close()

print("\n--- Hito 2: Interacciones SHAP ---\n")

# ==========================================================
# ⭐ CORRECCIÓN FINAL: INTERACTION VALUES SIN ERROR (v2)
# ==========================================================

tree_explainer = shap.TreeExplainer(rf_model)
# Los valores de interacción tienen forma (n_samples, n_features, n_features, n_classes)
interaction_values = tree_explainer.shap_interaction_values(X_test)

feature_names = list(X_test.columns)
i1 = feature_names.index('time') # Índice de la característica principal
i2 = feature_names.index('ejection_fraction') # Índice de la característica de interacción

# 1. Seleccionar solo los valores de la clase positiva (DEATH_EVENT=1)
# Esto da una matriz de forma (90, 12, 12)
interaction_class_1 = interaction_values[..., 1]

# 2. Obtener los valores SHAP de la característica principal (i1) condicionados por (interactuando con) i2.
# El dependence_plot con interacciones funciona esperando la matriz 2D que corresponde a 
# el valor de i1 condicionado por i2: interaction_class_1[:, i1, :]
# PERO para la función dependence_plot, se requiere la matriz de interacciones cruzadas
# donde el eje X será el valor de la característica i1.
# Por lo tanto, la matriz SHAP que se pasa es la matriz de interacciones completa (2D) de i1 con todas las demás:
shap_interaction_slice = interaction_class_1[:, i1, :] # Forma: (90, 12)

plt.figure(figsize=(10, 8))
shap.dependence_plot(
    ind=i1, # Característica principal del eje X: 'time'
    shap_values=shap_interaction_slice, # La contribución de i1 interactuando con todas las demás (Forma: 90, 12)
    features=X_test,
    feature_names=feature_names,
    interaction_index=i2, # Característica de interacción (eje de color): 'ejection_fraction'
    show=False
)

plt.title(f"SHAP Interaction Plot: {feature_names[i1]} vs {feature_names[i2]}")
plt.savefig(f"{RESULTS_DIR}/shap_interaction_time_ef.png", bbox_inches="tight")
plt.close()

print("\nAnálisis SHAP completado sin errores. Gráfico de interacción guardado.")

# --- Exportar Valores SHAP (Summary/Dependence) ---
# Creamos un DataFrame a partir de la matriz SHAP y usamos las etiquetas de X_test
shap_df = pd.DataFrame(
    data=shap_matrix,
    index=X_test.index,
    columns=PREDICTORS
)

# Guardar en CSV
# --- Exportar Datos: shap_summary_beeswarm.csv ---
shap_summary_df = pd.DataFrame(
    data=shap_matrix,
    index=X_test.index,
    columns=PREDICTORS
)
shap_summary_df.to_csv(f"{RESULTS_DIR}/shap_summary_beeswarm.csv")
print(f"Exportado: shap_summary_beeswarm.csv")

# --- Exportar Datos: Dependence Plots (time, ef, creatinine) ---
key_features = ['time', 'ejection_fraction', 'serum_creatinine']

for i, f in enumerate(key_features):
    # La columna de la característica de X_test
    feature_values = X_test[f]
    # La columna de los valores SHAP correspondientes
    shap_feature_values = shap_matrix[:, PREDICTORS.index(f)]

    # Creamos un DataFrame con los dos vectores
    dependence_df = pd.DataFrame({
        f: feature_values,
        f'SHAP_Value_{f}': shap_feature_values
    }, index=X_test.index)

    # El CSV para los dependence plots debe incluir los valores de color si los usas
    # Por defecto, el color es la interacción con la característica más cercana
    # Para ser puristas, incluiremos una tercera columna (Color/Interacción)
    
    # SHAP calcula el color por defecto (interacción con la característica más cercana)
    # Aquí, simplemente guardaremos los valores de la característica y su valor SHAP
    dependence_df.to_csv(f"{RESULTS_DIR}/shap_dependence_{f}.csv")
    print(f"Exportado: shap_dependence_{f}.csv")

    # --- Exportar Datos: shap_interaction_time_ef.csv ---

# El valor SHAP de interacción es el que se plotea en el eje Y
# Es el valor de i1 (time) condicionado por i2 (ejection_fraction)
# Usamos el slice que funcionó para el plot: interaction_class_1[:, i1, i2]
interaction_plot_data = interaction_class_1[:, i1, i2]

interaction_data_df = pd.DataFrame({
    'Feature_X': X_test['time'], # Valores de la característica del eje X
    'Feature_Color': X_test['ejection_fraction'], # Valores de la característica de color
    'SHAP_Interaction_Value': interaction_plot_data # El valor SHAP resultante
}, index=X_test.index)

interaction_data_df.to_csv(f"{RESULTS_DIR}/shap_interaction_time_ef.csv")
print(f"Exportado: shap_interaction_time_ef.csv")

