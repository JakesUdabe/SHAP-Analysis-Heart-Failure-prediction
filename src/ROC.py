# /src/ROC.py - Script autónomo para generar el Gráfico ROC

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

# --- 1. Definiciones y Recarga de Datos ---
DATA_PATH = '../data/c_CF.csv'
TARGET = 'DEATH_EVENT'
SEED = 42

PREDICTORS = [
    'age', 'anaemia', 'creatinine_phosphokinase', 'diabetes', 
    'ejection_fraction', 'high_blood_pressure', 'platelets', 
    'serum_creatinine', 'serum_sodium', 'sex', 'smoking', 'time'
]

# Cargar y preparar los datos (debe replicar el preprocesamiento de shap_analysis.py)
try:
    df = pd.read_csv(DATA_PATH)
except FileNotFoundError:
    print(f"Error: Archivo no encontrado en {DATA_PATH}.")
    exit()

df_clean = df[PREDICTORS + [TARGET]].dropna()
X = df_clean[PREDICTORS]
y = df_clean[TARGET]

# División idéntica a la usada en el script anterior
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=SEED, stratify=y
)

# --- 2. Re-entrenamiento y Predicción ---
rf_model = RandomForestClassifier(
    n_estimators=500, 
    max_depth=7, 
    min_samples_split=5, 
    random_state=SEED,
    class_weight='balanced'
)
rf_model.fit(X_train, y_train)

# Obtener las probabilidades de predicción para la clase positiva (1)
y_pred_proba = rf_model.predict_proba(X_test)[:, 1]

# --- 3. Generación del Gráfico ROC ---
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr) 

plt.figure(figsize=(8, 8))
plt.plot(fpr, tpr, color='darkorange', lw=2, 
         label=f'Random Forest (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
         label='Chance (AUC = 0.50)')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (1 - Specificity)')
plt.ylabel('True Positive Rate (Sensitivity)')
plt.title('Receiver Operating Characteristic (ROC) - Heart Failure Mortality')
plt.legend(loc="lower right")
plt.grid(True)
plt.savefig('../results/roc_curve_rf.png', bbox_inches='tight')
plt.show()

print(f"\nGráfico ROC generado y guardado en: ../results/roc_curve_rf.png (AUC: {roc_auc:.4f})")