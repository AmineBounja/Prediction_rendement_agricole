"""
Module d'évaluation finale des modèles optimisés.

Ce module génère des visualisations comparatives et un rapport d'évaluation.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns  
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import os

# Configuration
DATA_PATH = 'data'
MODELS_DIR = 'models/optimized_models'
OUTPUT_DIR = 'visualizations/evaluation'

# Créer le dossier de sortie
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 80)
print("ÉVALUATION FINALE DES MODÈLES")
print("=" * 80)

# 1. CHARGEMENT DES DONNÉES
print("\n[1/4] Chargement des données de test...")
X_test = pd.read_csv(os.path.join(DATA_PATH, 'X_test.csv'))
y_test = pd.read_csv(os.path.join(DATA_PATH, 'y_test.csv')).values.ravel()
print(f"   ✓ {len(y_test)} observations de test")

# 2. CHARGEMENT DES MODÈLES
print("\n[2/4] Chargement des modèles optimisés...")
model_names = ['Linear_Regression', 'Ridge_Regression', 'Random_Forest', 'XGBoost']
models = {}

for name in model_names:
    model_path = os.path.join(MODELS_DIR, f'{name}.pkl')
    models[name] = joblib.load(model_path)
    print(f"   ✓ {name} chargé")

# 3. ÉVALUATION ET VISUALISATIONS
print("\n[3/4] Génération des visualisations comparatives...")

# Prédictions pour tous les modèles
predictions = {}
metrics = []

for name, model in models.items():
    y_pred = model.predict(X_test)
    predictions[name] = y_pred
    
    metrics.append({
        'Model': name,
        'R²': r2_score(y_test, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
        'MAE': mean_absolute_error(y_test, y_pred),
        'MAPE': np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    })

metrics_df = pd.DataFrame(metrics)

# Visualisation 1: Scatter Plots (Prédictions vs Réel)
fig, axes = plt.subplots(2, 2, figsize=(16, 14))
axes = axes.ravel()

for idx, (name, y_pred) in enumerate(predictions.items()):
    r2 = metrics_df[metrics_df['Model'] == name]['R²'].values[0]
    rmse = metrics_df[metrics_df['Model'] == name]['RMSE'].values[0]
    
    axes[idx].scatter(y_test, y_pred, alpha=0.5, s=20, color='steelblue', edgecolors='k', linewidth=0.3)
    
    # Ligne de régression idéale
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    axes[idx].plot([min_val, max_val], [min_val,max_val], 'r--', linewidth=2, label='Prédiction parfaite')
    
    axes[idx].set_xlabel('Rendement Réel (hg/ha)', fontsize=11, fontweight='bold')
    axes[idx].set_ylabel('Rendement Prédit (hg/ha)', fontsize=11, fontweight='bold')
    axes[idx].set_title(f'{name}\nR² = {r2:.4f}, RMSE = {rmse:,.0f}', fontsize=12, fontweight='bold')
    axes[idx].legend()
    axes[idx].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'predictions_vs_actual.png'), dpi=300, bbox_inches='tight')
plt.close()
print(f"   ✓ Scatter plots sauvegardés")

# Visualisation 2: Résidus
fig, axes = plt.subplots(2, 2, figsize=(16, 14))
axes = axes.ravel()

for idx, (name, y_pred) in enumerate(predictions.items()):
    residuals = y_test - y_pred
    
    axes[idx].scatter(y_pred, residuals, alpha=0.5, s=20, color='coral', edgecolors='k', linewidth=0.3)
    axes[idx].axhline(y=0, color='red', linestyle='--', linewidth=2)
    axes[idx].set_xlabel('Rendement Prédit (hg/ha)', fontsize=11, fontweight='bold')
    axes[idx].set_ylabel('Résidus (hg/ha)', fontsize=11, fontweight='bold')
    axes[idx].set_title(f'Résidus - {name}', fontsize=12, fontweight='bold')
    axes[idx].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'residuals_plot.png'), dpi=300, bbox_inches='tight')
plt.close()
print(f"   ✓ Plots des résidus sauvegardés")

# Visualisation 3: Comparaison des métriques
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# R²
axes[0, 0].barh(metrics_df['Model'], metrics_df['R²'], color='steelblue')
axes[0, 0].set_xlabel('R² Score', fontsize=11, fontweight='bold')
axes[0, 0].set_title('Coefficient de Détermination (R²)', fontsize=12, fontweight='bold')
axes[0, 0].grid(alpha=0.3, axis='x')
for i, v in enumerate(metrics_df['R²']):
    axes[0, 0].text(v + 0.01, i, f'{v:.4f}', va='center', fontweight='bold')

# RMSE
axes[0, 1].barh(metrics_df['Model'], metrics_df['RMSE'], color='coral')
axes[0, 1].set_xlabel('RMSE', fontsize=11, fontweight='bold')
axes[0, 1].set_title('Root Mean Squared Error (RMSE)', fontsize=12, fontweight='bold')
axes[0, 1].grid(alpha=0.3, axis='x')
for i, v in enumerate(metrics_df['RMSE']):
    axes[0, 1].text(v + 500, i, f'{v:,.0f}', va='center', fontweight='bold')

# MAE
axes[1, 0].barh(metrics_df['Model'], metrics_df['MAE'], color='lightgreen')
axes[1, 0].set_xlabel('MAE', fontsize=11, fontweight='bold')
axes[1, 0].set_title('Mean Absolute Error (MAE)', fontsize=12, fontweight='bold')
axes[1, 0].grid(alpha=0.3, axis='x')
for i, v in enumerate(metrics_df['MAE']):
    axes[1, 0].text(v + 300, i, f'{v:,.0f}', va='center', fontweight='bold')

# MAPE
axes[1, 1].barh(metrics_df['Model'], metrics_df['MAPE'], color='gold')
axes[1, 1].set_xlabel('MAPE (%)', fontsize=11, fontweight='bold')
axes[1, 1].set_title('Mean Absolute Percentage Error (MAPE)', fontsize=12, fontweight='bold')
axes[1, 1].grid(alpha=0.3, axis='x')
for i, v in enumerate(metrics_df['MAPE']):
    axes[1, 1].text(v + 1, i, f'{v:.2f}%', va='center', fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'metrics_comparison.png'), dpi=300, bbox_inches='tight')
plt.close()
print(f"   ✓ Comparaison des métriques sauvegardée")

# Visualisation 4: Feature Importance (pour Random Forest et XGBoost)
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
feature_names = X_test.columns

for idx, model_name in enumerate(['Random_Forest', 'XGBoost']):
    model = models[model_name]
    
    if model_name == 'Random_Forest':
        importance = model.feature_importances_
    else:  # XGBoost
        importance = model.feature_importances_
    
    # Trier par importance
    indices = np.argsort(importance)[::-1]
    
    axes[idx].barh(range(len(importance)), importance[indices], color='steelblue')
    axes[idx].set_yticks(range(len(importance)))
    axes[idx].set_yticklabels([feature_names[i] for i in indices])
    axes[idx].set_xlabel('Importance', fontsize=11, fontweight='bold')
    axes[idx].set_title(f'Feature Importance - {model_name}', fontsize=12, fontweight='bold')
    axes[idx].grid(alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'feature_importance.png'), dpi=300, bbox_inches='tight')
plt.close()
print(f"   ✓ Feature importance sauvegardée")

# 4. RAPPORT D'ÉVALUATION
print("\n[4/4] Génération du rapport d'évaluation...")

# Tableau des métriques
metrics_sorted = metrics_df.sort_values('R²', ascending=False)

print("\n" + "=" * 80)
print("TABLEAU RÉCAPITULATIF DES PERFORMANCES")
print("=" * 80)
print(metrics_sorted.to_string(index=False))

# Meilleur modèle
best = metrics_sorted.iloc[0]
print("\n" + "=" * 80)
print("🏆 MEILLEUR MODÈLE")
print("=" * 80)
print(f"Modèle: {best['Model']}")
print(f"R²: {best['R²']:.4f}")
print(f"RMSE: {best['RMSE']:,.2f} hg/ha")
print(f"MAE: {best['MAE']:,.2f} hg/ha")
print(f"MAPE: {best['MAPE']:.2f}%")
print("=" * 80)

# Sauvegarder le meilleur modèle
best_model = models[best['Model']]
joblib.dump(best_model, 'models/best_model.pkl')
print(f"\n✓ Meilleur modèle sauvegardé: models/best_model.pkl")

# Sauvegarder le rapport
metrics_sorted.to_csv(os.path.join(OUTPUT_DIR, 'final_metrics.csv'), index=False)
print(f"✓ Métriques finales sauvegardées: {OUTPUT_DIR}/final_metrics.csv")

print("\n✅ ÉVALUATION TERMINÉE AVEC SUCCÈS!\n")
print("📊 Visualisations disponibles dans:", OUTPUT_DIR)
