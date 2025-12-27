"""
Module d'entraînement des modèles de régression.

Ce module entraîne 4 modèles:
- 2 Baseline: Linear Regression, Ridge Regression
- 2 Avancés: Random Forest, XGBoost
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import os
import time

# Configuration
RANDOM_STATE = 42
DATA_PATH = 'data'
OUTPUT_DIR = 'models/raw_models'

# Créer le dossier de sortie
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 80)
print("ENTRAÎNEMENT DES MODÈLES DE RÉGRESSION")
print("=" * 80)

# 1. CHARGEMENT DES DONNÉES
print("\n[1/3] Chargement des données...")
X_train = pd.read_csv(os.path.join(DATA_PATH, 'X_train.csv'))
X_test = pd.read_csv(os.path.join(DATA_PATH, 'X_test.csv'))
y_train = pd.read_csv(os.path.join(DATA_PATH, 'y_train.csv')).values.ravel()
y_test = pd.read_csv(os.path.join(DATA_PATH, 'y_test.csv')).values.ravel()

print(f"   ✓ Train set: {X_train.shape[0]} observations")
print(f"   ✓ Test set: {X_test.shape[0]} observations")
print(f"   ✓ Features: {X_train.shape[1]}")

# 2. DÉFINITION DES MODÈLES
print("\n[2/3] Définition des modèles...")

models = {
    # BASELINE
    'Linear_Regression': LinearRegression(),
    'Ridge_Regression': Ridge(random_state=RANDOM_STATE),
    
    # AVANCÉS
    'Random_Forest': RandomForestRegressor(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),
    'XGBoost': XGBRegressor(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
}

print(f"   ✓ {len(models)} modèles définis:")
for i, name in enumerate(models.keys(), 1):
    model_type = "BASELINE" if i <= 2 else "AVANCÉ"
    print(f"      {i}. {name} ({model_type})")

# 3. ENTRAÎNEMENT ET ÉVALUATION
print("\n[3/3] Entraînement et évaluation des modèles...")
print("-" * 80)

results = []

for model_name, model in models.items():
    print(f"\n📊 {model_name}")
    print("   " + "-" * 70)
    
    # Entraînement
    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    # Prédictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Métriques sur le train
    train_mse = mean_squared_error(y_train, y_train_pred)
    train_rmse = np.sqrt(train_mse)
    train_mae = mean_absolute_error(y_train, y_train_pred)
    train_r2 = r2_score(y_train, y_train_pred)
    
    # Métriques sur le test
    test_mse = mean_squared_error(y_test, y_test_pred)
    test_rmse = np.sqrt(test_mse)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    # Affichage
    print(f"   ⏱  Temps d'entraînement: {training_time:.2f}s")
    print(f"\n   📈 TRAIN:")
    print(f"      • MSE:  {train_mse:,.2f}")
    print(f"      • RMSE: {train_rmse:,.2f}")
    print(f"      • MAE:  {train_mae:,.2f}")
    print(f"      • R²:   {train_r2:.4f}")
    
    print(f"\n   🎯 TEST:")
    print(f"      • MSE:  {test_mse:,.2f}")
    print(f"      • RMSE: {test_rmse:,.2f}")
    print(f"      • MAE:  {test_mae:,.2f}")
    print(f"      • R²:   {test_r2:.4f}")
    
    # Sauvegarder le modèle
    model_path = os.path.join(OUTPUT_DIR, f'{model_name}.pkl')
    joblib.dump(model, model_path)
    print(f"\n   ✓ Modèle sauvegardé: {model_path}")
    
    # Stocker les résultats
    results.append({
        'Model': model_name,
        'Type': 'Baseline' if 'Linear' in model_name or 'Ridge' in model_name else 'Avancé',
        'Train_MSE': train_mse,
        'Train_RMSE': train_rmse,
        'Train_MAE': train_mae,
        'Train_R2': train_r2,
        'Test_MSE': test_mse,
        'Test_RMSE': test_rmse,
        'Test_MAE': test_mae,
        'Test_R2': test_r2,
        'Training_Time': training_time
    })

print("\n" + "=" * 80)
print("TABLEAU COMPARATIF DES PERFORMANCES")
print("=" * 80)

# Créer un DataFrame avec les résultats
results_df = pd.DataFrame(results)

# Afficher le tableau
print("\n📊 MÉTRIQUES DE TEST (principales):")
print("-" * 80)
comparison = results_df[['Model', 'Type', 'Test_R2', 'Test_RMSE', 'Test_MAE', 'Training_Time']]
comparison = comparison.sort_values('Test_R2', ascending=False)
print(comparison.to_string(index=False))

# Sauvegarder les résultats
results_df.to_csv(os.path.join('data', 'raw_models_results.csv'), index=False)
print(f"\n✓ Résultats sauvegardés: data/raw_models_results.csv")

# Identifier le meilleur modèle
best_model = results_df.loc[results_df['Test_R2'].idxmax()]
print("\n" + "=" * 80)
print("🏆 MEILLEUR MODÈLE (basé sur R² Test)")
print("=" * 80)
print(f"Modèle: {best_model['Model']}")
print(f"Type: {best_model['Type']}")
print(f"R²: {best_model['Test_R2']:.4f}")
print(f"RMSE: {best_model['Test_RMSE']:,.2f}")
print(f"MAE: {best_model['Test_MAE']:,.2f}")
print("=" * 80)

print("\n✅ ENTRAÎNEMENT DES MODÈLES TERMINÉ AVEC SUCCÈS!\n")
