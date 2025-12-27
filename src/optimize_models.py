"""
Module d'optimisation des hyperparamètres des modèles.

Ce module optimise les 4 modèles avec RandomizedSearchCV.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import os
import time

# Configuration
RANDOM_STATE = 42
CV_FOLDS = 5
N_ITER = 20  # Nombre d'itérations pour RandomizedSearch
DATA_PATH = 'data'
INPUT_DIR = 'models/raw_models'
OUTPUT_DIR = 'models/optimized_models'

# Créer le dossier de sortie
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 80)
print("OPTIMISATION DES HYPERPARAMÈTRES")
print("=" * 80)

# 1. CHARGEMENT DES DONNÉES
print("\n[1/3] Chargement des données...")
X_train = pd.read_csv(os.path.join(DATA_PATH, 'X_train.csv'))
X_test = pd.read_csv(os.path.join(DATA_PATH, 'X_test.csv'))
y_train = pd.read_csv(os.path.join(DATA_PATH, 'y_train.csv')).values.ravel()
y_test = pd.read_csv(os.path.join(DATA_PATH, 'y_test.csv')).values.ravel()

print(f"   ✓ Train set: {X_train.shape[0]} observations")
print(f"   ✓ Test set: {X_test.shape[0]} observations")

# 2. GRILLES DE RECHERCHE
print("\n[2/3] Définition des grilles de recherche...")

param_grids = {
    'Ridge_Regression': {
        'model': Ridge(random_state=RANDOM_STATE),
        'params': {
            'alpha': [0.001, 0.01, 0.1, 1, 10, 100, 1000],
            'solver': ['auto', 'svd', 'cholesky', 'lsqr']
        }
    },
    'Random_Forest': {
        'model': RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        'params': {
            'n_estimators': [50, 100, 200, 300],
            'max_depth': [None, 10, 20, 30, 40],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2']
        }
    },
    'XGBoost': {
        'model': XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        'params': {
            'n_estimators': [50, 100, 200, 300],
            'max_depth': [3, 5, 7, 9],
            'learning_rate': [0.01, 0.05, 0.1, 0.2],
            'subsample': [0.6, 0.8, 1.0],
            'colsample_bytree': [0.6, 0.8, 1.0],
            'min_child_weight': [1, 3, 5]
        }
    }
}

print(f"   ✓ {len(param_grids)} modèles à optimiser")

# 3. OPTIMISATION
print("\n[3/3] Optimisation des modèles...")
print(f"   • Cross-Validation: {CV_FOLDS} folds")
print(f"   • Itérations max: {N_ITER}")
print("-" * 80)

results = []

# On ne va pas optimiser Linear Regression (pas d'hyperparamètres)
print("\n📊 Linear_Regression")
print("   ✓ Pas d'hyperparamètres à optimiser - modèle copié depuis raw_models")
raw_lr = joblib.load(os.path.join(INPUT_DIR, 'Linear_Regression.pkl'))
joblib.dump(raw_lr, os.path.join(OUTPUT_DIR, 'Linear_Regression.pkl'))

# Évaluer Linear Regression
y_test_pred_lr = raw_lr.predict(X_test)
results.append({
    'Model': 'Linear_Regression',
    'Best_Params': 'N/A',
    'Test_R2': r2_score(y_test, y_test_pred_lr),
    'Test_RMSE': np.sqrt(mean_squared_error(y_test, y_test_pred_lr)),
    'Test_MAE': mean_absolute_error(y_test, y_test_pred_lr)
})

for model_name, config in param_grids.items():
    print(f"\n📊 {model_name}")
    print("   " + "-" * 70)
    
    # RandomizedSearchCV
    start_time = time.time()
    random_search = RandomizedSearchCV(
        estimator=config['model'],
        param_distributions=config['params'],
        n_iter=N_ITER,
        cv=CV_FOLDS,
        scoring='r2',
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=0
    )
    
    random_search.fit(X_train, y_train)
    optimization_time = time.time() - start_time
    
    # Meilleurs paramètres
    best_model = random_search.best_estimator_
    best_params = random_search.best_params_
    best_cv_score = random_search.best_score_
    
    print(f"   ⏱  Temps d'optimisation: {optimization_time:.2f}s")
    print(f"   🎯 Meilleur score CV (R²): {best_cv_score:.4f}")
    print(f"\n   🔧 Meilleurs hyperparamètres:")
    for param, value in best_params.items():
        print(f"      • {param}: {value}")
    
    # Évaluation sur le test set
    y_test_pred = best_model.predict(X_test)
    test_r2 = r2_score(y_test, y_test_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    test_mae = mean_absolute_error(y_test, y_test_pred)
    
    print(f"\n   📈 Performance sur Test:")
    print(f"      • R²:   {test_r2:.4f}")
    print(f"      • RMSE: {test_rmse:,.2f}")
    print(f"      • MAE:  {test_mae:,.2f}")
    
    # Sauvegarder le modèle optimisé
    model_path = os.path.join(OUTPUT_DIR, f'{model_name}.pkl')
    joblib.dump(best_model, model_path)
    print(f"\n   ✓ Modèle optimisé sauvegardé: {model_path}")
    
    # Stocker les résultats
    results.append({
        'Model': model_name,
        'Best_Params': str(best_params),
        'CV_R2': best_cv_score,
        'Test_R2': test_r2,
        'Test_RMSE': test_rmse,
        'Test_MAE': test_mae,
        'Optimization_Time': optimization_time
    })

# COMPARAISON
print("\n" + "=" * 80)
print("TABLEAU COMPARATIF DES MODÈLES OPTIMISÉS")
print("=" * 80)

results_df = pd.DataFrame(results)
results_df = results_df.sort_values('Test_R2', ascending=False)

print("\n📊 PERFORMANCES:")
print("-" * 80)
display_cols = ['Model', 'Test_R2', 'Test_RMSE', 'Test_MAE']
print(results_df[display_cols].to_string(index=False))

# Sauvegarder les résultats
results_df.to_csv(os.path.join('data', 'optimized_models_results.csv'), index=False)
print(f"\n✓ Résultats sauvegardés: data/optimized_models_results.csv")

# Meilleur modèle
best = results_df.iloc[0]
print("\n" + "=" * 80)
print("🏆 MEILLEUR MODÈLE OPTIMISÉ")
print("=" * 80)
print(f"Modèle: {best['Model']}")
print(f"R²: {best['Test_R2']:.4f}")
print(f"RMSE: {best['Test_RMSE']:,.2f}")
print(f"MAE: {best['Test_MAE']:,.2f}")
print("=" * 80)

# Comparaison raw vs optimized
raw_results = pd.read_csv(os.path.join('data', 'raw_models_results.csv'))
print("\n" + "=" * 80)
print("AMÉLIORATION APRÈS OPTIMISATION")
print("=" * 80)

for model_name in param_grids.keys():
    raw_r2 = raw_results[raw_results['Model'] == model_name]['Test_R2'].values[0]
    opt_r2 = results_df[results_df['Model'] == model_name]['Test_R2'].values[0]
    improvement = ((opt_r2 - raw_r2) / raw_r2) * 100
    print(f"{model_name}:")
    print(f"   Raw R²: {raw_r2:.4f} → Optimized R²: {opt_r2:.4f} ({improvement:+.2f}%)")

print("=" * 80)
print("\n✅ OPTIMISATION TERMINÉE AVEC SUCCÈS!\n")
