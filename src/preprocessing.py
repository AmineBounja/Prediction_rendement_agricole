"""
Module de prétraitement des données agricoles.

Ce module charge le dataset yield_df.csv, gère les valeurs manquantes,
détecte les outliers, encode les variables catégorielles et normalise les features.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os
from pathlib import Path

# Configuration
RANDOM_STATE = 42
TEST_SIZE = 0.2
DATA_PATH = r'dataset\yield_df.csv'
OUTPUT_DIR = 'data'

# Créer les dossiers de sortie
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs('visualizations/eda', exist_ok=True)

print("=" * 80)
print("PRÉTRAITEMENT DES DONNÉES - PRÉVISION DU RENDEMENT AGRICOLE")
print("=" * 80)

# 1. CHARGEMENT DES DONNÉES
print("\n[1/7] Chargement des données...")
df = pd.read_csv(DATA_PATH)
print(f"   ✓ Dataset chargé: {df.shape[0]} lignes, {df.shape[1]} colonnes")

# Supprimer la colonne index si elle existe
if 'Unnamed: 0' in df.columns:
    df = df.drop('Unnamed: 0', axis=1)
    print("   ✓ Colonne d'index supprimée")

# Afficher les premières lignes
print("\nAperçu des données:")
print(df.head())
print("\nInformations sur les colonnes:")
print(df.info())
print("\nStatistiques descriptives:")
print(df.describe())

# 2. ANALYSE DES VALEURS MANQUANTES
print("\n[2/7] Analyse des valeurs manquantes...")
missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_df = pd.DataFrame({'Manquantes': missing, 'Pourcentage': missing_pct})
missing_df = missing_df[missing_df['Manquantes'] > 0].sort_values('Manquantes', ascending=False)

if len(missing_df) > 0:
    print("   ⚠ Valeurs manquantes détectées:")
    print(missing_df)
    
    # Visualisation
    plt.figure(figsize=(10, 6))
    missing_df['Pourcentage'].plot(kind='bar', color='coral')
    plt.title('Pourcentage de valeurs manquantes par colonne')
    plt.ylabel('Pourcentage (%)')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('visualizations/eda/missing_values.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   ✓ Graphique sauvegardé: visualizations/eda/missing_values.png")
    
    # Gestion des valeurs manquantes
    # Pour les features numériques, on remplit avec la médiane
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            print(f"   ✓ {col}: {missing[col]} valeurs remplacées par la médiane ({median_val:.2f})")
    
    # Pour les colonnes catégorielles, on remplit avec le mode
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        if df[col].isnull().sum() > 0:
            mode_val = df[col].mode()[0]
            df[col].fillna(mode_val, inplace=True)
            print(f"   ✓ {col}: {missing[col]} valeurs remplacées par le mode ({mode_val})")
else:
    print("   ✓ Aucune valeur manquante détectée")

# 3. DÉTECTION ET TRAITEMENT DES OUTLIERS (IQR)
print("\n[3/7] Détection et traitement des outliers...")
numeric_features = ['hg/ha_yield', 'average_rain_fall_mm_per_year', 'pesticides_tonnes', 'avg_temp']

# Sauvegarder une copie AVANT traitement pour comparaison
df_before = df[numeric_features].copy()

outliers_summary = []
for col in numeric_features:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
    outliers_summary.append({'Feature': col, 'Outliers': outliers, 'Percentage': (outliers/len(df))*100})
    
    if outliers > 0:
        print(f"   • {col}: {outliers} outliers ({(outliers/len(df)*100):.2f}%)")
        # Capping: remplacer les outliers par les bornes
        df[col] = np.where(df[col] < lower_bound, lower_bound, df[col])
        df[col] = np.where(df[col] > upper_bound, upper_bound, df[col])
        print(f"     ✓ Outliers traités (capping)")

# Visualisation AVANT/APRÈS avec des boxplots
fig, axes = plt.subplots(2, 4, figsize=(18, 10))

for idx, col in enumerate(numeric_features):
    # AVANT (ligne du haut)
    axes[0, idx].boxplot(df_before[col].dropna(), vert=True, patch_artist=True,
                         boxprops=dict(facecolor='lightcoral', alpha=0.7),
                         medianprops=dict(color='red', linewidth=2),
                         whiskerprops=dict(color='black'),
                         capprops=dict(color='black'),
                         flierprops=dict(marker='o', markerfacecolor='red', markersize=4, alpha=0.5))
    axes[0, idx].set_title(f'AVANT\n{col}', fontsize=10, fontweight='bold')
    axes[0, idx].set_ylabel('Valeur', fontsize=9)
    axes[0, idx].grid(alpha=0.3, axis='y')
    
    # APRÈS (ligne du bas)
    axes[1, idx].boxplot(df[col].dropna(), vert=True, patch_artist=True,
                         boxprops=dict(facecolor='lightgreen', alpha=0.7),
                         medianprops=dict(color='darkgreen', linewidth=2),
                         whiskerprops=dict(color='black'),
                         capprops=dict(color='black'),
                         flierprops=dict(marker='o', markerfacecolor='green', markersize=4, alpha=0.5))
    axes[1, idx].set_title(f'APRÈS\n{col}', fontsize=10, fontweight='bold')
    axes[1, idx].set_ylabel('Valeur', fontsize=9)
    axes[1, idx].grid(alpha=0.3, axis='y')

plt.suptitle('Traitement des Outliers : Comparaison AVANT/APRÈS (Boxplots)', 
             fontsize=14, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('visualizations/eda/boxplots_before_after_outliers.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Boxplots avant/après sauvegardés: visualizations/eda/boxplots_before_after_outliers.png")

# 4. ENCODAGE DES VARIABLES CATÉGORIELLES
print("\n[4/7] Encodage des variables catégorielles...")

# Label Encoding pour Area et Item
le_area = LabelEncoder()
le_item = LabelEncoder()

df['Area_encoded'] = le_area.fit_transform(df['Area'])
df['Item_encoded'] = le_item.fit_transform(df['Item'])

print(f"   ✓ Area encodé: {df['Area'].nunique()} pays uniques")
print(f"   ✓ Item encodé: {df['Item'].nunique()} cultures uniques")

# Sauvegarder les encoders
joblib.dump(le_area, os.path.join(OUTPUT_DIR, 'label_encoder_area.pkl'))
joblib.dump(le_item, os.path.join(OUTPUT_DIR, 'label_encoder_item.pkl'))
print("   ✓ Encoders sauvegardés")

# 5. PRÉPARATION DES FEATURES ET DE LA CIBLE
print("\n[5/7] Préparation des features et de la cible...")

# Features: toutes les colonnes sauf Area, Item (originaux) et la cible
feature_columns = ['Year', 'average_rain_fall_mm_per_year', 'pesticides_tonnes', 
                   'avg_temp', 'Area_encoded', 'Item_encoded']
target_column = 'hg/ha_yield'

X = df[feature_columns]
y = df[target_column]

print(f"   ✓ Features: {X.shape[1]} colonnes")
print(f"   ✓ Cible: {target_column}")
print(f"   ✓ Nombre total d'observations: {len(X)}")

# 6. NORMALISATION DES FEATURES
print("\n[6/7] Normalisation des features...")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=feature_columns)

print("   ✓ StandardScaler appliqué")
print(f"   ✓ Moyenne des features: {X_scaled.mean().mean():.6f}")
print(f"   ✓ Écart-type des features: {X_scaled.std().mean():.6f}")

# Sauvegarder le scaler
joblib.dump(scaler, os.path.join(OUTPUT_DIR, 'scaler.pkl'))
print("   ✓ Scaler sauvegardé")

# 7. DIVISION TRAIN/TEST
print("\n[7/7] Division des données en ensembles d'entraînement et de test...")

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)

print(f"   ✓ Train set: {X_train.shape[0]} observations ({(1-TEST_SIZE)*100:.0f}%)")
print(f"   ✓ Test set: {X_test.shape[0]} observations ({TEST_SIZE*100:.0f}%)")

# Sauvegarder les données prétraitées
X_train.to_csv(os.path.join(OUTPUT_DIR, 'X_train.csv'), index=False)
X_test.to_csv(os.path.join(OUTPUT_DIR, 'X_test.csv'), index=False)
y_train.to_csv(os.path.join(OUTPUT_DIR, 'y_train.csv'), index=False)
y_test.to_csv(os.path.join(OUTPUT_DIR, 'y_test.csv'), index=False)

print("\n   ✓ Données sauvegardées dans le dossier 'data/'")

# Sauvegarder aussi le dataset nettoyé complet
df_clean = df.copy()
df_clean.to_csv(os.path.join(OUTPUT_DIR, 'cleaned_data.csv'), index=False)
print("   ✓ Dataset nettoyé complet sauvegardé")

# RÉSUMÉ FINAL
print("\n" + "=" * 80)
print("RÉSUMÉ DU PRÉTRAITEMENT")
print("=" * 80)
print(f"✓ Dataset original: {df.shape[0]} lignes, {df.shape[1]} colonnes")
print(f"✓ Features utilisées: {len(feature_columns)}")
print(f"✓ Valeurs manquantes: traitées")
print(f"✓ Outliers: détectés et traités (capping)")
print(f"✓ Variables catégorielles: encodées (LabelEncoder)")
print(f"✓ Normalisation: StandardScaler")
print(f"✓ Train/Test split: {(1-TEST_SIZE)*100:.0f}%/{TEST_SIZE*100:.0f}%")
print(f"✓ Fichiers sauvegardés dans: {OUTPUT_DIR}/")
print("=" * 80)
print("\n✅ PRÉTRAITEMENT TERMINÉ AVEC SUCCÈS!\n")
