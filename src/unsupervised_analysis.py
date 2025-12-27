"""
Module d'analyse non supervisée pour découvrir les patterns dans les données agricoles.

Ce module effectue:
- Analyse en Composantes Principales (PCA)
- Clustering K-Means
- Visualisations des résultats
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import joblib
import os

# Configuration
RANDOM_STATE = 42
N_COMPONENTS_PCA = 2
N_CLUSTERS = 5
DATA_PATH = 'data'
OUTPUT_DIR = 'visualizations/unsupervised'

# Créer le dossier de sortie
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 80)
print("ANALYSE NON SUPERVISÉE - DÉCOUVERTE DE PATTERNS")
print("=" * 80)

# 1. CHARGEMENT DES DONNÉES
print("\n[1/4] Chargement des données prétraitées...")
X_train = pd.read_csv(os.path.join(DATA_PATH, 'X_train.csv'))
print(f"   ✓ Données chargées: {X_train.shape[0]} observations, {X_train.shape[1]} features")

# 2. ANALYSE EN COMPOSANTES PRINCIPALES (PCA)
print(f"\n[2/4] Analyse en Composantes Principales (PCA) - {N_COMPONENTS_PCA} composantes...")

pca = PCA(n_components=N_COMPONENTS_PCA, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(X_train)

explained_variance = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)

print(f"   ✓ Variance expliquée par PC1: {explained_variance[0]*100:.2f}%")
print(f"   ✓ Variance expliquée par PC2: {explained_variance[1] *100:.2f}%")
print(f"   ✓ Variance cumulative: {cumulative_variance[1]*100:.2f}%")

# Visualisation PCA
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Variance expliquée
axes[0].bar(range(1, N_COMPONENTS_PCA + 1), explained_variance * 100, 
            color='steelblue', alpha=0.8, label='Variance par composante')
axes[0].plot(range(1, N_COMPONENTS_PCA + 1), cumulative_variance * 100, 
             color='red', marker='o', linewidth=2, label='Variance cumulative')
axes[0].set_xlabel('Composante Principale', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Variance Expliquée (%)', fontsize=12, fontweight='bold')
axes[0].set_title('Variance Expliquée par les Composantes Principales', fontsize=14, fontweight='bold')
axes[0].legend()
axes[0].grid(alpha=0.3)
axes[0].set_xticks(range(1, N_COMPONENTS_PCA + 1))

# Biplot PCA
scatter = axes[1].scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.5, s=10, c='steelblue')
axes[1].set_xlabel(f'PC1 ({explained_variance[0]*100:.1f}%)', fontsize=12, fontweight='bold')
axes[1].set_ylabel(f'PC2 ({explained_variance[1]*100:.1f}%)', fontsize=12, fontweight='bold')
axes[1].set_title('Projection PCA (2 premières composantes)', fontsize=14, fontweight='bold')
axes[1].grid(alpha=0.3)
axes[1].axhline(y=0, color='k', linestyle='--', alpha=0.3)
axes[1].axvline(x=0, color='k', linestyle='--', alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'pca_analysis.png'), dpi=300, bbox_inches='tight')
plt.close()
print(f"   ✓ Graphique sauvegardé: {OUTPUT_DIR}/pca_analysis.png")

# Feature importance dans les composantes principales
feature_names = X_train.columns
loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
loading_matrix = pd.DataFrame(
    loadings,
    columns=[f'PC{i+1}' for i in range(N_COMPONENTS_PCA)],
    index=feature_names
)

print("\n   Contribution des features aux composantes principales:")
print(loading_matrix.round(3))

# Visualisation des loadings
plt.figure(figsize=(16, 6))
loading_matrix.plot(kind='barh', figsize=(16, 6), color=['steelblue', 'coral'])
plt.title('Contribution des Features aux Composantes Principales', fontsize=14, fontweight='bold')
plt.xlabel('Loading', fontsize=12)
plt.ylabel('Features', fontsize=12)
plt.legend(title='Composante')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'pca_loadings.png'), dpi=300, bbox_inches='tight')
plt.close()
print(f"   ✓ Graphique des loadings sauvegardé: {OUTPUT_DIR}/pca_loadings.png")

# 3. CLUSTERING K-MEANS
print(f"\n[3/4] Clustering K-Means - {N_CLUSTERS} clusters...")

# Déterminer le nombre optimal de clusters avec la méthode du coude
inertias = []
K_range = range(2, 11)

for k in K_range:
    kmeans_temp = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    kmeans_temp.fit(X_train)
    inertias.append(kmeans_temp.inertia_)

# Visualisation de la méthode du coude
plt.figure(figsize=(10, 6))
plt.plot(K_range, inertias, marker='o', linewidth=2, markersize=8, color='steelblue')
plt.axvline(x=N_CLUSTERS, color='red', linestyle='--', label=f'K choisi = {N_CLUSTERS}', linewidth=2)
plt.xlabel('Nombre de Clusters (K)', fontsize=12, fontweight='bold')
plt.ylabel('Inertie (Within-Cluster Sum of Squares)', fontsize=12, fontweight='bold')
plt.title('Méthode du Coude pour déterminer K optimal', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'elbow_method.png'), dpi=300, bbox_inches='tight')
plt.close()
print(f"   ✓ Méthode du coude sauvegardée: {OUTPUT_DIR}/elbow_method.png")

# Appliquer K-Means avec le nombre de clusters choisi
kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=10)
clusters = kmeans.fit_predict(X_train)

print(f"   ✓ Clustering effectué: {N_CLUSTERS} clusters")
print(f"   ✓ Inertie: {kmeans.inertia_:.2f}")

# Distribution des clusters
cluster_counts = pd.Series(clusters).value_counts().sort_index()
print("\n   Distribution des observations par cluster:")
for cluster_id, count in cluster_counts.items():
    print(f"      Cluster {cluster_id}: {count} observations ({count/len(clusters)*100:.1f}%)")

# Visualisation des clusters dans l'espace PCA
plt.figure(figsize=(10, 6))
colors = plt.cm.tab10(np.linspace(0, 1, N_CLUSTERS))

for cluster_id in range(N_CLUSTERS):
    mask = clusters == cluster_id
    plt.scatter(X_pca[mask, 0], X_pca[mask, 1], 
                c=[colors[cluster_id]], label=f'Cluster {cluster_id}',
                alpha=0.6, s=30, edgecolors='k', linewidth=0.5)

# Centroïdes
centroids_pca = pca.transform(kmeans.cluster_centers_)
plt.scatter(centroids_pca[:, 0], centroids_pca[:, 1], 
            c='red', marker='X', s=300, edgecolors='black', linewidth=2,
            label='Centroïdes', zorder=5)

plt.xlabel(f'PC1 ({explained_variance[0]*100:.1f}%)', fontsize=12, fontweight='bold')
plt.ylabel(f'PC2 ({explained_variance[1]*100:.1f}%)', fontsize=12, fontweight='bold')
plt.title(f'Clusters K-Means dans l\'espace PCA (K={N_CLUSTERS})', fontsize=14, fontweight='bold')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(alpha=0.3)
plt.axhline(y=0, color='k', linestyle='--', alpha=0.3)
plt.axvline(x=0, color='k', linestyle='--', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'kmeans_clusters.png'), dpi=300, bbox_inches='tight')
plt.close()
print(f"   ✓ Clusters visualisés: {OUTPUT_DIR}/kmeans_clusters.png")

# 4. MATRICE DE CORRÉLATION
print("\n[4/4] Analyse de corrélation...")

correlation_matrix = X_train.corr()

plt.figure(figsize=(10, 8))
# Matrice complète sans masque
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', 
            cmap='coolwarm', center=0, square=True, linewidths=1,
            cbar_kws={"shrink": 0.8})
plt.title('Matrice de Corrélation des Features', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'correlation_matrix.png'), dpi=300, bbox_inches='tight')
plt.close()
print(f"   ✓ Matrice de corrélation sauvegardée: {OUTPUT_DIR}/correlation_matrix.png")

# Sauvegarder les modèles
joblib.dump(pca, os.path.join(DATA_PATH, 'pca_model.pkl'))
joblib.dump(kmeans, os.path.join(DATA_PATH, 'kmeans_model.pkl'))
print("\n   ✓ Modèles PCA et K-Means sauvegardés")

# Sauvegarder les clusters
clusters_df = pd.DataFrame({'cluster': clusters})
clusters_df.to_csv(os.path.join(DATA_PATH, 'train_clusters.csv'), index=False)
print("   ✓ Clusters sauvegardés")

# RÉSUMÉ
print("\n" + "=" * 80)
print("RÉSUMÉ DE L'ANALYSE NON SUPERVISÉE")
print("=" * 80)
print(f"✓ PCA: {N_COMPONENTS_PCA} composantes expliquent {cumulative_variance[1]*100:.2f}% de la variance")
print(f"✓ K-Means: {N_CLUSTERS} clusters identifiés")
print(f"✓ Corrélations: matrice de corrélation calculée")
print(f"✓ Visualisations sauvegardées dans: {OUTPUT_DIR}/")
print("=" * 80)
print("\n✅ ANALYSE NON SUPERVISÉE TERMINÉE AVEC SUCCÈS!\n")
