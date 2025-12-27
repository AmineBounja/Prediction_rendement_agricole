# 🌾 Analyse Complète du Projet de Prévision du Rendement Agricole

Ce document présente une analyse détaillée du projet "projetCYP", expliquant son fonctionnement de A à Z.

## 1. 🎯 Objectif du Projet

L'objectif principal est de **prédire le rendement des cultures agricoles** (exprimé en hectogrammes par hectare, `hg/ha_yield`) en utilisant des techniques d'apprentissage automatique (Machine Learning).

Le projet vise à comprendre comment différents facteurs environnementaux et climatiques influencent la productivité agricole, permettant ainsi d'anticiper les récoltes et d'optimiser les ressources.

## 2. 📊 Données (Dataset)

Le dataset est la pierre angulaire du projet. Voici ses caractéristiques :

- **Fichier source** : `dataset/yield_df.csv`
- **Volume** : 28 242 observations.
- **Dimensions** : 8 colonnes initiale.
- **Période couverte** : De 1990 à 2013.

### 📝 Description des Variables

| Variable | Type | Description | Rôle |
|:---|:---|:---|:---|
| **Area** | Catégorielle | Le pays où la culture est produite. | Feature |
| **Item** | Catégorielle | Le type de culture (ex: Maïs, Blé, Pommes de terre). | Feature |
| **Year** | Numérique | L'année de la récolte (1990-2013). | Feature |
| **average_rain_fall_mm_per_year** | Numérique | Précipitations moyennes annuelles (en mm). | Feature |
| **pesticides_tonnes** | Numérique | Quantité totale de pesticides utilisée (en tonnes). | Feature |
| **avg_temp** | Numérique | Température moyenne annuelle (en °C). | Feature |
| **hg/ha_yield** | Numérique | **Cible (Target)**. Le rendement de la culture (hectogramme/hectare). | Target |

## 3. ⚙️ Méthodologie et Pipeline

Le projet suit un pipeline de Machine Learning rigoureux et structuré en plusieurs étapes clés.

### Étape 1 : Prétraitement (`src/preprocessing.py`)
Le nettoyage des données est crucial pour la performance des modèles.
1.  **Gestion des valeurs manquantes** : Remplacement par la médiane (numérique) ou le mode (catégoriel).
2.  **Traitement des Outliers (Valeurs aberrantes)** : Utilisation de la méthode IQR (Interquartile Range). Les valeurs extrêmes sont "plafonnées" (Capping) pour réduire leur impact sans perdre de données.
3.  **Encodage** : Transformation des variables textuelles (`Area`, `Item`) en nombres via `LabelEncoder`.
4.  **Normalisation** : Mise à l'échelle des variables numériques avec `StandardScaler` pour que toutes les features aient la même importance (moyenne=0, écart-type=1).
5.  **Division** : Séparation des données en ensemble d'entraînement (80%) et de test (20%).

### Étape 2 : Analyse Non Supervisée (`src/unsupervised_analysis.py`)
Avant de prédire, le projet explore la structure cachée des données pour découvrir des patterns.
-   **Matrice de Corrélation** : Visualisation des relations linéaires entre toutes les variables numériques pour identifier les facteurs qui influencent le rendement.
-   **PCA (Analyse en Composantes Principales)** : Réduction de la dimensionnalité pour visualiser les données en 2D.
-   **K-Means Clustering** : Regroupement des données en **5 clusters** distincts (déterminés par la méthode du coude) pour identifier des groupes de cultures/pays ayant des comportements similaires.

### Étape 3 : Modélisation (`src/train_models.py` & `src/optimize_models.py`)
Quatre algorithmes sont entraînés et comparés, du plus simple au plus complexe :

| Modèle | Type | Description |
|:---|:---|:---|
| **Linear Regression** | Baseline | Modèle linéaire simple établissant une relation directe. |
| **Ridge Regression** | Baseline | Régression linéaire avec régularisation L2 pour éviter le surapprentissage. |
| **Random Forest** | Avancé | Ensemble de 100 arbres de décision indépendants (Bagging). Robuste et performant. |
| **XGBoost** | Avancé | Ensemble d'arbres construits séquentiellement (Boosting). Souvent le plus performant sur ce type de données tabulaires. |

Une étape d'optimisation (tuning d'hyperparamètres) est prévue pour maximiser la précision des modèles avancés.

### Étape 4 : Évaluation (`src/evaluate_models.py`)
Les performances sont mesurées avec des métriques standards de régression :
-   **R² (Coefficient de détermination)** : Pourcentage de variance expliquée par le modèle. (Plus proche de 1 est mieux).
-   **RMSE (Root Mean Squared Error)** : Erreur moyenne quadratique (pénalise les fortes erreurs).
-   **MAE (Mean Absolute Error)** : Erreur moyenne absolue.

## 4. 💻 Application Utilisateur (`app_streamlit.py`)

Le projet se concrétise par une application web interactive développée avec **Streamlit**. Elle permet à un utilisateur final d'interagir avec les modèles sans écrire de code.

### Fonctionnalités de l'App :
1.  **🏠 Accueil** : Contexte du projet et statistiques clés.
2.  **📊 Exploration** : Visualisations interactives des données (distributions, corrélations, relations pluie/rendement, etc.).
3.  **🎯 Prédiction** : Formulaire pour saisir ses propres paramètres (Pays, Culture, Pluie, Température, Pesticides) et obtenir une estimation du rendement en temps réel grâce au meilleur modèle entraîné.
4.  **📈 Comparaison** : Tableaux de bord comparant les performances des différents modèles testés.

## 5. 🛠️ Stack Technique

-   **Langage** : Python
-   **Analyse de données** : Pandas, NumPy
-   **Machine Learning** : Scikit-learn, XGBoost
-   **Visualisation** : Matplotlib, Seaborn, Plotly (interactif)
-   **Interface Web** : Streamlit
-   **Persistance** : Joblib (sauvegarde des modèles .pkl)
-   **Framework Web** : Streamlit

## Conclusion

Ce projet est une solution complète "End-to-End" qui part de données brutes pour aboutir à un outil d'aide à la décision utilisable. Il combine une rigueur statistique (preprocessing, validation) avec une approche pratique (déploiement d'une app).
