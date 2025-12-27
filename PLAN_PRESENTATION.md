# 🎓 Guide de Présentation - Prévision du Rendement Agricole

Ce document détaille la structure de votre présentation (PPT), le contenu des slides, les figures à insérer et le discours suggéré pour vous et votre collègue.

---

## 🕒 Durée estimée : 10-15 minutes
## 👥 Répartition :
- **Présentateur A (Vous)** : Introduction, Données/Exploration, Analyse Non Supervisée.
- **Présentateur B (Collègue)** : Modélisation, Résultats, App Streamlit, Conclusion.

---

## Slide 1 : Titre et Introduction
**👤 Qui parle** : Présentateur A
**🖼️ Visuel** : Une belle image de champ agricole + Titre du projet + Vos Noms

### 📝 Ce qu'il faut écrire (Texte Slide)
*   **Titre** : Prévision du Rendement Agricole par Machine Learning
*   **Sous-titre** : Optimiser la production grâce à l'IA
*   **Contexte** : Projet Technologies IA - S1

### 🗣️ Ce qu'il faut dire (Discours)
> "Bonjour à tous. Aujourd'hui, nous allons vous présenter notre projet qui applique l'Intelligence Artificielle à un enjeu vital : l'agriculture. L'objectif est simple mais ambitieux : est-il possible de prédire combien une terre va produire (le rendement) avant même la récolte, en se basant uniquement sur des données climatiques et historiques ?"

---

## Slide 2: Sommaire
**👤 Qui parle** : Présentateur A
**🖼️ Visuel** : Liste à puces stylisée ou Icônes représentant chaque partie

### 📝 Ce qu'il faut écrire
1.  **Objectifs** : Comprendre le problème.
2.  **Données** : Analyse et Nettoyage.
3.  **Exploration** : Corrélations et Clusters.
4.  **Modélisation** : Stratégie et Algorithmes.
5.  **Résultats** : Performances et Comparaisons.
6.  **Démo** : Application Streamlit.

### 🗣️ Ce qu'il faut dire
> "Voici comment nous allons procéder. Nous commencerons par définir l'objectif du projet, puis nous plongerons dans les données. Ensuite, nous verrons comment l'analyse exploratoire a guidé nos choix de modélisation. Enfin, nous présenterons nos résultats avant de finir par une démonstration en direct de notre application."

---

## Slide 3 : Le Problème et l'Objectif
**👤 Qui parle** : Présentateur A
**🖼️ Visuel** :
```mermaid
graph LR
    Input1[🌧️ Pluie] --> Model(⚙️ Modèle IA)
    Input2[🌡️ Température] --> Model
    Input3[🧪 Pesticides] --> Model
    Input4[🌍 Pays/Culture] --> Model
    Model --> Output[🌾 Rendement (hg/ha)]
    
    style Model fill:#81C784,stroke:#2E7D32,stroke-width:2px,color:white
    style Output fill:#C8E6C9,stroke:#4CAF50,stroke-width:2px
```

### 📝 Ce qu'il faut écrire
*   **Problématique** : Le rendement dépend de facteurs complexes et variables.
*   **Objectif** : Créer un modèle prédictif précis (Régression).
*   **Variables Clés** : Pluie, Température, Pesticides, Pays, Culture.

### 🗣️ Ce qu'il faut dire
> "Le rendement agricole n'est pas le fruit du hasard. Il dépend de la pluie, de la température, des intrants comme les pesticides... Notre mission a été de capturer ces relations complexes dans un modèle mathématique. C'est un problème de RÉGRESSION, car nous cherchons à prédire une valeur chiffrée précise : la quantité récoltée par hectare."

---

## Slide 4 : Le Dataset & Nettoyage
**👤 Qui parle** : Présentateur A
**🖼️ Visuel** : Capture d'écran du `df.head()` ou stats simples (28k lignes) + Icônes de nettoyage

### 📝 Ce qu'il faut écrire
*   **Source** : Données FAO (1990-2013).
*   **Volume** : 28 242 observations.
*   **Preprocessing** :
    *   Nettoyage des valeurs manquantes.
    *   Encodage (LabelEncoder) pour Pays/Cultures.
    *   Standardisation (StandardScaler) pour les unités différentes.

### 🗣️ Ce qu'il faut dire
> "Pour y arriver, nous avons utilisé des données historiques couvrant 23 ans dans le monde entier. Mais ces données brutes n'étaient pas utilisables directement. Nous avons dû les nettoyer : gérer les trous, transformer les noms de pays en chiffres compréhensibles par la machine, et surtout standardiser les unités pour pouvoir comparer des millimètres de pluie avec des tonnes de pesticides."

---

## Slide 5 : Analyse Exploratoire (Corrélations)
**👤 Qui parle** : Présentateur A
**🖼️ Visuel** : **`visualizations/unsupervised/correlation_matrix.png`**

### 📝 Ce qu'il faut écrire
*   **Matrice de Corrélation** : Liens entre variables numériques.
*   **Constat** : Pas de corrélation linéaire "magique" évidente avec le rendement.
*   **Conclusion** : Le problème est non-linéaire -> Besoin de modèles complexes.

### 🗣️ Ce qu'il faut dire
> "Avant de modéliser, nous avons cherché des liens simples. Voici la matrice de corrélation. On remarque quelque chose d'intéressant : aucune case rouge foncée n'apparaît directement avec le 'Yield' (Rendement). Cela prouve qu'il n'y a pas UN seul facteur qui explique tout (comme 'plus il pleut, plus ça pousse'). La relation est complexe et non-linéaire, ce qui justifie l'utilisation de l'IA."

---

## Slide 6 : Analyse Non Supervisée (Clusters)
**👤 Qui parle** : Présentateur A
**🖼️ Visuel** : **`visualizations/unsupervised/kmeans_clusters.png`** (avec PCA Loadings à côté si possible)

### 📝 Ce qu'il faut écrire
*   **Approche** : PCA (Réduction de dimension) + K-Means.
*   **Résultat** : 5 Profils types (Clusters) identifiés.
*   **Utilité** : Segmentation des agricultures mondiales.

### 🗣️ Ce qu'il faut dire
> "Nous sommes allés plus loin avec une analyse non-supervisée. L'objectif était de voir si des groupes naturels se formaient. En utilisant la PCA pour simplifier les données et l'algorithme K-Means, nous avons identifié 5 clusters distincts de pays. Cela confirme que l'agriculture mondiale n'est pas uniforme : il y a bien des profils différents (climats tropicaux vs tempérés, agriculture intensive vs extensive) que notre modèle devra apprendre à gérer."

---

## Slide 7 : Stratégie de Modélisation
**👤 Qui parle** : Présentateur B (Changement de speaker)
**🖼️ Visuel** : Logos des algos (Linear, Ridge, RF, XGB) ou schéma du pipeline

### 📝 Ce qu'il faut écrire
*   **Baseline** : Régression Linéaire (pour comparer).
*   **Modèles Avancés** : Random Forest & XGBoost.
*   **Pourquoi ?** Capacité à gérer la non-linéarité et les interactions complexes.
*   **Optimisation** : RandomizedSearchCV (tuning d'hyperparamètres).

### 🗣️ Ce qu'il faut dire
> "(Je prends le relais). Pour la prédiction pure, nous avons adopté une approche progressive. D'abord, des modèles simples (Baseline) pour voir. Puis, des poids lourds de l'IA : Random Forest et XGBoost. Ce sont des algorithmes d'ensemble (arbres de décision) qui sont excellents pour capturer les règles complexes que mon collègue a mentionnées plus tôt."

---

## Slide 8 : Résultats & Comparaison
**👤 Qui parle** : Présentateur B
**🖼️ Visuel** : Capture du tableau `final_metrics.csv` ou graphiques en barres (R²)

### 📝 Ce qu'il faut écrire
*   **Performance (R² Score)** :
    *   Linear Regression : ~8% (Échec).
    *   **Random Forest / XGBoost : ~98% (Succès !)**.
*   **Précision (MAE)** : Erreur moyenne de ~6 000 hg/ha (env. 6%).

### 🗣️ Ce qu'il faut dire
> "Les résultats sont sans appel. Regardez l'écart énorme. La régression linéaire (en bas) échoue avec 8% de réussite : preuve que le problème n'est pas linéaire. Par contre, le Random Forest atteint un score impressionnant de 98% (R²). Concrètement, cela signifie que notre modèle comprend quasiment toute la logique de production agricole. Son erreur moyenne n'est que de 6%, ce qui est très fiable."

---

## Slide 9 : Analyse des Prédictions
**👤 Qui parle** : Présentateur B
**🖼️ Visuel** : **`visualizations/evaluation/predictions_vs_actual.png`**

### 📝 Ce qu'il faut écrire
*   **Prédictions vs Réel** : Alignement quasi-parfait sur la diagonale.
*   **Interprétation** : Le modèle est robuste sur toute la plage de valeurs (faibles et hauts rendements).

### 🗣️ Ce qu'il faut dire
> "Pour prouver que ce chiffre de 98% n'est pas juste de la chance, voici le graphique Prédictions (axe Y) contre Réalité (axe X). Idéalement, tout doit être sur la ligne rouge. Comme vous le voyez, les points sont extrêmement bien alignés. Le modèle est robuste : il prédit aussi bien les faibles récoltes que les récoltes exceptionnelles."

---

## Slide 10 : Démo de l'Application (Screenshots/Live)
**👤 Qui parle** : Présentateur B
**🖼️ Visuel** : Screenshots de l'app Streamlit (Page Prédiction avec le gros chiffre vert)

### 📝 Ce qu'il faut écrire
*   **Outil** : Application Web (Streamlit).
*   **Fonctionnalités** :
    *   Simulation interactive.
    *   Visualisation des données.
    *   Comparaison des modèles.
*   **Usage** : Outil d'aide à la décision pour un agronome.

### 🗣️ Ce qu'il faut dire
> "Un modèle qui reste dans le code ne sert à rien. Nous l'avons déployé dans une application interactive pour l'utilisateur final. (Démo rapide ou commentaire des images). Ici, un agronome peut choisir son pays, simuler une baisse de pluie ou une hausse de température, et voir instantanément l'impact prévu sur sa récolte."

---

## Slide 11 : Conclusion
**👤 Qui parle** : Les deux (A ou B conclut)
**🖼️ Visuel** : Points clés + "Merci"

### 📝 Ce qu'il faut écrire
*   **Bilan** : Objectif atteint (Modèle performant).
*   **Limites** : RMSE un peu élevé (quelques erreurs rares).
*   **Perspectives** : Ajouter des données de sol (pH) ou images satellites.

### 🗣️ Ce qu'il faut dire
> "Pour conclure, ce projet montre que l'IA peut fiablement anticiper la production alimentaire mondiale à partir de données climatiques. Notre modèle est prêt à l'emploi. Pour aller encore plus loin, nous pourrions ajouter la qualité du sol ou des images satellites pour affiner encore ces 2% d'erreur restants. Merci de votre attention, nous sommes prêts pour vos questions !"
