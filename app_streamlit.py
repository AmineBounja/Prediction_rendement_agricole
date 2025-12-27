"""
Application Streamlit pour la Prévision du Rendement Agricole

Cette application permet de:
- Visualiser les données et les analyses
- Faire des prédictions interactives
- Comparer les performances des modèles
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os
from pathlib import Path

# Configuration de la page
st.set_page_config(
    page_title="Prévision du Rendement Agricole",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Style CSS personnalisé
st.markdown("""
    <style>
    .main-header {
        font-size: 42px;
        font-weight: bold;
        color: #2E7D32;
        text-align: center;
        padding: 20px;
    }
    .sub-header {
        font-size: 24px;
        font-weight: bold;
        color: #558B2F;
        margin-top: 20px;
    }
    .metric-card {
        background-color: #F1F8E9;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)

# Chargement des données et modèles
@st.cache_data
def load_data():
    """Charger les données nettoyées"""
    try:
        data = pd.read_csv('data/cleaned_data.csv')
        return data
    except:
        return None

@st.cache_resource
def load_models():
    """Charger tous les modèles optimisés"""
    models = {}
    model_names = ['Linear_Regression', 'Ridge_Regression', 'Random_Forest', 'XGBoost']
    
    for name in model_names:
        try:
            model_path = f'models/optimized_models/{name}.pkl'
            models[name] = joblib.load(model_path)
        except:
            pass
    
    return models

@st.cache_resource
def load_preprocessors():
    """Charger les preprocesseurs"""
    prep = {}
    try:
        prep['scaler'] = joblib.load('data/scaler.pkl')
        prep['le_area'] = joblib.load('data/label_encoder_area.pkl')
        prep['le_item'] = joblib.load('data/label_encoder_item.pkl')
    except:
        pass
    return prep

@st.cache_data
def load_metrics():
    """Charger les métriques des modèles"""
    try:
        metrics = pd.read_csv('visualizations/evaluation/final_metrics.csv')
        return metrics
    except:
        return None

# Sidebar
st.sidebar.markdown("# 🌾 Navigation")
page = st.sidebar.radio(
    "Choisir une page",
    ["🏠 Accueil", "📊 Exploration des Données", "🎯 Prédiction", "📈 Comparaison des Modèles"]
)

# Charger les données
data = load_data()
models = load_models()
prep = load_preprocessors()
metrics = load_metrics()

# ==================== PAGE ACCUEIL ====================
if page == "🏠 Accueil":
    st.markdown('<div class="main-header">🌾 Prévision du Rendement Agricole</div>', unsafe_allow_html=True)
    
    st.markdown("""
    ### Bienvenue dans l'application de prévision du rendement agricole!
    
    Cette application utilise des techniques de Machine Learning pour prédire le rendement des cultures
    en fonction de facteurs climatiques et environnementaux.
    """)
    
    # Statistiques du dataset
    if data is not None:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("📊 Observations", f"{len(data):,}")
        with col2:
            st.metric("🌍 Pays", data['Area'].nunique())
        with col3:
            st.metric("🌱 Cultures", data['Item'].nunique())
        with col4:
            st.metric("📅 Années", f"{data['Year'].min()} - {data['Year'].max()}")
    
    st.markdown("---")
    
    # Description du projet
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🎯 Objectif")
        st.write("""
        Prédire le rendement agricole (en hg/ha) en utilisant:
        - 🌍 Le pays et le type de culture
        - 📅 L'année
        - 🌧️ Les précipitations moyennes
        - 🌡️ La température moyenne
        - 🧪 L'utilisation de pesticides
        """)
    
    with col2:
        st.markdown("### 🤖 Modèles Utilisés")
        st.write("""
        **Baseline:**
        - 📉 Linear Regression
        - 📊 Ridge Regression
        
        **Avancés:**
        - 🌳 Random Forest
        - ⚡ XGBoost
        """)
    
    if metrics is not None:
        st.markdown("### 🏆 Performance du Meilleur Modèle")
        best = metrics.iloc[0]
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Modèle", best['Model'].replace('_', ' '))
        with col2:
            st.metric("R²", f"{best['R²']:.4f}")
        with col3:
            st.metric("RMSE", f"{best['RMSE']:,.0f}")
        with col4:
            st.metric("MAE", f"{best['MAE']:,.0f}")

# ==================== PAGE EXPLORATION ====================
elif page == "📊 Exploration des Données":
    st.markdown('<div class="main-header">📊 Exploration des Données</div>', unsafe_allow_html=True)
    
    if data is not None:
        tab1, tab2, tab3 = st.tabs(["📋 Données", "📈 Visualisations", "🔍 Analyse Non Supervisée"])
        
        with tab1:
            st.markdown("### Aperçu des données")
            st.dataframe(data.head(100), use_container_width=True)
            
            st.markdown("### Statistiques descriptives")
            st.dataframe(data.describe(), use_container_width=True)
        
        with tab2:
            st.markdown("### Distribution du Rendement")
            
            fig = px.histogram(data, x='hg/ha_yield', nbins=50,
                              title='Distribution du Rendement Agricole',
                              labels={'hg/ha_yield': 'Rendement (hg/ha)'})
            fig.update_traces(marker_color='green', marker_line_color='darkgreen')
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("### Top 10 des Pays par Rendement Moyen")
            top_countries = data.groupby('Area')['hg/ha_yield'].mean().sort_values(ascending=False).head(10)
            
            fig = px.bar(x=top_countries.values, y=top_countries.index, orientation='h',
                        labels={'x': 'Rendement Moyen (hg/ha)', 'y': 'Pays'},
                        title='Top 10 des Pays par Rendement Moyen')
            fig.update_traces(marker_color='steelblue')
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("### Évolution du Rendement par Année")
            yearly_yield = data.groupby('Year')['hg/ha_yield'].mean().reset_index()
            
            fig = px.line(yearly_yield, x='Year', y='hg/ha_yield',
                         title='Évolution du Rendement Moyen au Fil du Temps',
                         labels={'hg/ha_yield': 'Rendement Moyen (hg/ha)', 'Year': 'Année'})
            fig.update_traces(line_color='green', line_width=3)
            st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            st.markdown("### 1️⃣ Analyse des Corrélations")
            st.write("Relations linéaires entre les variables numériques.")
            try:
                st.image('visualizations/unsupervised/correlation_matrix.png', caption='Matrice de Corrélation')
            except:
                st.info("Visualisation non disponible.")

            st.markdown("---")
            st.markdown("### 2️⃣ Analyse en Composantes Principales (PCA)")
            st.write("Réduction de dimension pour visualiser la structure des données.")
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Variance Expliquée & Projection**")
                try:
                    st.image('visualizations/unsupervised/pca_analysis.png', caption='Variance et Projection 2D')
                except:
                    st.info("Visualisation PCA non disponible.")
            
            with col2:
                st.markdown("**Contribution des Features (Loadings)**")
                try:
                    st.image('visualizations/unsupervised/pca_loadings.png', caption='Importance des variables sur les axes')
                except:
                    st.info("Visualisation Loadings non disponible.")

            st.markdown("---")
            st.markdown("### 3️⃣ Clustering (Segmentation)")
            st.write("Regroupement automatique des profils agricoles similaires.")

            col3, col4 = st.columns(2)
            with col3:
                st.markdown("**Détermination du nombre de clusters**")
                try:
                    st.image('visualizations/unsupervised/elbow_method.png', caption='Méthode du Coude (Elbow Method)')
                except:
                    st.info("Visualisation Coude non disponible.")
            
            with col4:
                st.markdown("**Visualisation des Clusters**")
                try:
                    st.image('visualizations/unsupervised/kmeans_clusters.png', caption='Projection des Clusters sur les axes PCA')
                except:
                    st.info("Visualisation Clusters non disponible.")
    else:
        st.error("⚠️ Données non disponibles. Exécutez d'abord preprocessing.py")

# ==================== PAGE PRÉDICTION ====================
elif page == "🎯 Prédiction":
    st.markdown('<div class="main-header">🎯 Prédiction du Rendement</div>', unsafe_allow_html=True)
    
    if models and prep and data is not None:
        st.markdown("### 📝 Saisissez les caractéristiques de la culture")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Sélection du pays
            countries = sorted(data['Area'].unique())
            selected_country = st.selectbox("🌍 Pays", countries)
            
            # Sélection de la culture
            crops = sorted(data['Item'].unique())
            selected_crop = st.selectbox("🌱 Type de Culture", crops)
            
            # Année
            year = st.slider("📅 Année", 
                           int(data['Year'].min()), 
                           int(data['Year'].max()) + 5, 
                           2020)
        
        with col2:
            # Précipitations
            rainfall = st.number_input("🌧️ Précipitations (mm/an)", 
                                      min_value=0.0, 
                                      max_value=5000.0, 
                                      value=1000.0,
                                      step=10.0)
            
            # Pesticides
            pesticides = st.number_input("🧪 Pesticides (tonnes)", 
                                        min_value=0.0, 
                                        max_value=50000.0, 
                                        value=100.0,
                                        step=10.0)
            
            # Température
            temperature = st.number_input("🌡️ Température Moyenne (°C)", 
                                         min_value=-20.0, 
                                         max_value=50.0, 
                                         value=20.0,
                                         step=0.5)
        
        # Sélection du modèle
        st.markdown("### 🤖 Choisissez un modèle")
        model_choice = st.selectbox("Modèle", list(models.keys()))
        
        # Bouton de prédiction
        if st.button("🚀 Prédire le Rendement", type="primary"):
            try:
                # Encoder les variables catégorielles
                area_encoded = prep['le_area'].transform([selected_country])[0]
                item_encoded = prep['le_item'].transform([selected_crop])[0]
                
                # Créer le vecteur de features
                features = pd.DataFrame({
                    'Year': [year],
                    'average_rain_fall_mm_per_year': [rainfall],
                    'pesticides_tonnes': [pesticides],
                    'avg_temp': [temperature],
                    'Area_encoded': [area_encoded],
                    'Item_encoded': [item_encoded]
                })
                
                # Normaliser
                features_scaled = prep['scaler'].transform(features)
                
                # Prédiction
                prediction = models[model_choice].predict(features_scaled)[0]
                
                # Affichage
                st.markdown("---")
                st.markdown("### 🎉 Résultat de la Prédiction")
                
                col1, col2, col3 = st.columns([1, 2, 1])
                with col2:
                    st.markdown(f"""
                    <div style='text-align: center; padding: 30px; background-color: #E8F5E9; 
                    border-radius: 15px; border: 3px solid #4CAF50;'>
                        <h1 style='color: #2E7D32; font-size: 48px; margin: 0;'>
                            {prediction:,.0f} hg/ha
                        </h1>
                        <p style='color: #558B2F; font-size: 18px; margin-top: 10px;'>
                            Rendement Prédit
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown(f"""
                #### 📋 Résumé des Paramètres:
                - **Pays**: {selected_country}
                - **Culture**: {selected_crop}
                - **Année**: {year}
                - **Précipitations**: {rainfall:,.0f} mm/an
                - **Pesticides**: {pesticides:,.0f} tonnes
                - **Température**: {temperature:.1f}°C
                - **Modèle utilisé**: {model_choice.replace('_', ' ')}
                """)
                
            except Exception as e:
                st.error(f"❌ Erreur lors de la prédiction: {str(e)}")
    else:
        st.error("⚠️ Modèles ou preprocesseurs non disponibles. Exécutez tous les scripts de prétraitement et d'entraînement.")

# ==================== PAGE COMPARAISON ====================
elif page == "📈 Comparaison des Modèles":
    st.markdown('<div class="main-header">📈 Comparaison des Modèles</div>', unsafe_allow_html=True)
    
    if metrics is not None:
        st.markdown("### 📊 Performance des Modèles")
        
        # Tableau des métriques
        st.dataframe(metrics.style.highlight_max(axis=0, subset=['R²']).highlight_min(axis=0, subset=['RMSE', 'MAE', 'MAPE']), 
                    use_container_width=True)
        
        # Visualisations comparatives
        tab1, tab2, tab3 = st.tabs(["📊 Métriques", "🎯 Prédictions vs Réel", "🔍 Feature Importance"])
        
        with tab1:
            col1, col2 = st.columns(2)
            
            with col1:
                fig = px.bar(metrics, x='Model', y='R²', 
                           title='Coefficient de Détermination (R²)',
                           labels={'R²': 'R² Score', 'Model': 'Modèle'})
                fig.update_traces(marker_color='steelblue')
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                fig = px.bar(metrics, x='Model', y='RMSE',
                           title='Root Mean Squared Error (RMSE)',
                           labels={'RMSE': 'RMSE', 'Model': 'Modèle'})
                fig.update_traces(marker_color='coral')
                st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            st.markdown("### Prédictions vs Valeurs Réelles")
            try:
                st.image('visualizations/evaluation/predictions_vs_actual.png')
            except:
                st.info("Exécutez d'abord le script evaluate_models.py")
            
            st.markdown("### Analyse des Résidus")
            try:
                st.image('visualizations/evaluation/residuals_plot.png')
            except:
                st.info("Exécutez d'abord le script evaluate_models.py")
        
        with tab3:
            st.markdown("### Importance des Features (Modèles Arborescents)")
            try:
                st.image('visualizations/evaluation/feature_importance.png')
            except:
                st.info("Exécutez d'abord le script evaluate_models.py")
    else:
        st.error("⚠️ Métriques non disponibles. Exécutez d'abord evaluate_models.py")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #757575; padding: 20px;'>
    <p>🌾 Application de Prévision du Rendement Agricole | Développée avec Streamlit & Machine Learning</p>
</div>
""", unsafe_allow_html=True)
