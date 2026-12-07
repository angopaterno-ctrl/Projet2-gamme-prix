# Projet 2 : Classification des produits électroniques par gamme de prix

## Description
Collecte dynamique (infinite scroll + navigation multi-catégories) avec Selenium sur le catalogue `webscraper.io`, séparation stricte Train/Test avant nettoyage pour éviter toute fuite de données, comparaison de modèles de classification (Logistic Regression vs Random Forest) sans utiliser le prix en entrée, et déploiement via Streamlit.

## Structure du projet
- `collecte_selenium.py` : script Selenium (Edge) de collecte dynamique vers `donnees/donnees_brutes.csv`
- `nettoyage/nettoyage.py` : fonction déterministe unique `nettoyer_donnees()` et gestion des seuils
- `modelisation/projet2_workflow.ipynb` : notebook complet (split initial, EDA sur Train, modélisation, évaluation sur Test)
- `donnees/` : bases brutes, splits train/test bruts et `dataset_clean.csv`
- `modeles/` : pipeline sauvegardé (`meilleur_modele.joblib`) et métadonnées (`metadata.json`)
- `app.py` : application interactive Streamlit

## Installation et exécution (Windows PowerShell)
1. Créer et activer l'environnement virtuel :
   python -m venv environnement
   .\environnement\Scripts\Activate.ps1

2. Installer les dépendances :
   pip install -r requirements.txt

3. Collecter les données dynamiques :
   python collecte_selenium.py

4. Exécuter le notebook modelisation/projet2_workflow.ipynb pour entraîner et sauvegarder le modèle.

5. Lancer l'application Streamlit :
   streamlit run app.py  