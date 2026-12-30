# Rapport de Mini-Projet Machine Learning

**Établissement :** Institut Supérieur d'Informatique du Kef (ISI Kef)  
**Département :** Informatique — Filière L3 (AU : 2025-2026)  
**Matière :** Machine Learning — **Enseignante :** Raouia BOUABDALLAH  
**Équipe :** Malek Boukhari, Islem Touaiti, Dhia Elhak Ammeri  
**Sujet :** Construction, Évaluation et Déploiement d'un Modèle de Prédiction des Coûts Médicaux avec API Flask et Application Web

---

## 1. Introduction et objectif du projet

Ce mini-projet a pour objectif de concevoir un système complet de Machine Learning, depuis l'analyse exploratoire d'un jeu de données jusqu'au déploiement d'un modèle prédictif accessible via une API REST Python (Flask) et une application web interactive.

Le problème traité consiste à prédire les **frais médicaux annuels (`charges`)** d'un assuré à partir de 6 caractéristiques démographiques et comportementales (`age`, `sex`, `bmi`, `children`, `smoker`, `region`). Il s'agit d'une tâche de **régression supervisée**.

---

## 2. Description du jeu de données

Le jeu de données (`data/insurance.csv`, 1 200 observations et 7 colonnes) présente les variables suivantes :

- **Variables numériques :**
  - `age` (`int64`) : âge du bénéficiaire (18 à 64 ans)
  - `bmi` (`float64`) : indice de masse corporelle (kg/m²)
  - `children` (`int64`) : nombre d'enfants à charge (0 à 5)
  - `charges` (`float64`, **cible**) : frais médicaux annuels en USD
- **Variables catégorielles :**
  - `sex` (`object`) : `female`, `male`
  - `smoker` (`object`) : `yes`, `no`
  - `region` (`object`) : `northeast`, `northwest`, `southeast`, `southwest`

### Qualité des données et analyse exploratoire (Seaborn)
L'analyse effectuée par `src/eda.py` vérifie l'absence totale de valeurs manquantes et génère 5 graphiques :
1. `eda_distribution_charges.png` : distribution asymétrique à droite des coûts médicaux et fort écart entre fumeurs et non-fumeurs.
2. `eda_correlation_heatmap.png` : matrice de corrélation mettant en évidence l'impact prépondérant de `smoker`, suivi de `age` et `bmi`.
3. `eda_age_bmi_smoker.png` : visualisation bivariée montrant l'effet multiplicatif entre `smoker=yes` et `bmi >= 30`.
4. `eda_pairplot.png` : vue globale des relations et distributions par statut fumeur.
5. `eda_region_children.png` : répartition des charges par région et par taille de foyer.

---

## 3. Modélisation et justification du modèle choisi

Dans `src/train_and_evaluate.py`, les données sont divisées en **80 % apprentissage** et **20 % test** (`random_state=42`).  
Un `ColumnTransformer` standardise les variables numériques (`StandardScaler`) et encode les variables catégorielles (`OneHotEncoder(drop="first")`).

Quatre modèles sont entraînés et comparés :
1. **Régression Linéaire** (`LinearRegression`)
2. **Régression Polynomiale de degré 2** (`PolynomialFeatures(degree=2)` + `Ridge(alpha=10.0)`)
3. **K-Nearest Neighbors** (`KNeighborsRegressor(n_neighbors=7, weights="distance")`)
4. **Arbre de Décision** (`DecisionTreeRegressor(max_depth=5, min_samples_leaf=8)`)

**Justification :** La relation entre les variables explicatives et les frais médicaux comporte des effets non linéaires importants (notamment la courbure liée à l'âge et l'interaction `smoker × bmi`). La **Régression Polynomiale de degré 2** modélise explicitement ces interactions tout en évitant le surapprentissage grâce à la régularisation Ridge.

---

## 4. Évaluation du modèle et interprétation

Les modèles sont évalués sur le jeu de test à l'aide des métriques de régression demandées :
- **MAE** (Mean Absolute Error)
- **MSE** (Mean Squared Error)
- **RMSE** (Root Mean Squared Error)
- **R²** (Coefficient de détermination, calculé sur train et test pour vérifier la généralisation)

L'évaluation produit :
- Le tableau comparatif (`outputs/model_comparison.csv` et `models/model_metadata.json`).
- Le **graphique résiduel** (`outputs/figures/residual_plot.png`) traçant `y_test - y_pred` en fonction de `y_pred` ainsi que l'histogramme des résidus, afin de vérifier l'absence de biais systématique et le centrage autour de zéro.
- Le graphique **réel vs prédit** (`outputs/figures/actual_vs_predicted.png`).

---

## 5. Déploiement du modèle (API + application web)

Le meilleur pipeline scikit-learn est sauvegardé dans `models/best_model.joblib`.

### API Flask (`app.py`)
- `GET /api/health` : statut du serveur et du modèle chargé.
- `GET /api/model-info` : métriques, paramètres et résumé EDA.
- `POST /api/predict` : validation stricte du JSON d'entrée et retour de la prédiction (`predicted_charges`, `estimated_interval`, `risk_profile`, `factors_analysis`).
- `GET /api/docs` : documentation structurée des endpoints.

### Application Web (`templates/index.html`, `static/css/style.css`, `static/js/app.js`)
L'interface propose :
- Un **simulateur interactif** avec profils d'exemple et calculateur d'IMC intégré.
- Un **inspecteur JSON** affichant en direct la requête envoyée et la réponse reçue de l'API.
- Un **onglet Analyse & Performance** présentant les métriques, la table comparative et les graphiques Seaborn.
- Un **onglet Documentation API** avec exemples `curl` et test direct de l'API.

---

## 6. Conclusion et pistes d'amélioration

Le projet répond à toutes les étapes demandées : EDA complète, comparaison de modèles de régression, évaluation par MAE/MSE/RMSE et graphique résiduel, sauvegarde Joblib, déploiement d'une API Flask documentée et testée, et interface web claire et réactive.

**Pistes d'amélioration :**
- Intégrer des modèles ensemblistes (Random Forest, Gradient Boosting) avec recherche d'hyperparamètres par `GridSearchCV`.
- Ajouter la validation croisée k-fold pour une estimation encore plus robuste des métriques.
- Déployer l'application via Docker avec Gunicorn pour un environnement de production.
