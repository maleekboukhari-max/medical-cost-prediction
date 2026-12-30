# MédiCoût AI — Prédiction des coûts médicaux

Mini-projet de Machine Learning réalisé dans le cadre du cours de Machine Learning à l'Institut Supérieur d'Informatique du Kef (ISI Kef).

Le projet estime les frais médicaux annuels (`charges`, en USD) à partir de six caractéristiques : âge, sexe, IMC, nombre d'enfants, statut fumeur et région. Il couvre le cycle complet d'un projet ML : exploration des données, entraînement et comparaison de modèles, évaluation, sauvegarde du pipeline, API REST Flask et interface web.

## Fonctionnalités

- Analyse exploratoire des données (EDA) et visualisations.
- Entraînement et comparaison de quatre modèles de régression.
- Évaluation avec MAE, MSE, RMSE et coefficient R².
- Sauvegarde du meilleur pipeline avec Joblib.
- API Flask avec les endpoints de santé, d'information modèle et de prédiction.
- Interface web interactive pour effectuer une prédiction et consulter les performances.
- Tests automatisés de l'API avec pytest.

## Technologies

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib, Flask, HTML, CSS, JavaScript, pytest.

## Structure du dépôt

```text
.
├── app.py
├── requirements.txt
├── data/
│   └── insurance.csv
├── docs/
│   ├── API_DOCUMENTATION.md
│   └── postman_collection.json
├── models/
│   ├── best_model.joblib
│   └── model_metadata.json
├── outputs/
│   ├── eda_summary.json
│   ├── model_comparison.csv
│   └── figures/
├── rapport/
│   ├── RAPPORT_MINI_PROJET.md
│   └── Rapport_Mini_Projet_ML.pdf
├── src/
│   ├── eda.py
│   ├── generate_dataset.py
│   └── train_and_evaluate.py
├── static/
│   ├── css/
│   ├── figures/
│   └── js/
├── templates/
│   └── index.html
└── tests/
    └── test_api.py
```

## Installation

Prérequis : Python 3 et pip.

1. Cloner le dépôt et se placer dans son dossier :
   ```bash
   git clone <URL_DU_DEPOT>
   cd <NOM_DU_DEPOT>
   ```

2. (Recommandé) Créer et activer un environnement virtuel :
   ```bash
   python -m venv .venv
   ```
   Sous Windows PowerShell :
   ```powershell
   .venv\Scripts\Activate.ps1
   ```

3. Installer les dépendances :
   ```bash
   python -m pip install -r requirements.txt
   ```

## Lancer l'application

Le dépôt contient déjà le jeu de données, le modèle entraîné et ses fichiers de résultats. Pour démarrer directement l'application :

```bash
python app.py
```

Puis ouvrir http://127.0.0.1:5000 dans le navigateur.

## Reproduire l'analyse et l'entraînement

Pour relancer les étapes de préparation et d'entraînement :

```bash
python -m src.eda
python -m src.train_and_evaluate
```

Ces commandes régénèrent les sorties d'analyse et le modèle sauvegardé.

## Exécuter les tests

```bash
python -m pytest -v
```

## API

Les principaux endpoints sont :

| Méthode | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Vérifier l'état de l'API et le chargement du modèle |
| GET | `/api/model-info` | Consulter les informations et métriques du modèle |
| POST | `/api/predict` | Obtenir une estimation à partir des caractéristiques fournies |
| GET | `/api/docs` | Consulter la documentation API intégrée |

La documentation détaillée et les exemples de requêtes sont disponibles dans [`docs/API_DOCUMENTATION.md`](docs/API_DOCUMENTATION.md). Une collection Postman est également fournie dans `docs/`.

## Résultats

Le modèle retenu dans l'exécution fournie est une régression polynomiale de degré 2 régularisée par Ridge.

| Métrique sur le jeu de test | Valeur |
|---|---:|
| MAE | 1 943.58 |
| RMSE | 2 613.11 |
| R² test | 0.9162 |

Ces résultats correspondent à l'exécution enregistrée dans `models/model_metadata.json` et peuvent varier si le jeu de données ou la procédure d'entraînement est modifié.

## Rapport

Le rapport détaillé du mini-projet est disponible dans le dossier [`rapport/`](rapport/), aux formats Markdown et PDF.

## Auteurs

Projet réalisé en équipe dans le cadre du cours de Machine Learning — ISI Kef.
