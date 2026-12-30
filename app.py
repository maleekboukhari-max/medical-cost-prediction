"""
Étape 4 & 5 : API REST Flask et serveur de l'application web.
Expose les endpoints /api/health, /api/model-info, /api/predict, /api/docs
et sert l'interface web interactive sur /.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from src.train_and_evaluate import FEATURE_COLUMNS, train_and_evaluate

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"
EDA_SUMMARY_PATH = BASE_DIR / "outputs" / "eda_summary.json"

ALLOWED_SEX = {"male", "female"}
ALLOWED_SMOKER = {"yes", "no"}
ALLOWED_REGIONS = {"northeast", "northwest", "southeast", "southwest"}

app = Flask(__name__, template_folder="templates", static_folder="static")

_state: dict[str, Any] = {
    "model": None,
    "metadata": None,
    "eda": None,
}


def load_artifacts(auto_train: bool = True) -> None:
    """Charge le modèle joblib et les métadonnées ; entraîne si absent."""
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        if not auto_train:
            raise FileNotFoundError("Modèle introuvable. Exécutez python -m src.train_and_evaluate.")
        train_and_evaluate()

    _state["model"] = joblib.load(MODEL_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        _state["metadata"] = json.load(f)

    if EDA_SUMMARY_PATH.exists():
        with open(EDA_SUMMARY_PATH, "r", encoding="utf-8") as f:
            _state["eda"] = json.load(f)


def validate_prediction_payload(payload: Any) -> tuple[dict[str, Any] | None, list[str]]:
    """Valide et normalise les données d'entrée reçues par POST /api/predict."""
    if not isinstance(payload, dict):
        return None, ["Le corps de la requête doit être un objet JSON valide."]

    errors: list[str] = []

    missing = [field for field in FEATURE_COLUMNS if field not in payload]
    if missing:
        errors.append(f"Champs manquants : {', '.join(missing)}.")
        return None, errors

    try:
        age = int(payload["age"])
        if not (18 <= age <= 100):
            errors.append("Le champ 'age' doit être compris entre 18 et 100.")
    except (TypeError, ValueError):
        errors.append("Le champ 'age' doit être un entier.")
        age = 0

    try:
        bmi = float(payload["bmi"])
        if not (10.0 <= bmi <= 70.0):
            errors.append("Le champ 'bmi' (IMC) doit être compris entre 10 et 70.")
    except (TypeError, ValueError):
        errors.append("Le champ 'bmi' doit être un nombre.")
        bmi = 0.0

    try:
        children = int(payload["children"])
        if not (0 <= children <= 15):
            errors.append("Le champ 'children' doit être compris entre 0 et 15.")
    except (TypeError, ValueError):
        errors.append("Le champ 'children' doit être un entier.")
        children = 0

    sex = str(payload["sex"]).strip().lower()
    if sex not in ALLOWED_SEX:
        errors.append("Le champ 'sex' doit valoir 'male' ou 'female'.")

    smoker = str(payload["smoker"]).strip().lower()
    if smoker not in ALLOWED_SMOKER:
        errors.append("Le champ 'smoker' doit valoir 'yes' ou 'no'.")

    region = str(payload["region"]).strip().lower()
    if region not in ALLOWED_REGIONS:
        errors.append(
            "Le champ 'region' doit valoir 'northeast', 'northwest', 'southeast' ou 'southwest'."
        )

    if errors:
        return None, errors

    cleaned = {
        "age": age,
        "sex": sex,
        "bmi": round(bmi, 2),
        "children": children,
        "smoker": smoker,
        "region": region,
    }
    return cleaned, []


def classify_risk_and_factors(data: dict[str, Any], predicted: float) -> tuple[dict[str, str], list[str]]:
    """Détermine la catégorie de coût et les principaux facteurs explicatifs."""
    if predicted < 6000:
        risk = {"level": "Faible", "badge": "low"}
    elif predicted < 15000:
        risk = {"level": "Modéré", "badge": "moderate"}
    elif predicted < 30000:
        risk = {"level": "Élevé", "badge": "high"}
    else:
        risk = {"level": "Très élevé", "badge": "critical"}

    factors: list[str] = []
    if data["smoker"] == "yes":
        factors.append("Le tabagisme actif est le principal facteur d'augmentation des coûts.")
    else:
        factors.append("Statut non-fumeur : réduit fortement le risque de frais élevés.")

    if data["bmi"] >= 30:
        factors.append(f"IMC élevé ({data['bmi']:.1f} ≥ 30) : impact amplifié surtout chez les fumeurs.")
    elif data["bmi"] < 18.5:
        factors.append(f"IMC inférieur à 18.5 ({data['bmi']:.1f}) : insuffisance pondérale.")
    else:
        factors.append(f"IMC dans la plage courante ({data['bmi']:.1f}).")

    if data["age"] >= 50:
        factors.append(f"Âge avancé ({data['age']} ans) : hausse progressive des frais médicaux.")
    if data["children"] > 0:
        factors.append(f"{data['children']} enfant(s) à charge (+ frais familiaux modérés).")

    return risk, factors


@app.route("/")
def index() -> str:
    """Page d'accueil de l'application web."""
    if _state["model"] is None:
        load_artifacts()
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def api_health():
    """Vérification de l'état du serveur et du modèle."""
    if _state["model"] is None:
        load_artifacts()
    meta = _state["metadata"] or {}
    return jsonify(
        {
            "status": "ok",
            "model_loaded": _state["model"] is not None,
            "model_name": meta.get("best_model_name"),
            "trained_at": meta.get("trained_at"),
        }
    )


@app.route("/api/model-info", methods=["GET"])
def api_model_info():
    """Retourne les métriques du modèle, la comparaison et le résumé EDA."""
    if _state["model"] is None:
        load_artifacts()
    return jsonify(
        {
            "metadata": _state["metadata"],
            "eda": _state["eda"],
        }
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Effectue une prédiction des coûts médicaux annuels à partir d'un JSON."""
    if _state["model"] is None:
        load_artifacts()

    payload = request.get_json(silent=True)
    cleaned, errors = validate_prediction_payload(payload)
    if errors or cleaned is None:
        return jsonify({"error": "Données d'entrée invalides", "details": errors}), 400

    input_df = pd.DataFrame([cleaned], columns=FEATURE_COLUMNS)
    raw_pred = float(_state["model"].predict(input_df)[0])
    predicted_charges = round(max(raw_pred, 0.0), 2)

    meta = _state["metadata"] or {}
    rmse = float(meta.get("best_metrics", {}).get("RMSE", 2500.0))
    lower_bound = round(max(predicted_charges - rmse, 0.0), 2)
    upper_bound = round(predicted_charges + rmse, 2)

    risk, factors = classify_risk_and_factors(cleaned, predicted_charges)

    return jsonify(
        {
            "predicted_charges": predicted_charges,
            "currency": "USD",
            "estimated_interval": {
                "min": lower_bound,
                "max": upper_bound,
                "margin_rmse": round(rmse, 2),
            },
            "risk_profile": risk,
            "factors_analysis": factors,
            "model_used": meta.get("best_model_name"),
            "input_received": cleaned,
        }
    )


@app.route("/api/docs", methods=["GET"])
def api_docs():
    """Documentation structurée des endpoints de l'API."""
    return jsonify(
        {
            "service": "API Prédiction Coûts Médicaux",
            "version": "1.0.0",
            "endpoints": [
                {
                    "method": "GET",
                    "path": "/api/health",
                    "description": "Vérifie que l'API et le modèle sont opérationnels.",
                },
                {
                    "method": "GET",
                    "path": "/api/model-info",
                    "description": "Retourne les métriques (MAE, MSE, RMSE, R²) et le résumé EDA.",
                },
                {
                    "method": "POST",
                    "path": "/api/predict",
                    "description": "Prédit les frais médicaux annuels à partir du profil patient.",
                    "request_example": {
                        "age": 35,
                        "sex": "female",
                        "bmi": 27.4,
                        "children": 2,
                        "smoker": "no",
                        "region": "southeast",
                    },
                },
            ],
        }
    )


if __name__ == "__main__":
    load_artifacts(auto_train=True)
    app.run(host="127.0.0.1", port=5000, debug=False)
