"""
Étapes 2 & 3 : Construction, comparaison, évaluation et sauvegarde du modèle ML.
Compare Régression Linéaire, Régression Polynomiale (degré 2), KNN et Arbre de Décision.
Calcule MAE, MSE, RMSE, R², génère le graphique résiduel et sauvegarde le meilleur pipeline via joblib.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.eda import run_eda
from src.generate_dataset import ensure_dataset

sns.set_theme(style="whitegrid", font_scale=1.05)

FEATURE_COLUMNS = ["age", "sex", "bmi", "children", "smoker", "region"]
NUMERIC_FEATURES = ["age", "bmi", "children"]
CATEGORICAL_FEATURES = ["sex", "smoker", "region"]
TARGET_COLUMN = "charges"


def build_preprocessor() -> ColumnTransformer:
    """Construit le préprocesseur commun (normalisation + encodage One-Hot)."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def build_candidate_pipelines() -> dict[str, Pipeline]:
    """Définit les 4 modèles candidats adaptés au jeu de données."""
    return {
        "Régression Linéaire": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", LinearRegression()),
            ]
        ),
        "Régression Polynomiale (deg=2)": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("scaler_poly", StandardScaler()),
                ("regressor", Ridge(alpha=10.0, random_state=42)),
            ]
        ),
        "K-Nearest Neighbors (KNN, k=7)": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", KNeighborsRegressor(n_neighbors=7, weights="distance")),
            ]
        ),
        "Arbre de Décision (max_depth=5)": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", DecisionTreeRegressor(max_depth=5, min_samples_leaf=8, random_state=42)),
            ]
        ),
    }


def extract_model_parameters(model_name: str, pipeline: Pipeline) -> dict[str, Any]:
    """Extrait les paramètres et coefficients interprétables du meilleur modèle."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    base_feature_names = preprocessor.get_feature_names_out().tolist()
    regressor = pipeline.named_steps["regressor"]

    if "poly" in pipeline.named_steps:
        poly: PolynomialFeatures = pipeline.named_steps["poly"]
        feature_names = poly.get_feature_names_out(base_feature_names).tolist()
    else:
        feature_names = base_feature_names

    params: dict[str, Any] = {
        "model_type": type(regressor).__name__,
        "hyperparameters": regressor.get_params(),
    }

    if hasattr(regressor, "coef_"):
        coefs = np.ravel(regressor.coef_)
        pairs = [
            {"feature": name, "coefficient": round(float(val), 2)}
            for name, val in zip(feature_names, coefs)
        ]
        pairs.sort(key=lambda item: abs(item["coefficient"]), reverse=True)
        params["intercept"] = round(float(np.ravel(regressor.intercept_)[0]), 2)
        params["top_coefficients"] = pairs[:12]
    elif hasattr(regressor, "feature_importances_"):
        importances = regressor.feature_importances_
        pairs = [
            {"feature": name, "importance": round(float(val), 4)}
            for name, val in zip(feature_names, importances)
        ]
        pairs.sort(key=lambda item: item["importance"], reverse=True)
        params["feature_importances"] = pairs

    return params


def save_evaluation_plots(
    comparison_df: pd.DataFrame,
    best_name: str,
    y_test: pd.Series,
    y_pred: np.ndarray,
    figures_dir: Path,
    static_figures_dir: Path,
) -> list[str]:
    """Génère les graphiques de comparaison, résidus et prédictions vs réel."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    static_figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Comparaison des modèles (RMSE et R²)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))
    order = comparison_df.sort_values("RMSE")["Modèle"]

    sns.barplot(
        data=comparison_df,
        y="Modèle",
        x="RMSE",
        order=order,
        hue="Modèle",
        palette="Blues_r",
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Comparaison des modèles : RMSE (plus bas = meilleur)")
    axes[0].set_xlabel("RMSE ($)")
    axes[0].set_ylabel("")

    sns.barplot(
        data=comparison_df,
        y="Modèle",
        x="R2_test",
        order=order,
        hue="Modèle",
        palette="Greens",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Comparaison des modèles : Score R² (test)")
    axes[1].set_xlabel("R²")
    axes[1].set_ylabel("")
    axes[1].set_xlim(0, 1.05)

    plt.tight_layout()
    fig.savefig(figures_dir / "model_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Graphique résiduel (Étape 3)
    residuals = y_test.to_numpy() - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    sns.scatterplot(x=y_pred, y=residuals, alpha=0.65, color="#2563eb", ax=axes[0])
    axes[0].axhline(0.0, color="#ef4444", linestyle="--", linewidth=1.6, label="Résidu nul (y=0)")
    axes[0].set_title(f"Graphique résiduel — {best_name}")
    axes[0].set_xlabel("Valeurs prédites ($)")
    axes[0].set_ylabel("Résidus (Réel - Prédit) ($)")
    axes[0].legend()

    sns.histplot(residuals, kde=True, bins=30, color="#0ea5e9", ax=axes[1])
    axes[1].axvline(0.0, color="#ef4444", linestyle="--", linewidth=1.6)
    axes[1].set_title("Distribution des résidus")
    axes[1].set_xlabel("Erreur résiduelle ($)")
    axes[1].set_ylabel("Fréquence")

    plt.tight_layout()
    fig.savefig(figures_dir / "residual_plot.png", dpi=150)
    plt.close(fig)

    # 3. Valeurs réelles vs valeurs prédites
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.scatterplot(x=y_test, y=y_pred, alpha=0.65, color="#10b981", ax=ax)
    lims = [
        min(float(y_test.min()), float(y_pred.min())),
        max(float(y_test.max()), float(y_pred.max())),
    ]
    ax.plot(lims, lims, "r--", linewidth=1.6, label="Prédiction parfaite (y = x)")
    ax.set_title(f"Valeurs réelles vs prédites — {best_name}")
    ax.set_xlabel("Frais médicaux réels ($)")
    ax.set_ylabel("Frais médicaux prédits ($)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(figures_dir / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    generated = ["model_comparison.png", "residual_plot.png", "actual_vs_predicted.png"]
    for name in generated:
        shutil.copy2(figures_dir / name, static_figures_dir / name)
    return generated


def train_and_evaluate() -> dict[str, Any]:
    """Exécute le pipeline complet d'entraînement, évaluation et sauvegarde."""
    base_dir = Path(__file__).resolve().parent.parent
    csv_path = ensure_dataset(base_dir / "data" / "insurance.csv")
    figures_dir = base_dir / "outputs" / "figures"
    static_figures_dir = base_dir / "static" / "figures"
    models_dir = base_dir / "models"
    outputs_dir = base_dir / "outputs"

    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # S'assurer que l'EDA a été exécutée
    if not (outputs_dir / "eda_summary.json").exists():
        run_eda(csv_path, figures_dir, static_figures_dir, outputs_dir / "eda_summary.json")

    df = pd.read_csv(csv_path)
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    candidates = build_candidate_pipelines()
    results: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    predictions_by_model: dict[str, np.ndarray] = {}

    for name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        y_pred_train = pipeline.predict(X_train)
        y_pred_test = pipeline.predict(X_test)

        mae = float(mean_absolute_error(y_test, y_pred_test))
        mse = float(mean_squared_error(y_test, y_pred_test))
        rmse = float(np.sqrt(mse))
        r2_test = float(r2_score(y_test, y_pred_test))
        r2_train = float(r2_score(y_train, y_pred_train))

        results.append(
            {
                "Modèle": name,
                "MAE": round(mae, 2),
                "MSE": round(mse, 2),
                "RMSE": round(rmse, 2),
                "R2_train": round(r2_train, 4),
                "R2_test": round(r2_test, 4),
            }
        )
        fitted_pipelines[name] = pipeline
        predictions_by_model[name] = y_pred_test

    comparison_df = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
    comparison_df.to_csv(outputs_dir / "model_comparison.csv", index=False)

    best_row = comparison_df.iloc[0].to_dict()
    best_name = str(best_row["Modèle"])
    best_pipeline = fitted_pipelines[best_name]
    best_preds = predictions_by_model[best_name]

    residuals = y_test.to_numpy() - best_preds
    residual_stats = {
        "mean": round(float(np.mean(residuals)), 2),
        "std": round(float(np.std(residuals)), 2),
        "min": round(float(np.min(residuals)), 2),
        "max": round(float(np.max(residuals)), 2),
        "q25": round(float(np.percentile(residuals, 25)), 2),
        "median": round(float(np.median(residuals)), 2),
        "q75": round(float(np.percentile(residuals, 75)), 2),
    }

    eval_figures = save_evaluation_plots(
        comparison_df=comparison_df,
        best_name=best_name,
        y_test=y_test,
        y_pred=best_preds,
        figures_dir=figures_dir,
        static_figures_dir=static_figures_dir,
    )

    # Sauvegarde du modèle entraîné via joblib
    model_path = models_dir / "best_model.joblib"
    joblib.dump(best_pipeline, model_path)

    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_size": 0.20,
        "random_state": 42,
        "features": FEATURE_COLUMNS,
        "target": TARGET_COLUMN,
        "best_model_name": best_name,
        "best_metrics": {
            "MAE": best_row["MAE"],
            "MSE": best_row["MSE"],
            "RMSE": best_row["RMSE"],
            "R2_train": best_row["R2_train"],
            "R2_test": best_row["R2_test"],
        },
        "residual_stats": residual_stats,
        "model_parameters": extract_model_parameters(best_name, best_pipeline),
        "comparison_table": results,
        "evaluation_figures": eval_figures,
        "model_file": str(model_path.relative_to(base_dir)).replace("\\", "/"),
    }

    with open(models_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    return metadata


if __name__ == "__main__":
    meta = train_and_evaluate()
    print("=== Comparaison des modèles ===")
    for row in sorted(meta["comparison_table"], key=lambda x: x["RMSE"]):
        print(
            f"- {row['Modèle']:32s} | MAE={row['MAE']:8.2f} | "
            f"RMSE={row['RMSE']:8.2f} | R²(test)={row['R2_test']:.4f}"
        )
    print(f"\nMeilleur modèle sauvegardé : {meta['best_model_name']} -> {meta['model_file']}")
