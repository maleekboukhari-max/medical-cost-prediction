"""
Étape 1 : Analyse exploratoire et description du jeu de données (EDA).
Génère les statistiques descriptives, l'analyse des valeurs manquantes,
les corrélations et les graphiques Seaborn/Matplotlib.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.generate_dataset import ensure_dataset

sns.set_theme(style="whitegrid", palette="deep", font_scale=1.05)


def run_eda(
    csv_path: Path | None = None,
    figures_dir: Path | None = None,
    static_figures_dir: Path | None = None,
    output_summary_path: Path | None = None,
) -> dict[str, Any]:
    """Exécute l'analyse exploratoire complète et exporte figures et résumé JSON."""
    base_dir = Path(__file__).resolve().parent.parent
    csv_path = ensure_dataset(csv_path or (base_dir / "data" / "insurance.csv"))
    figures_dir = figures_dir or (base_dir / "outputs" / "figures")
    static_figures_dir = static_figures_dir or (base_dir / "static" / "figures")
    output_summary_path = output_summary_path or (base_dir / "outputs" / "eda_summary.json")

    figures_dir.mkdir(parents=True, exist_ok=True)
    static_figures_dir.mkdir(parents=True, exist_ok=True)
    output_summary_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)

    # 1. Description générale, types et valeurs manquantes
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    missing_counts = df.isnull().sum().to_dict()
    duplicates_count = int(df.duplicated().sum())

    describe_num = df[numeric_cols].describe().round(2).to_dict()
    cat_distribution = {col: df[col].value_counts().to_dict() for col in categorical_cols}

    # Encodage temporaire pour la matrice de corrélation
    df_corr = df.copy()
    df_corr["smoker_num"] = (df_corr["smoker"] == "yes").astype(int)
    df_corr["sex_num"] = (df_corr["sex"] == "male").astype(int)
    corr_cols = ["age", "bmi", "children", "smoker_num", "sex_num", "charges"]
    corr_matrix = df_corr[corr_cols].corr().round(4)

    # --- Graphique 1 : Distribution des coûts médicaux ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(df["charges"], kde=True, bins=35, color="#2563eb", ax=axes[0])
    axes[0].set_title("Distribution des frais médicaux (charges)")
    axes[0].set_xlabel("Frais médicaux annuels ($)")
    axes[0].set_ylabel("Fréquence")

    sns.boxplot(data=df, x="smoker", y="charges", hue="smoker", palette=["#10b981", "#ef4444"], legend=False, ax=axes[1])
    axes[1].set_title("Impact du tabagisme sur les frais médicaux")
    axes[1].set_xlabel("Fumeur (no = Non, yes = Oui)")
    axes[1].set_ylabel("Frais médicaux annuels ($)")
    plt.tight_layout()
    fig.savefig(figures_dir / "eda_distribution_charges.png", dpi=150)
    plt.close(fig)

    # --- Graphique 2 : Matrice de corrélation (Heatmap Seaborn) ---
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        linewidths=0.6,
        ax=ax,
    )
    ax.set_title("Matrice de corrélation des variables")
    plt.tight_layout()
    fig.savefig(figures_dir / "eda_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # --- Graphique 3 : Relations Âge / IMC vs Frais selon le statut fumeur ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    sns.scatterplot(
        data=df,
        x="age",
        y="charges",
        hue="smoker",
        palette={"no": "#0ea5e9", "yes": "#f97316"},
        alpha=0.72,
        ax=axes[0],
    )
    axes[0].set_title("Âge vs Frais médicaux (selon tabagisme)")
    axes[0].set_xlabel("Âge (ans)")
    axes[0].set_ylabel("Frais médicaux ($)")

    sns.scatterplot(
        data=df,
        x="bmi",
        y="charges",
        hue="smoker",
        palette={"no": "#0ea5e9", "yes": "#f97316"},
        alpha=0.72,
        ax=axes[1],
    )
    axes[1].axvline(30.0, color="#64748b", linestyle="--", linewidth=1.2, label="Seuil obésité (IMC=30)")
    axes[1].set_title("IMC (BMI) vs Frais médicaux (selon tabagisme)")
    axes[1].set_xlabel("Indice de Masse Corporelle (IMC)")
    axes[1].set_ylabel("Frais médicaux ($)")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(figures_dir / "eda_age_bmi_smoker.png", dpi=150)
    plt.close(fig)

    # --- Graphique 4 : Pairplot Seaborn des variables principales ---
    pair_grid = sns.pairplot(
        df[["age", "bmi", "children", "charges", "smoker"]],
        hue="smoker",
        palette={"no": "#0284c7", "yes": "#dc2626"},
        diag_kind="kde",
        plot_kws={"alpha": 0.55, "s": 25},
        height=2.3,
    )
    pair_grid.figure.suptitle("Pairplot Seaborn des variables numériques par statut fumeur", y=1.02)
    pair_grid.savefig(figures_dir / "eda_pairplot.png", dpi=140)
    plt.close(pair_grid.figure)

    # --- Graphique 5 : Frais moyens par région et nombre d'enfants ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.boxplot(data=df, x="region", y="charges", hue="region", palette="Set2", legend=False, ax=axes[0])
    axes[0].set_title("Frais médicaux par région")
    axes[0].set_xlabel("Région")
    axes[0].set_ylabel("Frais médicaux ($)")

    sns.barplot(data=df, x="children", y="charges", estimator=np.mean, errorbar=("ci", 95), color="#6366f1", ax=axes[1])
    axes[1].set_title("Frais moyens selon le nombre d'enfants")
    axes[1].set_xlabel("Nombre d'enfants à charge")
    axes[1].set_ylabel("Frais moyens ($)")
    plt.tight_layout()
    fig.savefig(figures_dir / "eda_region_children.png", dpi=150)
    plt.close(fig)

    # Copier les graphiques vers static/figures pour l'interface web
    for png_file in figures_dir.glob("*.png"):
        shutil.copy2(png_file, static_figures_dir / png_file.name)

    summary = {
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "columns": df.columns.tolist(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "missing_values": {k: int(v) for k, v in missing_counts.items()},
        "duplicates_count": duplicates_count,
        "numeric_summary": describe_num,
        "categorical_distribution": cat_distribution,
        "correlation_with_charges": corr_matrix["charges"].drop("charges").to_dict(),
        "selected_features": ["age", "sex", "bmi", "children", "smoker", "region"],
        "feature_justification": {
            "smoker": "Corrélation la plus élevée avec les frais médicaux (facteur dominant).",
            "age": "Forte corrélation positive : les coûts augmentent progressivement avec l'âge.",
            "bmi": "Impact majeur surtout en interaction avec le tabagisme (effet non linéaire au-delà de IMC=30).",
            "children": "Effet modéré positif sur les charges familiales.",
            "sex_region": "Variables de contrôle conservées dans le pipeline OneHotEncoder pour préserver l'équité contextuelle.",
        },
        "figures": [
            "eda_distribution_charges.png",
            "eda_correlation_heatmap.png",
            "eda_age_bmi_smoker.png",
            "eda_pairplot.png",
            "eda_region_children.png",
        ],
    }

    with open(output_summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


if __name__ == "__main__":
    result = run_eda()
    print(f"EDA terminée : {result['n_rows']} lignes, {result['n_columns']} colonnes, "
          f"valeurs manquantes totales = {sum(result['missing_values'].values())}")
    print("Corrélations avec charges :", result["correlation_with_charges"])
