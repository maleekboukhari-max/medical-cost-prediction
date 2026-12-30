"""
Étape 6 : Générateur automatique du rapport final en PDF.
Lit les résultats réels depuis outputs/eda_summary.json et models/model_metadata.json,
intègre les graphiques Seaborn/Matplotlib et génère rapport/Rapport_Mini_Projet_ML.pdf.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fpdf import FPDF

from src.eda import run_eda
from src.train_and_evaluate import train_and_evaluate

BASE_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR = BASE_DIR / "models"
REPORT_PATH = BASE_DIR / "rapport" / "Rapport_Mini_Projet_ML.pdf"


class MiniProjectPDF(FPDF):
    """Classe FPDF personnalisée avec en-tête et pied de page ISI Kef."""

    def __init__(self) -> None:
        super().__init__()
        self.font_family_name = "helvetica"
        self.unicode_font = False
        self._register_unicode_font()

    def _register_unicode_font(self) -> None:
        candidates = [
            Path(r"C:\Windows\Fonts\arial.ttf"),
            Path(r"C:\Windows\Fonts\calibri.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        ]
        bold_candidates = [
            Path(r"C:\Windows\Fonts\arialbd.ttf"),
            Path(r"C:\Windows\Fonts\calibrib.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ]
        for regular, bold in zip(candidates, bold_candidates):
            if regular.exists() and bold.exists():
                self.add_font("CustomSans", "", str(regular))
                self.add_font("CustomSans", "B", str(bold))
                self.font_family_name = "CustomSans"
                self.unicode_font = True
                return

    def safe_text(self, text: str) -> str:
        if self.unicode_font:
            return text
        replacements = {
            "—": "-",
            "–": "-",
            "’": "'",
            "«": '"',
            "»": '"',
            "²": "2",
            "≥": ">=",
            "≤": "<=",
            "•": "-",
        }
        for src, dst in replacements.items():
            text = text.replace(src, dst)
        return text.encode("latin-1", errors="replace").decode("latin-1")

    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_font(self.font_family_name, "", 8)
        self.set_text_color(100, 116, 139)
        self.cell(
            0,
            8,
            self.safe_text("ISI Kef • Filière L3 • Mini-Projet Machine Learning (2025-2026)"),
            align="R",
            new_x="LMARGIN",
            new_y="NEXT",
        )
        self.set_draw_color(226, 232, 240)
        self.line(10, 16, 200, 16)
        self.ln(2)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font(self.font_family_name, "", 8)
        self.set_text_color(100, 116, 139)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")

    def section_title(self, title: str) -> None:
        self.ln(4)
        self.set_font(self.font_family_name, "B", 13)
        self.set_text_color(15, 118, 110)
        self.cell(0, 9, self.safe_text(title), new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(15, 118, 110)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(3)
        self.set_text_color(15, 23, 42)

    def body_paragraph(self, text: str) -> None:
        self.set_font(self.font_family_name, "", 10.5)
        self.multi_cell(0, 5.5, self.safe_text(text))
        self.ln(2)

    def bullet_list(self, items: list[str]) -> None:
        self.set_font(self.font_family_name, "", 10)
        for item in items:
            self.set_x(14)
            self.multi_cell(0, 5.2, self.safe_text(f"• {item}"))
        self.ln(2)

    def add_figure(self, image_path: Path, caption: str, width: int = 175) -> None:
        if not image_path.exists():
            return
        if self.get_y() > 195:
            self.add_page()
        self.image(str(image_path), x=(210 - width) / 2, w=width)
        self.ln(2)
        self.set_font(self.font_family_name, "", 9)
        self.set_text_color(71, 85, 105)
        self.multi_cell(0, 4.5, self.safe_text(caption), align="C")
        self.set_text_color(15, 23, 42)
        self.ln(3)


def ensure_artifacts() -> tuple[dict[str, Any], dict[str, Any]]:
    eda_path = OUTPUTS_DIR / "eda_summary.json"
    meta_path = MODELS_DIR / "model_metadata.json"
    if not eda_path.exists():
        run_eda()
    if not meta_path.exists():
        train_and_evaluate()

    with open(eda_path, "r", encoding="utf-8") as f:
        eda = json.load(f)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return eda, meta


def generate_pdf_report() -> Path:
    """Génère le rapport PDF structuré selon les 6 rubriques du cahier des charges."""
    eda, meta = ensure_artifacts()
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    pdf = MiniProjectPDF()
    pdf.set_auto_page_break(auto=True, margin=18)

    # --- Page de garde ---
    pdf.add_page()
    pdf.set_font(pdf.font_family_name, "B", 11)
    pdf.set_text_color(71, 85, 105)
    pdf.cell(0, 7, pdf.safe_text("Institut Supérieur d'Informatique du Kef (ISI Kef)"), align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 7, pdf.safe_text("Département d'Informatique • Filière L3 • AU : 2025-2026"), align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 7, pdf.safe_text("Matière : Machine Learning — Enseignante : Raouia BOUABDALLAH"), align="C", new_x="LMARGIN", new_y="NEXT")

    pdf.ln(24)
    pdf.set_font(pdf.font_family_name, "B", 22)
    pdf.set_text_color(15, 118, 110)
    pdf.multi_cell(0, 11, pdf.safe_text("Rapport de Mini-Projet Machine Learning"), align="C")
    pdf.ln(4)
    pdf.set_font(pdf.font_family_name, "B", 14)
    pdf.set_text_color(15, 23, 42)
    pdf.multi_cell(
        0,
        8,
        pdf.safe_text("Prédiction des Coûts Médicaux Annuels : Modélisation, API Flask et Application Web"),
        align="C",
    )

    pdf.ln(14)
    pdf.set_font(pdf.font_family_name, "B", 11.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 7, pdf.safe_text("Réalisé par :"), align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font(pdf.font_family_name, "", 11)
    pdf.cell(
        0,
        7,
        pdf.safe_text("Malek Boukhari  •  Islem Touaiti  •  Dhia Elhak Ammeri"),
        align="C",
        new_x="LMARGIN",
        new_y="NEXT",
    )

    pdf.ln(14)
    best_m = meta["best_metrics"]
    pdf.set_fill_color(240, 253, 250)
    pdf.set_draw_color(15, 118, 110)
    pdf.set_font(pdf.font_family_name, "", 10.5)
    pdf.multi_cell(
        0,
        7,
        pdf.safe_text(
            f"Jeu de données : Coûts médicaux personnels ({eda['n_rows']} observations, {eda['n_columns']} variables)\n"
            f"Modèle retenu : {meta['best_model_name']}\n"
            f"Performances sur le jeu de test : MAE = {best_m['MAE']} $ | RMSE = {best_m['RMSE']} $ | R² = {best_m['R2_test']}\n"
            f"Déploiement : API REST Flask (/api/predict) + Interface Web HTML/CSS/JS"
        ),
        border=1,
        fill=True,
    )

    # --- 1. Introduction et objectif du projet ---
    pdf.add_page()
    pdf.section_title("1. Introduction et objectif du projet")
    pdf.body_paragraph(
        "Ce mini-projet s'inscrit dans le cadre du module de Machine Learning (L3 Informatique, ISI Kef). "
        "L'objectif est de concevoir une chaîne complète d'apprentissage automatique, depuis l'analyse exploratoire "
        "des données jusqu'à la mise en production d'un modèle de régression derrière une API REST Flask et une "
        "application web interactive."
    )
    pdf.body_paragraph(
        "La problématique choisie porte sur la prédiction des frais médicaux annuels (variable cible continue « charges ») "
        "à partir de caractéristiques démographiques et comportementales (âge, sexe, indice de masse corporelle, "
        "nombre d'enfants, statut fumeur et région). Cette tâche permet d'aider les organismes d'assurance santé à "
        "estimer les coûts prévisionnels de manière transparente."
    )

    # --- 2. Description du jeu de données ---
    pdf.section_title("2. Description du jeu de données")
    missing_total = sum(eda["missing_values"].values())
    pdf.body_paragraph(
        f"Le jeu de données contient {eda['n_rows']} observations et {eda['n_columns']} colonnes, "
        f"sans aucune valeur manquante (total valeurs manquantes = {missing_total}) et avec {eda['duplicates_count']} doublon(s)."
    )
    pdf.bullet_list([
        "Variables numériques : age (entier, 18-64 ans), bmi (flottant, IMC en kg/m²), children (entier, 0-5), charges (cible continue en USD).",
        "Variables catégorielles : sex (female/male), smoker (yes/no), region (northeast, northwest, southeast, southwest).",
        f"Corrélations linéaires avec charges : smoker_num = {eda['correlation_with_charges']['smoker_num']}, "
        f"age = {eda['correlation_with_charges']['age']}, bmi = {eda['correlation_with_charges']['bmi']}, "
        f"children = {eda['correlation_with_charges']['children']}.",
    ])
    pdf.body_paragraph(
        "Justification du choix des variables : les variables « smoker », « age » et « bmi » expliquent l'essentiel "
        "de la variance des coûts médicaux. Les graphiques montrent une interaction marquée entre le tabagisme et "
        "l'IMC (notamment au-delà du seuil d'obésité IMC >= 30). Les variables « children », « sex » et « region » "
        "sont conservées dans le pipeline de prétraitement afin de modéliser les ajustements familiaux et régionaux."
    )
    pdf.add_figure(FIGURES_DIR / "eda_correlation_heatmap.png", "Figure 1 : Matrice de corrélation des variables (Seaborn).")
    pdf.add_figure(FIGURES_DIR / "eda_age_bmi_smoker.png", "Figure 2 : Relations Âge / IMC et frais médicaux selon le statut fumeur.")

    # --- 3. Modélisation et justification du modèle choisi ---
    pdf.add_page()
    pdf.section_title("3. Modélisation et justification du modèle choisi")
    pdf.body_paragraph(
        f"Les données ont été séparées en un jeu d'apprentissage ({meta['train_rows']} observations, 80 %) "
        f"et un jeu de test ({meta['test_rows']} observations, 20 %) avec une graine fixe (random_state=42). "
        "Un ColumnTransformer applique StandardScaler aux variables numériques et OneHotEncoder aux variables catégorielles."
    )
    pdf.body_paragraph(
        "Quatre modèles adaptés à la régression ont été entraînés et comparés : Régression Linéaire, "
        "Régression Polynomiale de degré 2 (avec régularisation Ridge alpha=10), K-Nearest Neighbors (k=7) "
        "et Arbre de Décision (max_depth=5)."
    )
    pdf.body_paragraph(
        f"Modèle retenu : {meta['best_model_name']}. Ce choix se justifie par la nature non linéaire du problème "
        "(courbure des frais selon l'âge et interaction multiplicative entre tabagisme et IMC), que les termes "
        "polynomiaux d'ordre 2 capturent directement tout en maintenant une excellente généralisation."
    )

    # Tableau comparatif
    pdf.set_font(pdf.font_family_name, "B", 9.5)
    col_widths = [64, 24, 30, 24, 24, 24]
    headers = ["Modèle", "MAE ($)", "MSE", "RMSE ($)", "R² Train", "R² Test"]
    for h, w in zip(headers, col_widths):
        pdf.cell(w, 8, pdf.safe_text(h), border=1, align="C")
    pdf.ln()

    pdf.set_font(pdf.font_family_name, "", 9)
    for row in sorted(meta["comparison_table"], key=lambda x: x["RMSE"]):
        vals = [
            row["Modèle"],
            f"{row['MAE']:.2f}",
            f"{row['MSE']:.0f}",
            f"{row['RMSE']:.2f}",
            f"{row['R2_train']:.4f}",
            f"{row['R2_test']:.4f}",
        ]
        for v, w in zip(vals, col_widths):
            pdf.cell(w, 7, pdf.safe_text(v), border=1, align="C" if w < 60 else "L")
        pdf.ln()
    pdf.ln(4)

    # --- 4. Évaluation du modèle et interprétation ---
    pdf.section_title("4. Évaluation du modèle et interprétation")
    res_stats = meta["residual_stats"]
    pdf.body_paragraph(
        f"Sur le jeu de test indépendant, le modèle retenu ({meta['best_model_name']}) obtient un score R² de "
        f"{best_m['R2_test']:.4f} (contre R²={best_m['R2_train']:.4f} en apprentissage, confirmant l'absence de surapprentissage), "
        f"avec MAE = {best_m['MAE']} $, MSE = {best_m['MSE']} et RMSE = {best_m['RMSE']} $."
    )
    pdf.body_paragraph(
        f"Analyse du graphique résiduel : les résidus (Réel - Prédit) ont une moyenne proche de zéro ({res_stats['mean']} $) "
        f"et une médiane de {res_stats['median']} $ (écart-type = {res_stats['std']} $). La dispersion reste centrée "
        "autour de la droite y=0 sans biais systématique majeur, validant la pertinence du modèle polynomial."
    )
    pdf.add_figure(FIGURES_DIR / "residual_plot.png", "Figure 3 : Graphique résiduel et distribution des erreurs sur le jeu de test.")
    pdf.add_figure(FIGURES_DIR / "actual_vs_predicted.png", "Figure 4 : Comparaison entre frais réels et frais prédits.")

    # --- 5. Déploiement du modèle (API + application web) ---
    pdf.add_page()
    pdf.section_title("5. Déploiement du modèle (API + application web)")
    pdf.body_paragraph(
        "Le pipeline complet (préprocesseur + modèle entraîné) est sérialisé avec Joblib dans models/best_model.joblib. "
        "Une API REST Python basée sur Flask (app.py) charge ce modèle au démarrage et expose les points d'accès suivants :"
    )
    pdf.bullet_list([
        "GET / : sert l'application web interactive (HTML5 / CSS3 / JavaScript Vanilla).",
        "GET /api/health : vérifie l'état de l'API et la disponibilité du modèle.",
        "GET /api/model-info : fournit les métriques MAE, MSE, RMSE, R² et les données EDA au tableau de bord.",
        "POST /api/predict : valide les 6 paramètres JSON (age, sex, bmi, children, smoker, region), exécute la prédiction et renvoie le coût estimé, l'intervalle ± RMSE, le niveau de risque et les facteurs explicatifs.",
    ])
    pdf.body_paragraph(
        "L'application web intègre un simulateur ergonomique avec profils prédéfinis, un calculateur d'IMC optionnel, "
        "un inspecteur JSON des échanges API, une galerie des graphiques Seaborn et une documentation interactive pour curl et Postman."
    )

    # --- 6. Conclusion et pistes d'amélioration ---
    pdf.section_title("6. Conclusion et pistes d'amélioration")
    pdf.body_paragraph(
        "Ce mini-projet a permis de couvrir l'intégralité du cycle de vie d'un système de Machine Learning : "
        "exploration statistique, comparaison rigoureuse de 4 algorithmes de régression, validation par métriques et "
        "analyse des résidus, sérialisation Joblib et exposition via API Flask + interface web intuitive."
    )
    pdf.bullet_list([
        "Enrichir le jeu de données avec des variables cliniques supplémentaires (antécédents, couverture hospitalière).",
        "Tester des modèles ensemblistes avancés (Random Forest, Gradient Boosting / XGBoost) avec validation croisée k-fold.",
        "Conteneuriser l'application Flask avec Docker et ajouter une authentification par clé API pour la mise en production.",
    ])

    pdf.output(str(REPORT_PATH))
    return REPORT_PATH


if __name__ == "__main__":
    path = generate_pdf_report()
    print(f"Rapport PDF généré avec succès : {path}")
