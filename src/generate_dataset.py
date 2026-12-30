"""
Générateur de jeu de données réaliste pour la prédiction des coûts médicaux annuels.
Schéma compatible avec le célèbre Medical Cost Personal Dataset :
age, sex, bmi, children, smoker, region, charges.
"""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_medical_cost_dataset(n_samples: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Génère un jeu de données synthétique réaliste de frais médicaux annuels."""
    rng = np.random.default_rng(seed)

    age = rng.integers(18, 65, size=n_samples)
    sex = rng.choice(["female", "male"], size=n_samples, p=[0.49, 0.51])
    bmi = np.clip(rng.normal(loc=30.4, scale=6.0, size=n_samples), 16.0, 52.0).round(2)
    children = rng.choice([0, 1, 2, 3, 4, 5], size=n_samples, p=[0.43, 0.24, 0.18, 0.11, 0.025, 0.015])
    smoker = rng.choice(["no", "yes"], size=n_samples, p=[0.795, 0.205])
    region = rng.choice(
        ["northeast", "northwest", "southeast", "southwest"],
        size=n_samples,
        p=[0.24, 0.24, 0.27, 0.25],
    )

    is_smoker = (smoker == "yes").astype(float)
    is_obese = (bmi >= 30.0).astype(float)
    region_offset = np.select(
        [region == "southeast", region == "northeast", region == "northwest"],
        [420.0, 310.0, 110.0],
        default=0.0,
    )
    sex_offset = np.where(sex == "male", 140.0, 0.0)

    # Relation réaliste : effet quadratique de l'âge + forte interaction fumeur * IMC
    base_cost = (
        1850.0
        + 120.0 * age
        + 2.45 * (age ** 2)
        + 85.0 * bmi
        + 480.0 * children
        + region_offset
        + sex_offset
    )
    smoker_effect = is_smoker * (11200.0 + 430.0 * np.maximum(bmi - 20.0, 0.0) + 12500.0 * is_obese)
    noise = rng.normal(loc=0.0, scale=2150.0 + 1600.0 * is_smoker, size=n_samples)

    charges = np.clip(base_cost + smoker_effect + noise, 1120.0, 64500.0).round(2)

    df = pd.DataFrame(
        {
            "age": age,
            "sex": sex,
            "bmi": bmi,
            "children": children,
            "smoker": smoker,
            "region": region,
            "charges": charges,
        }
    )
    return df


def ensure_dataset(csv_path: Path | None = None) -> Path:
    """Garantit la présence du fichier CSV dans data/insurance.csv."""
    if csv_path is None:
        csv_path = Path(__file__).resolve().parent.parent / "data" / "insurance.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists():
        df = generate_medical_cost_dataset()
        df.to_csv(csv_path, index=False)
    return csv_path


if __name__ == "__main__":
    output = ensure_dataset()
    df_saved = pd.read_csv(output)
    print(f"Jeu de données généré : {output} ({len(df_saved)} lignes, {df_saved.shape[1]} colonnes)")
