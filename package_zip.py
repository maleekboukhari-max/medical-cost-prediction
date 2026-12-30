"""
Crée l'archive .zip finale prête à déposer sur Classroom :
- Rapport PDF (rapport/Rapport_Mini_Projet_ML.pdf)
- Modèle entraîné (models/)
- API Flask (app.py)
- Application web (templates/, static/)
- Code source EDA/Entraînement (src/), données (data/), documentation (docs/), tests (tests/)
"""

from __future__ import annotations

from pathlib import Path
import zipfile

from generate_report import generate_pdf_report

BASE_DIR = Path(__file__).resolve().parent
ZIP_PATH = BASE_DIR / "Mini_Projet_ML_Couts_Medicaux.zip"

INCLUDE_FILES = [
    "app.py",
    "generate_report.py",
    "package_zip.py",
    "requirements.txt",
    "README.md",
]

INCLUDE_DIRS = [
    "data",
    "docs",
    "models",
    "outputs",
    "rapport",
    "src",
    "static",
    "templates",
    "tests",
]

EXCLUDE_PARTS = {"__pycache__", ".pytest_cache", ".venv", "venv"}


def create_submission_zip() -> Path:
    report_pdf = BASE_DIR / "rapport" / "Rapport_Mini_Projet_ML.pdf"
    if not report_pdf.exists():
        generate_pdf_report()

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel_file in INCLUDE_FILES:
            full_path = BASE_DIR / rel_file
            if full_path.exists():
                zf.write(full_path, arcname=rel_file)

        for rel_dir in INCLUDE_DIRS:
            dir_path = BASE_DIR / rel_dir
            if not dir_path.exists():
                continue
            for file_path in dir_path.rglob("*"):
                if not file_path.is_file():
                    continue
                if any(part in EXCLUDE_PARTS for part in file_path.parts):
                    continue
                if file_path.suffix == ".pyc":
                    continue
                arcname = file_path.relative_to(BASE_DIR).as_posix()
                zf.write(file_path, arcname=arcname)

    return ZIP_PATH


if __name__ == "__main__":
    zip_file = create_submission_zip()
    print(f"Archive Classroom créée : {zip_file}")
