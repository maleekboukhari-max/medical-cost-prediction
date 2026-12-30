# Documentation Technique de l'API — Prédiction des Coûts Médicaux

URL de base locale : `http://127.0.0.1:5000`

---

## 1. `GET /api/health`
Vérifie la disponibilité du serveur Flask et le chargement du modèle `joblib`.

### Réponse `200 OK`
```json
{
  "status": "ok",
  "model_loaded": true,
  "model_name": "Régression Polynomiale (deg=2)",
  "trained_at": "2026-12-08T00:00:00+00:00"
}
```

---

## 2. `GET /api/model-info`
Retourne les métriques d'évaluation (`MAE`, `MSE`, `RMSE`, `R²`), la table de comparaison des 4 modèles candidats, les statistiques des résidus et le résumé de l'analyse exploratoire (EDA).

---

## 3. `POST /api/predict`
Calcule une prédiction des frais médicaux annuels à partir des 6 attributs d'un assuré.

### En-têtes HTTP
- `Content-Type: application/json`

### Format d'entrée (JSON)
| Champ | Type | Contraintes / Valeurs autorisées | Description |
| :--- | :--- | :--- | :--- |
| `age` | `integer` | `18` à `100` | Âge du bénéficiaire (en années) |
| `sex` | `string` | `"male"` ou `"female"` | Sexe biologique |
| `bmi` | `float` | `10.0` à `70.0` | Indice de Masse Corporelle (IMC) |
| `children` | `integer` | `0` à `15` | Nombre d'enfants à charge |
| `smoker` | `string` | `"yes"` ou `"no"` | Statut fumeur actif |
| `region` | `string` | `"northeast"`, `"northwest"`, `"southeast"`, `"southwest"` | Zone géographique |

### Exemple de requête
```json
{
  "age": 45,
  "sex": "male",
  "bmi": 32.5,
  "children": 2,
  "smoker": "yes",
  "region": "southeast"
}
```

### Réponse `200 OK`
```json
{
  "predicted_charges": 33420.15,
  "currency": "USD",
  "estimated_interval": {
    "min": 30800.15,
    "max": 36040.15,
    "margin_rmse": 2620.0
  },
  "risk_profile": {
    "level": "Très élevé",
    "badge": "critical"
  },
  "factors_analysis": [
    "Le tabagisme actif est le principal facteur d'augmentation des coûts.",
    "IMC élevé (32.5 ≥ 30) : impact amplifié surtout chez les fumeurs."
  ],
  "model_used": "Régression Polynomiale (deg=2)",
  "input_received": {
    "age": 45,
    "sex": "male",
    "bmi": 32.5,
    "children": 2,
    "smoker": "yes",
    "region": "southeast"
  }
}
```

### Réponse `400 Bad Request` (validation échouée)
```json
{
  "error": "Données d'entrée invalides",
  "details": [
    "Le champ 'age' doit être compris entre 18 et 100."
  ]
}
```

---

## 4. Commandes de test avec `curl`

### Vérifier l'état de l'API
```bash
curl http://127.0.0.1:5000/api/health
```

### Envoyer une requête de prédiction (PowerShell / Windows)
```powershell
Invoke-RestMethod -Uri http://127.0.0.1:5000/api/predict `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"age":45,"sex":"male","bmi":32.5,"children":2,"smoker":"yes","region":"southeast"}'
```
