const PRESETS = {
  young: { age: 23, sex: "female", bmi: 22.1, children: 0, smoker: "no", region: "northwest" },
  family: { age: 42, sex: "male", bmi: 27.8, children: 3, smoker: "no", region: "southeast" },
  smoker: { age: 48, sex: "male", bmi: 34.5, children: 1, smoker: "yes", region: "southeast" },
};

const FIGURE_LABELS = {
  "residual_plot.png": "Graphique résiduel & distribution des erreurs (Évaluation)",
  "actual_vs_predicted.png": "Valeurs réelles vs prédites (Évaluation)",
  "model_comparison.png": "Comparaison RMSE & R² des 4 modèles candidats",
  "eda_distribution_charges.png": "EDA : Distribution des frais médicaux et effet tabagisme",
  "eda_correlation_heatmap.png": "EDA : Matrice de corrélation Seaborn",
  "eda_age_bmi_smoker.png": "EDA : Âge et IMC vs frais médicaux selon tabagisme",
  "eda_pairplot.png": "EDA : Pairplot Seaborn des variables numériques",
  "eda_region_children.png": "EDA : Répartition par région et nombre d'enfants",
};

function formatCurrency(value) {
  return new Intl.NumberFormat("fr-FR", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 2,
  }).format(value);
}

function setupTabs() {
  const buttons = document.querySelectorAll(".tab-btn");
  const panels = document.querySelectorAll(".tab-panel");

  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      buttons.forEach((b) => {
        b.classList.toggle("active", b === btn);
        b.setAttribute("aria-selected", b === btn ? "true" : "false");
      });
      panels.forEach((panel) => {
        panel.classList.toggle("active", panel.id === `tab-${target}`);
      });
    });
  });
}

function setupPresetsAndBmi() {
  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const preset = PRESETS[btn.dataset.preset];
      if (!preset) return;
      Object.entries(preset).forEach(([key, val]) => {
        const el = document.getElementById(key);
        if (el) el.value = val;
      });
    });
  });

  const toggleBtn = document.getElementById("toggle-bmi-calc");
  const bmiBox = document.getElementById("bmi-calculator");
  const applyBtn = document.getElementById("apply-bmi-btn");

  toggleBtn.addEventListener("click", () => {
    bmiBox.classList.toggle("hidden");
  });

  applyBtn.addEventListener("click", () => {
    const weight = parseFloat(document.getElementById("calc-weight").value);
    const heightCm = parseFloat(document.getElementById("calc-height").value);
    if (weight > 0 && heightCm > 0) {
      const heightM = heightCm / 100.0;
      const bmi = weight / (heightM * heightM);
      document.getElementById("bmi").value = bmi.toFixed(1);
      bmiBox.classList.add("hidden");
    }
  });
}

async function checkApiHealth() {
  const pill = document.getElementById("api-status-pill");
  const text = document.getElementById("api-status-text");
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    if (res.ok && data.model_loaded) {
      pill.classList.add("online");
      pill.classList.remove("offline");
      text.textContent = `API en ligne • ${data.model_name || "Modèle prêt"}`;
    } else {
      throw new Error("Modèle non chargé");
    }
  } catch (err) {
    pill.classList.add("offline");
    pill.classList.remove("online");
    text.textContent = "API hors ligne";
  }
}

async function loadModelInfo() {
  try {
    const res = await fetch("/api/model-info");
    if (!res.ok) return;
    const { metadata, eda } = await res.json();
    if (!metadata) return;

    const m = metadata.best_metrics || {};
    document.getElementById("best-model-subtitle").textContent =
      `Meilleur modèle sélectionné : ${metadata.best_model_name} (Train: ${metadata.train_rows} lignes / Test: ${metadata.test_rows} lignes)`;

    document.getElementById("metric-mae").textContent = formatCurrency(m.MAE ?? 0);
    document.getElementById("metric-mse").textContent = Number(m.MSE ?? 0).toLocaleString("fr-FR");
    document.getElementById("metric-rmse").textContent = formatCurrency(m.RMSE ?? 0);
    document.getElementById("metric-r2").textContent = Number(m.R2_test ?? 0).toFixed(4);

    const tbody = document.querySelector("#comparison-table tbody");
    tbody.innerHTML = "";
    const sorted = [...(metadata.comparison_table || [])].sort((a, b) => a.RMSE - b.RMSE);

    sorted.forEach((row, idx) => {
      const tr = document.createElement("tr");
      if (idx === 0) tr.classList.add("best-row");
      tr.innerHTML = `
        <td>${row["Modèle"]}${idx === 0 ? " ★" : ""}</td>
        <td>${formatCurrency(row.MAE)}</td>
        <td>${Number(row.MSE).toLocaleString("fr-FR")}</td>
        <td>${formatCurrency(row.RMSE)}</td>
        <td>${Number(row.R2_train).toFixed(4)}</td>
        <td>${Number(row.R2_test).toFixed(4)}</td>
      `;
      tbody.appendChild(tr);
    });

    const gallery = document.getElementById("figures-gallery");
    gallery.innerHTML = "";
    const allFigures = [
      ...(metadata.evaluation_figures || []),
      ...((eda && eda.figures) || []),
    ];

    allFigures.forEach((filename) => {
      const fig = document.createElement("figure");
      fig.className = "figure-card";
      const caption = FIGURE_LABELS[filename] || filename;
      fig.innerHTML = `
        <img src="/static/figures/${filename}" alt="${caption}" loading="lazy" />
        <figcaption>${caption}</figcaption>
      `;
      gallery.appendChild(fig);
    });
  } catch (err) {
    console.error("Erreur chargement model-info :", err);
  }
}

function setupPredictionForm() {
  const form = document.getElementById("prediction-form");
  const errorBox = document.getElementById("form-error");
  const submitBtn = document.getElementById("submit-btn");

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    errorBox.classList.add("hidden");
    errorBox.textContent = "";

    const payload = {
      age: parseInt(document.getElementById("age").value, 10),
      sex: document.getElementById("sex").value,
      bmi: parseFloat(document.getElementById("bmi").value),
      children: parseInt(document.getElementById("children").value, 10),
      smoker: document.getElementById("smoker").value,
      region: document.getElementById("region").value,
    };

    submitBtn.disabled = true;
    submitBtn.textContent = "Calcul en cours...";

    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();

      if (!res.ok) {
        const msg = (data.details && data.details.join(" ")) || data.error || "Erreur API";
        throw new Error(msg);
      }

      document.getElementById("result-placeholder").classList.add("hidden");
      document.getElementById("result-content").classList.remove("hidden");

      document.getElementById("predicted-amount").textContent = formatCurrency(data.predicted_charges);

      const badge = document.getElementById("risk-badge");
      badge.textContent = `Risque : ${data.risk_profile.level}`;
      badge.className = `risk-badge ${data.risk_profile.badge}`;

      const interval = data.estimated_interval;
      document.getElementById("confidence-range").textContent =
        `${formatCurrency(interval.min)} – ${formatCurrency(interval.max)}`;

      const list = document.getElementById("factors-list");
      list.innerHTML = "";
      (data.factors_analysis || []).forEach((factor) => {
        const li = document.createElement("li");
        li.textContent = factor;
        list.appendChild(li);
      });

      document.getElementById("json-request").textContent = JSON.stringify(payload, null, 2);
      document.getElementById("json-response").textContent = JSON.stringify(data, null, 2);
    } catch (err) {
      errorBox.textContent = err.message;
      errorBox.classList.remove("hidden");
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "Estimer les coûts médicaux";
    }
  });
}

function setupHealthTester() {
  const btn = document.getElementById("test-health-btn");
  const out = document.getElementById("health-test-output");
  btn.addEventListener("click", async () => {
    out.classList.remove("hidden");
    out.textContent = "Appel GET /api/health...";
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      out.textContent = JSON.stringify(data, null, 2);
    } catch (err) {
      out.textContent = `Erreur : ${err.message}`;
    }
  });
}

document.addEventListener("DOMContentLoaded", () => {
  setupTabs();
  setupPresetsAndBmi();
  setupPredictionForm();
  setupHealthTester();
  checkApiHealth();
  loadModelInfo();
});
