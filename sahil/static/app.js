const predictForm = document.getElementById("predict-form");
const trainForm = document.getElementById("train-form");
const trainStatus = document.getElementById("train-status");
const trainBtn = document.getElementById("train-btn");

// Live slider value labels + instant prediction on change
document.querySelectorAll('#predict-form input[type="range"]').forEach((input) => {
  const label = document.getElementById(`val-${input.name}`);
  const update = () => {
    if (label) label.textContent = input.value;
  };
  input.addEventListener("input", () => {
    update();
    runPrediction();
  });
  update();
});

document.querySelectorAll("#predict-form select").forEach((sel) => {
  sel.addEventListener("change", runPrediction);
});

async function runPrediction() {
  const formData = new FormData(predictForm);
  const payload = {};
  for (const [k, v] of formData.entries()) {
    payload[k] = k === "model_choice" ? v : parseFloat(v);
  }

  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) {
    alert(data.error || "Prediction failed");
    return;
  }

  document.getElementById("pred-score").textContent = data.predicted_score;
  document.getElementById("pred-grade").textContent = data.grade;
  document.getElementById("pred-status").textContent = data.status;
  document.getElementById("pred-prob").textContent = `${data.pass_probability}%`;
  document.getElementById("pred-risk").textContent = data.risk_level;
  document.getElementById("cmp-ridge").textContent = data.ridge_score;
  document.getElementById("cmp-mlp").textContent = data.mlp_score;
  document.getElementById("cmp-used").textContent = data.model_used;

  const tipsEl = document.getElementById("pred-tips");
  tipsEl.innerHTML = "";
  data.recommendations.forEach((tip) => {
    const li = document.createElement("li");
    li.textContent = tip;
    tipsEl.appendChild(li);
  });
}

predictForm.addEventListener("submit", (e) => {
  e.preventDefault();
  runPrediction();
});

trainForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  trainBtn.disabled = true;
  trainBtn.textContent = "Training...";
  trainStatus.className = "train-status hidden";

  try {
    const formData = new FormData(trainForm);
    const res = await fetch("/api/train", {
      method: "POST",
      body: formData,
    });
    const data = await res.json();

    if (!res.ok) {
      trainStatus.textContent = data.error || "Training failed.";
      trainStatus.className = "train-status error";
      return;
    }

    // Update metrics & metadata
    document.getElementById("best-model-name").textContent = data.metadata.best_regressor_name;
    document.getElementById("sample-count").textContent = data.metadata.n_samples;
    document.getElementById("trained-at").textContent = `Last updated: ${data.metadata.trained_at}`;

    document.getElementById("m-ridge-r2").textContent = data.metrics.ridge.r2;
    document.getElementById("m-ridge-mae").textContent = `${data.metrics.ridge.mae} pts`;
    document.getElementById("m-ridge-rmse").textContent = data.metrics.ridge.rmse;

    document.getElementById("m-mlp-r2").textContent = data.metrics.mlp.r2;
    document.getElementById("m-mlp-mae").textContent = `${data.metrics.mlp.mae} pts`;
    document.getElementById("m-mlp-rmse").textContent = data.metrics.mlp.rmse;

    document.getElementById("m-clf-acc").textContent = data.metrics.classifier.accuracy;
    document.getElementById("m-clf-prec").textContent = data.metrics.classifier.precision;
    document.getElementById("m-clf-f1").textContent = data.metrics.classifier.f1;

    // Refresh plots with cache buster
    const v = data.cache_bust;
    document.getElementById("plot-loss").src = `/static/plots/loss_curve.png?v=${v}`;
    document.getElementById("plot-scatter").src = `/static/plots/actual_vs_predicted.png?v=${v}`;
    document.getElementById("plot-importance").src = `/static/plots/feature_importance.png?v=${v}`;

    trainStatus.textContent = `Model updated using ${data.metadata.n_samples} records. Active model: ${data.metadata.best_regressor_name}.`;
    trainStatus.className = "train-status";

    await runPrediction();
  } catch (err) {
    trainStatus.textContent = `Error: ${err.message}`;
    trainStatus.className = "train-status error";
  } finally {
    trainBtn.disabled = false;
    trainBtn.textContent = "Retrain Model";
  }
});

// Run an initial prediction on page load
runPrediction();
