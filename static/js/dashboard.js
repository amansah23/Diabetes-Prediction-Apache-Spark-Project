let metricsChart = null;

const byId = (id) => document.getElementById(id);
const percent = (value) => `${(Number(value) * 100).toFixed(1)}%`;
const showError = (message) => {
  byId("errorBanner").hidden = false;
  byId("errorText").textContent = message;
};
const hideError = () => { byId("errorBanner").hidden = true; };

async function getJson(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
  return data;
}

function populateCategories(categories) {
  document.querySelectorAll("select[data-category]").forEach((select) => {
    const key = select.dataset.category;
    const values = categories[key] || [];
    select.innerHTML = "";
    const placeholder = document.createElement("option");
    placeholder.value = "";
    placeholder.textContent = values.length ? "Select an option" : "No values found";
    select.appendChild(placeholder);
    values.forEach((value) => {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = value;
      select.appendChild(option);
    });
  });
}

function renderMetrics(metrics, datasetRows, trainRows, testRows) {
  const lr = metrics.logistic_regression;
  const rf = metrics.random_forest;
  byId("datasetRows").textContent = Number(datasetRows).toLocaleString();
  byId("testRows").textContent = Number(testRows).toLocaleString();
  byId("datasetCaption").textContent = `${Number(trainRows).toLocaleString()} training · ${Number(testRows).toLocaleString()} testing`;
  byId("lrAccuracy").textContent = percent(lr.accuracy);
  byId("rfAccuracy").textContent = percent(rf.accuracy);

  const rows = [
    ["lrAccCell", lr.accuracy], ["lrF1Cell", lr.f1],
    ["lrPrecisionCell", lr.precision], ["lrRecallCell", lr.recall],
    ["rfAccCell", rf.accuracy], ["rfF1Cell", rf.f1],
    ["rfPrecisionCell", rf.precision], ["rfRecallCell", rf.recall],
  ];
  rows.forEach(([id, value]) => byId(id).textContent = percent(value));

  const context = byId("metricsChart").getContext("2d");
  if (metricsChart) metricsChart.destroy();
  metricsChart = new Chart(context, {
    type: "bar",
    data: {
      labels: ["Accuracy", "F1 score", "Weighted precision", "Weighted recall"],
      datasets: [
        { label: "Logistic Regression", data: [lr.accuracy, lr.f1, lr.precision, lr.recall], backgroundColor: "#4686e8", borderRadius: 5, maxBarThickness: 28 },
        { label: "Random Forest", data: [rf.accuracy, rf.f1, rf.precision, rf.recall], backgroundColor: "#8a70db", borderRadius: 5, maxBarThickness: 28 },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { position: "bottom", labels: { usePointStyle: true, boxWidth: 7, padding: 20, font: { family: "DM Sans", size: 11 } } } },
      scales: {
        y: { beginAtZero: true, max: 1, ticks: { callback: (v) => `${Math.round(v * 100)}%`, font: { size: 10 } }, grid: { color: "#edf1f3" } },
        x: { grid: { display: false }, ticks: { font: { size: 10 } } },
      },
    },
  });
}

function renderImportance(items) {
  const container = byId("importanceList");
  container.innerHTML = "";
  if (!items || !items.length) {
    container.textContent = "Feature importance is unavailable.";
    return;
  }
  const max = Math.max(...items.map((item) => item.importance), 0.00001);
  items.forEach((item) => {
    const row = document.createElement("div");
    row.className = "importance-row";
    const label = document.createElement("div");
    label.className = "importance-label";
    const name = document.createElement("span");
    name.textContent = item.feature;
    const value = document.createElement("span");
    value.textContent = Number(item.importance).toFixed(4);
    label.append(name, value);
    const track = document.createElement("div");
    track.className = "bar-track";
    const fill = document.createElement("div");
    fill.className = "bar-fill";
    fill.style.width = `${(item.importance / max) * 100}%`;
    track.appendChild(fill);
    row.append(label, track);
    container.appendChild(row);
  });
}

function renderProbabilities(containerId, probabilities) {
  const container = byId(containerId);
  container.innerHTML = "";
  probabilities.forEach((item) => {
    const row = document.createElement("div");
    row.className = "probability-item";
    const label = document.createElement("span");
    label.textContent = item.label;
    const track = document.createElement("div");
    track.className = "probability-track";
    const fill = document.createElement("div");
    fill.className = "probability-fill";
    fill.style.width = `${Math.max(0, Math.min(100, item.probability))}%`;
    track.appendChild(fill);
    const value = document.createElement("span");
    value.className = "probability-value";
    value.textContent = `${Number(item.probability).toFixed(1)}%`;
    row.append(label, track, value);
    container.appendChild(row);
  });
}

async function loadDashboard() {
  byId("engineStatus").textContent = "Training models…";
  try {
    const data = await getJson("/api/dashboard");
    hideError();
    byId("engineStatus").textContent = "Models ready";
    renderMetrics(data.metrics, data.dataset_rows, data.train_rows, data.test_rows);
    populateCategories(data.categories);
    renderImportance(data.feature_importance);
  } catch (error) {
    byId("engineStatus").textContent = "Needs attention";
    showError(error.message);
  }
}

byId("predictionForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = byId("predictButton");
  button.disabled = true;
  button.innerHTML = "Running models…";
  try {
    const formData = new FormData(event.currentTarget);
    const payload = Object.fromEntries(formData.entries());
    const data = await getJson("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    hideError();
    byId("resultsPlaceholder").hidden = true;
    byId("resultsPanel").hidden = false;
    byId("lrPrediction").textContent = data.logistic_regression.prediction;
    byId("rfPrediction").textContent = data.random_forest.prediction;
    renderProbabilities("lrProbabilities", data.logistic_regression.probabilities);
    renderProbabilities("rfProbabilities", data.random_forest.probabilities);
    byId("predictionNotice").textContent = data.notice;
  } catch (error) {
    showError(error.message);
  } finally {
    button.disabled = false;
    button.innerHTML = 'Generate predictions <span>→</span>';
  }
});

loadDashboard();
