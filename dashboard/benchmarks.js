(() => {
  "use strict";
  const report = window.HIGH4_BENCHMARKS;
  const byId = (id) => document.getElementById(id);
  if (!report?.records?.length) return;
  const unitCosts = report.stocking_cost;
  const labels = {
    ridge: "Ridge", pca_ridge: "PCA + Ridge", decision_tree: "Decision Tree",
    random_forest: "Random Forest", adaboost: "AdaBoost",
    gradient_boosting: "Gradient boosting", lightgbm: "LightGBM", xgboost: "XGBoost",
  };
  const escape = (value) => String(value).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
  const percent = (value) => value == null ? "â€”" : (100 * value).toFixed(2) + "%";
  const sizeLabel = (bytes) => bytes < 1048576 ? (bytes / 1024).toFixed(1) + " KB" :
    (bytes / 1048576).toFixed(2) + " MB";
  const number = (value) => new Intl.NumberFormat("en-US", { maximumFractionDigits: 1 }).format(value);
  const windows = [...new Map(report.records.map((r) => [r.fold.start, r.fold])).values()];
  const windowSelect = byId("window");
  windowSelect.add(new Option("All three windows pooled", "all"));
  for (const fold of windows) windowSelect.add(new Option(fold.start + " to " + fold.end, fold.start));
  for (const [key, label] of Object.entries(labels)) byId("model").add(new Option(label, key));
  byId("model").value = "lightgbm";
  const params = new URLSearchParams(location.search);
  if (windows.some((f) => f.start === params.get("window"))) windowSelect.value = params.get("window");
  if (Object.hasOwn(labels, params.get("model"))) byId("model").value = params.get("model");
  byId("missing").hidden = true;
  byId("results").hidden = false;
  byId("download").disabled = false;
  const table = (headers, rows) => "<table><thead><tr>" +
    headers.map((h) => "<th scope='col'>" + escape(h) + "</th>").join("") +
    "</tr></thead><tbody>" + rows.map((row) => "<tr>" +
      row.map((cell) => "<td>" + escape(cell) + "</td>").join("") + "</tr>").join("") + "</tbody></table>";
  const selectedRecords = () => report.records.filter((r) => windowSelect.value === "all" || r.fold.start === windowSelect.value);
  function summaries() {
    return Object.keys(labels).map((model) => {
      const rows = selectedRecords().filter((r) => r.model === model);
      const sum = (key) => rows.reduce((total, r) => total + r.metrics[key], 0);
      const actual = sum("actual_units");
      return {
        model, rows: rows.reduce((n, r) => n + r.fold.validation_rows, 0),
        wape: actual ? sum("absolute_error") / actual : null,
        nsc: actual ? (unitCosts.underage_cost * sum("short_units") + unitCosts.overage_cost * sum("excess_units")) / actual : null,
        bias: actual ? sum("signed_bias_units") / actual : null,
        integer_nsc: actual ? rows.reduce((total, r) =>
          total + r.metrics.integer_forecast_policy.cost, 0) / actual : null,
        fit_seconds: rows.reduce((n, r) => n + r.fit_seconds, 0),
        predict_seconds: rows.reduce((n, r) => n + r.predict_seconds, 0),
        model_bytes: Math.max(...rows.map((r) => r.model_bytes)),
      };
    });
  }
  let daily = [];
  let point = 0;
  const canvas = byId("prediction-chart");
  canvas.tabIndex = 0;

  function draw() {
    if (!daily.length) return;
    const width = Math.max(260, canvas.clientWidth);
    const height = 245;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = width * ratio;
    canvas.height = height * ratio;
    const ctx = canvas.getContext("2d");
    ctx.scale(ratio, ratio);
    const left = 55, right = width - 16, top = 15, bottom = height - 35;
    const maximum = Math.max(1, ...daily.flatMap((r) => [r.units_sold, r.prediction])) * 1.07;
    const times = daily.map((r) => Date.parse(r.date + "T00:00:00Z"));
    const span = Math.max(times.at(-1) - times[0], 1);
    const x = (i) => left + (right - left) * (times[i] - times[0]) / span;
    const y = (v) => bottom - (bottom - top) * v / maximum;
    ctx.font = "11px system-ui";
    ctx.fillStyle = "#526052";
    for (let i = 0; i <= 4; i++) {
      const value = maximum * i / 4;
      ctx.strokeStyle = "#dbe1d8";
      ctx.beginPath(); ctx.moveTo(left, y(value)); ctx.lineTo(right, y(value)); ctx.stroke();
      ctx.fillText(number(value), 2, y(value) + 4);
    }
    for (const [key, color] of [["units_sold", "#275c3b"], ["prediction", "#a05b25"]]) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      daily.forEach((r, i) => {
        if (i === 0 || times[i] - times[i - 1] > 86400000) ctx.moveTo(x(i), y(r[key]));
        else ctx.lineTo(x(i), y(r[key]));
      });
      ctx.stroke();
    }
    ctx.strokeStyle = "#657065";
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(x(point), top); ctx.lineTo(x(point), bottom); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#526052";
    ctx.fillText(daily[0].date, left, height - 10);
    ctx.textAlign = "right"; ctx.fillText(daily.at(-1).date, right, height - 10);
    const row = daily[point];
    byId("chart-readout").textContent = row.date + " Â· observed " + number(row.units_sold) +
      " Â· predicted " + number(row.prediction) + " Â· absolute error " + number(row.absolute_error);
  }
  canvas.addEventListener("pointermove", (event) => {
    const bounds = canvas.getBoundingClientRect();
    const fraction = (event.clientX - bounds.left - 55) / Math.max(bounds.width - 71, 1);
    const first = Date.parse(daily[0].date + "T00:00:00Z");
    const last = Date.parse(daily.at(-1).date + "T00:00:00Z");
    const target = first + Math.max(0, Math.min(1, fraction)) * (last - first);
    point = daily.reduce((closest, row, index) =>
      Math.abs(Date.parse(row.date + "T00:00:00Z") - target) <
      Math.abs(Date.parse(daily[closest].date + "T00:00:00Z") - target) ? index : closest, 0);
    draw();
  });
  canvas.addEventListener("keydown", (event) => {
    if (!["ArrowLeft", "ArrowRight"].includes(event.key)) return;
    event.preventDefault();
    point = Math.max(0, Math.min(daily.length - 1, point + (event.key === "ArrowRight" ? 1 : -1)));
    draw();
  });
  window.addEventListener("resize", draw);

  function render() {
    const metric = byId("metric").value;
    const rows = summaries().sort((a, b) => a[metric] - b[metric]);
    const formatMetric = (value) => metric === "wape" ? percent(value) :
      metric === "model_bytes" ? sizeLabel(value) :
        metric === "nsc" ? value.toFixed(4) : value.toFixed(3) + " s";
    const max = Math.max(...rows.map((r) => r[metric]));
    byId("ranking").innerHTML = rows.map((r) =>
      "<div class='ranking'><span>" + escape(labels[r.model]) + "</span><div class='ranking-track'>" +
      "<div class='ranking-fill' style='width:" + (100 * r[metric] / Math.max(max, 1e-9)).toFixed(2) +
      "%'></div></div><span class='ranking-value'>" + formatMetric(r[metric]) + "</span></div>").join("");
    byId("metrics").innerHTML = table(
      ["Model", "WAPE", "Bias", "NSC q=y_hat", "NSC whole units", "Fit (s)", "Predict (s)", "Pipeline size"],
      rows.map((r) => [labels[r.model], percent(r.wape), percent(r.bias), r.nsc.toFixed(4),
        r.integer_nsc.toFixed(4), r.fit_seconds.toFixed(3), r.predict_seconds.toFixed(3), sizeLabel(r.model_bytes)]));
    const records = selectedRecords();
    const first = records[0];
    byId("protocol").textContent = number(first.fold.sample_rows) + " training rows per window Â· " +
      number(rows[0].rows) + " scored rows per model Â· 21 predictors Â· 14-day lead. " +
      (windowSelect.value === "all" ? "Times are summed across windows; size is the largest fitted pipeline." :
        "Fit through " + first.fold.fit_through + ".");
    const selected = records.filter((r) => r.model === byId("model").value);
    daily = selected.flatMap((r) => r.daily).sort((a, b) => a.date.localeCompare(b.date));
    point = Math.min(point, daily.length - 1);
    draw();
    byId("daily-table").innerHTML = table(["Date", "Observed", "Predicted", "Absolute error"],
      daily.map((r) => [r.date, number(r.units_sold), number(r.prediction), number(r.absolute_error)]));
    byId("calibration-table").innerHTML = table(["Window", "Bin", "Observed mean", "Forecast mean", "Rows"],
      selected.flatMap((r) => r.calibration.map((bin, index) =>
        [r.fold.start, index + 1, number(bin.actual), number(bin.predicted), number(bin.rows)])));
    const cohorts = new Map();
    for (const record of selected) {
      for (const row of record.groups[byId("cohort").value]) {
        const group = cohorts.get(row.group) || { group: row.group, rows: 0, actual_units: 0, absolute_error: 0, signed_error: 0 };
        for (const key of ["rows", "actual_units", "absolute_error", "signed_error"]) group[key] += row[key];
        cohorts.set(row.group, group);
      }
    }
    const totalError = [...cohorts.values()].reduce((n, r) => n + r.absolute_error, 0);
    byId("groups").innerHTML = table(["Group", "Rows", "WAPE", "Bias (units)", "Error share"],
      [...cohorts.values()].sort((a, b) => b.absolute_error - a.absolute_error).map((r) =>
        [r.group, number(r.rows), percent(r.actual_units ? r.absolute_error / r.actual_units : null),
          number(r.signed_error), percent(totalError ? r.absolute_error / totalError : null)]));
    const pca = records.filter((r) => r.model === "pca_ridge");
    const paired = summaries();
    const change = 100 * (paired.find((r) => r.model === "pca_ridge").wape - paired.find((r) => r.model === "ridge").wape);
    byId("pca-result").textContent = "PCA retained " +
      [...new Set(pca.map((r) => r.pca.components))].join(" / ") + " of 21 components across the selected windows. " +
      "PCA + Ridge WAPE is " + Math.abs(change).toFixed(3) + " percentage points " +
      (change > 0 ? "higher" : "lower") + " than the matched Ridge baseline.";
    byId("limitations").replaceChildren(...report.protocol.limitations.map((text) => {
      const li = document.createElement("li"); li.textContent = text; return li;
    }));
    const query = new URLSearchParams({ window: windowSelect.value, model: byId("model").value });
    history.replaceState(null, "", "?" + query);
  }
  for (const id of ["window", "metric", "model", "cohort"]) byId(id).addEventListener("change", render);
  byId("download").addEventListener("click", () => {
    const rows = [["model", "window", "wape", "bias_ratio", "nsc", "integer_nsc",
      "fit_seconds_sum", "predict_seconds_sum", "max_pipeline_bytes"],
      ...summaries().map((r) => [labels[r.model], windowSelect.value, r.wape, r.bias,
        r.nsc, r.integer_nsc, r.fit_seconds, r.predict_seconds, r.model_bytes])];
    const csv = rows.map((row) => row.map((cell) => '"' + String(cell).replace(/"/g, '""') + '"').join(",")).join("\r\n");
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url; anchor.download = "m5-development-benchmarks.csv"; anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  render();
})();
