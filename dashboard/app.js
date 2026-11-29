(() => {
  "use strict";

  const data = window.HIGH4_VALIDATION;
  const modelComparison = window.HIGH4_MODEL_COMPARISON;
  const rubricBenchmark = window.HIGH4_RUBRIC_BENCHMARK;
  const byId = (id) => document.getElementById(id);
  if (!data?.days?.length) {
    byId("load-error").hidden = false;
    return;
  }

  const models = {
    lightgbm: "LightGBM",
    moving_average: "Moving average",
    seasonal_naive: "Seasonal naive",
    series_average: "Series average",
  };
  const policies = {
    q_equal_y_hat: "Forecast quantity",
    safety_margin: "Safety margin",
    quantile: "Quantile",
  };
  const quantity = (value) => number.format(Math.round(value));
  const percent = (value) => value == null ? "—" : percentage.format(value);
  const signedPercent = (value) => value == null ? "—" : signedPercentage.format(value);
  const cost = (value) => value == null ? "—" : value.toFixed(3);
  const number = new Intl.NumberFormat("en-US");
  const percentage = new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 1, minimumFractionDigits: 1 });
  const signedPercentage = new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 1, minimumFractionDigits: 1, signDisplay: "exceptZero" });
  const monthDay = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", timeZone: "UTC" });
  const fullDate = new Intl.DateTimeFormat("en-US", { year: "numeric", month: "short", day: "numeric", timeZone: "UTC" });
  const parseDate = (date) => new Date(date + "T00:00:00Z");
  const dateRange = (first, last) => first === last ? fullDate.format(parseDate(first)) : fullDate.formatRange(parseDate(first), parseDate(last));
  const stores = [...new Set(data.days.map((day) => day.store))].sort();
  const dates = [...new Set(data.days.map((day) => day.date))].sort();
  const viewNames = {
    overview: "Stock planning", errors: "Error analysis", policies: "Stock policies", models: "Model comparison",
  };
  const pageContext = {
    overview: "Observed sales and Phase 7 reference forecasts.",
    errors: "Inspect when and where the reference forecast misses.",
    policies: "Compare Phase 7 quantities under different stocking costs.",
    models: "Compare the reference and ensemble experiments across all four stores.",
  };
  const compareKeys = Object.keys(models).filter((name) => name !== "lightgbm");
  const periods = ["all", "14", "7", "custom"];
  const modelWindows = ["latest", "folds"];
  const scorePercent = new Intl.NumberFormat("en-US", {
    style: "percent", minimumFractionDigits: 2, maximumFractionDigits: 2,
  });
  const scorePoints = new Intl.NumberFormat("en-US", {
    minimumFractionDigits: 2, maximumFractionDigits: 2, signDisplay: "exceptZero",
  });
  const storeSelect = byId("store");
  const periodSelect = byId("period");
  const dateForm = byId("custom-dates");
  const startInput = byId("date-start");
  const endInput = byId("date-end");
  const defaultCosts = { ...data.costs };
  const scenario = { ...defaultCosts };
  let customRange = { start: data.validationStart, end: data.validationEnd };
  let granularity = "daily";
  let comparedModel = "";
  let view = "";
  let dailyOrder = "error";
  let chartMetric = "units";
  let modelWindow = "latest";
  let disposeChart = () => {};

  for (const store of stores) storeSelect.add(new Option(store.replace("_", "-"), store));
  storeSelect.disabled = false;
  periodSelect.disabled = false;
  storeSelect.addEventListener("change", applyRoute);
  periodSelect.addEventListener("change", () => {
    syncDateForm();
    applyRoute();
  });
  byId("reset-filters").addEventListener("click", () => {
    storeSelect.value = "all";
    periodSelect.value = "all";
    customRange = { start: data.validationStart, end: data.validationEnd };
    syncDateForm();
    applyRoute();
    storeSelect.focus();
  });
  for (const input of [startInput, endInput]) {
    input.min = data.validationStart;
    input.max = data.validationEnd;
    input.addEventListener("input", () => startInput.setCustomValidity(""));
  }
  dateForm.addEventListener("submit", (event) => {
    event.preventDefault();
    if (startInput.value > endInput.value) {
      startInput.setCustomValidity("The start date must be on or before the end date.");
      startInput.reportValidity();
      return;
    }
    customRange = { start: startInput.value, end: endInput.value };
    applyRoute();
    byId("announcement").textContent = dateRange(customRange.start, customRange.end);
  });
  byId("export").disabled = false;
  byId("forecast-lead").textContent = data.forecastLead + "-day forecast horizon";

  function syncDateForm() {
    dateForm.hidden = view === "models" || periodSelect.value !== "custom";
    if (dateForm.hidden) return;
    startInput.value = customRange.start;
    endInput.value = customRange.end;
    startInput.setCustomValidity("");
  }

  function routeFor(page) {
    const params = new URLSearchParams();
    if (storeSelect.value !== "all") params.set("store", storeSelect.value);
    if (periodSelect.value !== "all") params.set("period", periodSelect.value);
    if (periodSelect.value === "custom") {
      params.set("from", customRange.start);
      params.set("to", customRange.end);
    }
    if (granularity !== "daily") params.set("interval", granularity);
    if (comparedModel) params.set("compare", comparedModel);
    if (page === "models" && modelWindow !== "latest") params.set("window", modelWindow);
    const query = params.toString();
    return "#" + page + (query ? "?" + query : "");
  }

  function readRoute() {
    const [page, query] = window.location.hash.slice(1).split("?");
    if (page === "content" && view) return;
    const params = new URLSearchParams(query);
    const store = params.get("store");
    const period = params.get("period");
    const from = params.get("from");
    const to = params.get("to");
    const compare = params.get("compare");
    storeSelect.value = stores.includes(store) ? store : "all";
    periodSelect.value = periods.includes(period) ? period : "all";
    if (periodSelect.value === "custom") {
      customRange = dates.includes(from) && dates.includes(to) && from <= to
        ? { start: from, end: to } : { start: data.validationStart, end: data.validationEnd };
    }
    granularity = params.get("interval") === "weekly" ? "weekly" : "daily";
    comparedModel = compareKeys.includes(compare) ? compare : "";
    modelWindow = params.get("window") === "folds" ? "folds" : "latest";
    const target = Object.hasOwn(viewNames, page) ? page : "overview";
    const changedView = view && view !== target;
    render(target);
    syncDateForm();
    if (changedView) window.scrollTo(0, 0);
  }

  function applyRoute() {
    window.history.replaceState(null, "", routeFor(view));
    render(view);
  }

  function selection() {
    const period = periodSelect.value;
    const start = period === "custom" ? customRange.start : period === "all" ? data.validationStart :
      dates[Math.max(0, dates.length - Number(period))];
    const end = period === "custom" ? customRange.end : data.validationEnd;
    return {
      start,
      end,
      rows: data.days.filter((row) => row.date >= start && row.date <= end &&
        (storeSelect.value === "all" || row.store === storeSelect.value)),
    };
  }

  function sumRows(rows) {
    const forecasts = Object.fromEntries(Object.keys(models).map((key) => [key, { units: 0, error: 0 }]));
    const stocking = Object.fromEntries(Object.keys(policies).map((key) => [key, { units: 0, short: 0, excess: 0 }]));
    let sales = 0;
    for (const row of rows) {
      sales += row.sales;
      for (const [key, fields] of Object.entries(forecasts)) {
        fields.units += row.forecasts[key].units;
        fields.error += row.forecasts[key].error;
      }
      for (const [key, fields] of Object.entries(stocking)) {
        fields.units += row.policies[key].units;
        fields.short += row.policies[key].short;
        fields.excess += row.policies[key].excess;
      }
    }
    for (const fields of Object.values(forecasts)) {
      fields.wape = sales ? fields.error / sales : null;
      fields.bias = sales ? (fields.units - sales) / sales : null;
    }
    for (const fields of Object.values(stocking)) {
      fields.nsc = normalizedCost(fields, sales, defaultCosts);
    }
    return { sales, forecasts, stocking };
  }

  function normalizedCost(fields, sales, weights) {
    return sales ? (weights.short * fields.short + weights.excess * fields.excess) / sales : null;
  }

  function timeline(rows, size = 1) {
    const grouped = new Map();
    for (const row of rows) {
      if (!grouped.has(row.date)) grouped.set(row.date, []);
      grouped.get(row.date).push(row);
    }
    const entries = [...grouped.entries()];
    const points = [];
    for (let i = 0; i < entries.length; i += size) {
      const block = entries.slice(i, i + size);
      points.push({ first: block[0][0], last: block.at(-1)[0], ...sumRows(block.flatMap(([, days]) => days)) });
    }
    return points;
  }

  function render(nextView) {
    disposeChart();
    const changedView = nextView !== view;
    view = nextView;
    byId("filters").hidden = view === "models";
    for (const link of document.querySelectorAll("[data-view]")) {
      link.href = routeFor(link.dataset.view);
      if (link.dataset.view === view) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    }
    document.querySelector(".brand").href = routeFor("overview");

    byId("page-title").textContent = viewNames[view];
    byId("page-context").textContent = pageContext[view];
    document.title = viewNames[view] + " | High-4";
    const content = byId("view");
    if (view === "models") {
      renderModels(content);
      return;
    }
    const { start, end, rows } = selection();
    const total = sumRows(rows);
    byId("date-range").textContent = dateRange(start, end);
    byId("reset-filters").hidden = storeSelect.value === "all" && periodSelect.value === "all";
    if (!rows.length) {
      content.innerHTML = '<p class="panel message">No observations for these filters.</p>';
      byId("export").disabled = true;
      return;
    }
    byId("export").disabled = false;
    if (view === "errors") renderErrors(content, rows, total);
    else if (view === "policies") renderPolicies(content, total);
    else renderOverview(content, rows, total);
    if (changedView && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      content.animate([{ opacity: 0.45, transform: "translateY(4px)" }, { opacity: 1, transform: "none" }],
        { duration: 160, easing: "ease-out" });
    }
  }

  function metric(label, value, detail, tone, trend) {
    return `<div class="metric"><dt class="metric-label">${label}</dt><dd class="metric-value">${value}</dd>
      ${detail ? `<dd class="metric-detail ${tone}">${detail}</dd>` : ""}
      <dd class="metric-trend" aria-hidden="true">${sparkline(trend, tone)}</dd></div>`;
  }

  function sparkline(values, tone) {
    const valid = values.filter((value) => value != null);
    if (valid.length < 2) return "";
    const minimum = Math.min(...valid);
    const spread = Math.max(...valid) - minimum;
    let started = false;
    const path = values.map((value, i) => {
      if (value == null) {
        started = false;
        return "";
      }
      const x = 2 + i * 96 / (values.length - 1);
      const y = spread ? 20 - 16 * (value - minimum) / spread : 12;
      const point = `${started ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`;
      started = true;
      return point;
    }).join(" ");
    return `<svg class="sparkline ${tone}" viewBox="0 0 100 24" preserveAspectRatio="none"><path d="${path}"/></svg>`;
  }

  function panel(title, body, subtitle = "", controls = "") {
    return `<section class="panel"><div class="panel-heading"><div><h2>${title}</h2>
      ${subtitle ? `<p class="panel-subtitle">${subtitle}</p>` : ""}</div>${controls}</div>${body}</section>`;
  }

  function renderOverview(content, rows, total) {
    const daily = timeline(rows);
    const point = total.forecasts.lightgbm;
    const baseline = total.forecasts.moving_average;
    const gain = point.wape == null ? null : (baseline.wape - point.wape) * 100;
    const comparison = gain == null ? "Moving average comparison" : `${Math.abs(gain).toFixed(1)} pp ${gain >= 0 ? "below" : "above"} moving average`;
    const intervals = `<div class="segmented" role="group" aria-label="Chart interval">
      <button type="button" data-interval="daily" aria-pressed="${granularity === "daily"}">Daily</button>
      <button type="button" data-interval="weekly" aria-pressed="${granularity === "weekly"}">Weekly</button></div>`;
    const series = [
      { name: "Actual sales", color: "#234e39", value: (day) => day.sales, area: true },
      { name: "LightGBM forecast", color: "#a65035", value: (day) => day.forecasts.lightgbm.units, dashed: true },
    ];
    if (comparedModel) series.push({ name: models[comparedModel], color: "#747b4c", dashed: true, dashPattern: "2 5",
      value: (day) => day.forecasts[comparedModel].units });
    const comparisonPicker = `<div class="compare-control"><label for="chart-compare">Compare</label>
      <select id="chart-compare"><option value="">None</option>
      ${compareKeys.map((key) =>
        `<option value="${key}" ${key === comparedModel ? "selected" : ""}>${models[key]}</option>`).join("")}
      </select></div>`;

    content.innerHTML = `
      <dl class="metrics">
        ${metric("Forecast WAPE", percent(point.wape), comparison, gain >= 0 ? "favorable" : "unfavorable",
          daily.map((day) => day.forecasts.lightgbm.wape))}
        ${metric("Units sold", quantity(total.sales), "", "", daily.map((day) => day.sales))}
        ${metric("Forecast bias", signedPercent(point.bias), point.bias < 0 ? "Net underforecast" : point.bias > 0 ? "Net overforecast" : "Forecast minus sales",
          point.bias < 0 ? "unfavorable" : "", daily.map((day) => day.forecasts.lightgbm.bias))}
        ${metric("Stocking cost (NSC)", cost(total.stocking.q_equal_y_hat.nsc), "Forecast quantity · provisional", "",
          daily.map((day) => day.stocking.q_equal_y_hat.nsc))}
      </dl>
      <div class="grid">
        ${panel("Sales vs. forecast", `<div class="chart-tools">${legend(series)}${comparisonPicker}</div>` +
          chartContainer("Sales and forecast units by date"), granularity === "daily" ? "Units per day" : "Units per 7-day block", intervals)}
        ${panel("Forecast accuracy", forecastBars(total)
          + `<a class="button button-secondary panel-action" href="${routeFor("models")}">Compare ensemble results</a>`, "WAPE · lower is better")}
      </div>
      ${panel("Stocking policy comparison", policyTable(total), "", `<a class="button button-quiet" href="${routeFor("policies")}">Simulate costs</a>`)}`;

    for (const button of content.querySelectorAll("[data-interval]")) {
      button.addEventListener("click", () => {
        granularity = button.dataset.interval;
        applyRoute();
        content.querySelector(`[data-interval="${granularity}"]`).focus();
      });
    }
    byId("chart-compare").addEventListener("change", (event) => {
      comparedModel = event.target.value;
      applyRoute();
      byId("chart-compare").focus();
    });
    disposeChart = mountChart(granularity === "daily" ? daily : timeline(rows, 7), series, quantity).dispose;
  }

  function forecastBars(total) {
    const ranked = Object.entries(total.forecasts).sort(([, a], [, b]) => a.error - b.error);
    const scale = Math.max(1, ...ranked.map(([, { wape }]) => wape ?? 0));
    return `<div class="forecast-list">${ranked.map(([key, forecast]) => `
      <div class="forecast-row ${key === "lightgbm" ? "is-point" : ""}">
        <span>${models[key]}</span><strong>${percent(forecast.wape)}</strong>
        <div class="track" aria-hidden="true"><span style="width:${100 * (forecast.wape ?? 0) / scale}%"></span></div>
      </div>`).join("")}</div>`;
  }

  function renderModels(content) {
    byId("export").disabled = !modelComparison;
    if (!modelComparison) {
      content.innerHTML = '<p class="panel message">Model comparison data is unavailable.</p>';
      return;
    }
    const { latest, folds, pooled, costs } = modelComparison;
    const latestWindow = modelWindow === "latest";
    const controls = `<div class="segmented" role="group" aria-label="Validation results">
      ${modelWindows.map((key) => `<button type="button" data-model-window="${key}"
        aria-pressed="${modelWindow === key}">${key === "latest" ? "Latest block" : "Earlier folds"}</button>`).join("")}</div>`;
    const reference = latestWindow ? latest.models[0].wape : pooled.reference;
    const candidate = latestWindow ? latest.models.at(-1).wape : pooled.round3;
    const delta = (candidate - reference) * 100;
    const heading = latestWindow ? "Latest validation block" : "Six earlier validation folds";
    const subtitle = latestWindow ? dateRange(latest.start, latest.end) : "Pooled WAPE and results for each fold";
    const metrics = `<dl class="metrics model-metrics">
      ${metric("Phase 7 reference WAPE", scorePercent.format(reference), "", "", [])}
      ${metric("Round 3 WAPE", scorePercent.format(candidate), "Proposed candidate", "", [])}
      ${metric("Change in WAPE", scorePoints.format(delta) + " pp", "Round 3 compared with Phase 7",
        delta <= 0 ? "favorable" : "unfavorable", [])}
    </dl>`;

    content.innerHTML = `<div class="model-toolbar"><div><h2>${heading}</h2><p class="panel-subtitle">${subtitle}</p></div>${controls}</div>
      ${metrics}${latestWindow ? latestModelResults(latest, costs) : earlierFoldResults(folds, pooled)}
      ${latestWindow ? accuracyAuditPanel(modelComparison.accuracyAudit) : ""}
      <p class="model-note">Earlier feature work used the latest block.
        <a href="../reports/m5_ensemble_results.md">Read the experiment report</a></p>
      ${rubricBenchmarkSection()}`;
    wireRubricBenchmarkControls(content);
    for (const button of content.querySelectorAll("[data-model-window]")) {
      button.addEventListener("click", () => {
        modelWindow = button.dataset.modelWindow;
        applyRoute();
        content.querySelector(`[data-model-window="${modelWindow}"]`).focus();
      });
    }
  }

  function accuracyAuditPanel(audit) {
    if (!audit) return "";
    const rows = [
      ["Continuous reference forecast", audit.pointNsc],
      ["Quantile rounded upward", audit.legacyQuantileNsc],
      ["Quantile with earlier-calibrated " + audit.rounding + " rounding", audit.calibratedQuantileNsc],
    ].map(([name, value]) => '<tr><th scope="row">' + name + '</th><td>' + value.toFixed(5) + '</td></tr>').join("");
    return panel("Reference accuracy and stocking audit",
      '<p class="metric-definition">Mean daily product-store sales are ' + audit.meanSales.toFixed(3) +
      ' units, and mean absolute error is ' + audit.mae.toFixed(3) + ' units. Their ratio is ' +
      scorePercent.format(audit.rowWape) + ' WAPE. Aggregating the same forecasts to all-store daily totals gives ' +
      scorePercent.format(audit.dailyWape) + '; row-level WAPE remains the primary score.</p>' +
      table("Reference stocking-policy audit", ["Policy", "Latest development NSC"], rows) +
      '<p class="panel-note">Rounding was selected on earlier development windows. Costs use shortage 2 and excess 1. These policies apply to the reference models and remain development results. <a href="../reports/forecast_accuracy_review.md">Read the audit</a></p>');
  }

  function rubricBenchmarkSection() {
    if (!rubricBenchmark?.datasets) return "";
    const datasets = Object.entries(rubricBenchmark.datasets);
    const options = datasets.map(([key, dataset]) =>
      `<option value="${key}">${key === "m5" ? "M5 · " : "Favorita · "}${dataset.config}</option>`).join("");
    return `<section class="rubric-benchmark">
      <h2>Course benchmark suite</h2>
      <p class="panel-note">Both daily FEV datasets use the same 17 lag, rolling-demand, and calendar predictors, training-sample cap, model settings, 14-day cutoff, metrics, and analysis methods. Target-date promotions and realized oil prices are excluded. The reserved holdout for each dataset was not materialized or accessed.</p>
      <div class="filter"><label for="benchmark-dataset">Dataset</label><select id="benchmark-dataset">${options}</select></div>
      <div id="benchmark-dataset-content"></div>
    </section>`;
  }

  function rubricDatasetHtml(datasetKey) {
    const dataset = rubricBenchmark.datasets[datasetKey];
    const entries = Object.values(dataset.models).sort((a, b) => a.wape - b.wape);
    const scoreRows = entries.map((model) => `<tr><th scope="row">${model.name.replaceAll("_", " ")}</th>
      <td>${scorePercent.format(model.wape)}</td><td>${signedPercent(model.signed_bias_ratio)}</td>
      <td>${model.provisional_nsc.toFixed(4)}</td></tr>`).join("");
    const ablationRows = entries.map((model) => {
      const without = dataset.feature_ablation.results[model.family];
      const delta = without ? (without.wape - model.wape) * 100 : NaN;
      return `<tr><th scope="row">${model.name.replaceAll("_", " ")}</th>
        <td>${scorePercent.format(model.wape)}</td><td>${without ? scorePercent.format(without.wape) : "—"}</td>
        <td>${Number.isFinite(delta) ? `${scorePoints.format(delta)} pp` : "—"}</td></tr>`;
    }).join("");
    const efficiencyRows = entries.map((model) => `<tr><th scope="row">${model.name.replaceAll("_", " ")}</th>
      <td>${model.training_seconds.toFixed(1)} s</td><td>${model.inference_seconds.toFixed(2)} s</td>
      <td>${number.format(model.model_bytes)}</td></tr>`).join("");
    const wapeScale = Math.max(...entries.map((model) => model.wape));
    const wapeChart = entries.map((model) => `<div class="forecast-row ${model.name === dataset.best_sample_model ? "is-point" : ""}">
      <span>${model.name.replaceAll("_", " ")}</span><strong>${scorePercent.format(model.wape)}</strong>
      <div class="track" aria-hidden="true"><span style="width:${100 * model.wape / wapeScale}%"></span></div></div>`).join("");
    const timeScale = Math.max(...entries.map((model) => model.training_seconds));
    const timeChart = [...entries].sort((a, b) => a.training_seconds - b.training_seconds).map((model) =>
      `<div class="forecast-row"><span>${model.name.replaceAll("_", " ")}</span><strong>${model.training_seconds.toFixed(1)} s</strong>
        <div class="track" aria-hidden="true"><span style="width:${100 * model.training_seconds / timeScale}%"></span></div></div>`).join("");
    const modelOptions = entries.map((model) => `<option value="${model.family}">${model.name.replaceAll("_", " ")}</option>`).join("");
    return `<p class="panel-note">Validation ${dataset.validation_start} to ${dataset.validation_end}. Fit cutoff: ${dataset.training_cutoff}. ${number.format(dataset.training_rows_used)} of ${number.format(dataset.training_rows_available)} eligible training rows per model. Best sample model: <strong>${dataset.best_sample_model.replaceAll("_", " ")}</strong>.</p>
      <div class="grid model-grid">
        ${panel("Required model comparison", table("Course model benchmark",
          ["Model", "WAPE", "Bias", "Provisional NSC"], scoreRows))}
        ${panel("WAPE by model", `<div class="forecast-list">${wapeChart}</div>`, "Lower is better")}
        ${panel("Feature analysis: calendar ablation", table("Calendar feature ablation",
          ["Model", "All features", "Without calendar", "WAPE change"], ablationRows),
          "Calendar predictors removed; positive change means WAPE worsened")}
      </div>
      ${panel("Model efficiency", table("Model efficiency comparison",
        ["Model", "Training time", "Inference time", "Serialized size (bytes)"], efficiencyRows),
        "Measured on the same row sample and validation block")}
      ${panel("Training-time comparison", `<div class="forecast-list">${timeChart}</div>`, "Lower is faster")}
      <div class="panel">
        <div class="model-toolbar"><div><h3>Prediction error analysis</h3><p class="panel-subtitle">WAPE segments by store, training-volume tier, zero-sales frequency, and date</p></div>
          <div class="filters"><label for="benchmark-error-model">Model</label><select id="benchmark-error-model">${modelOptions}</select>
          <label for="benchmark-error-dimension">Group by</label><select id="benchmark-error-dimension">
            <option value="store">Store</option><option value="volume_tier">Sales volume</option>
            <option value="zero_frequency">Zero-sales frequency</option><option value="date">Daily date</option>
            <option value="month">Month</option>
          </select></div></div>
        <div id="benchmark-error-results"></div>
      </div>
      <p class="model-note">NSC is provisional (shortage cost 2, excess cost 1); the project brief has not confirmed these weights.</p>`;
  }

  function wireRubricBenchmarkControls(content) {
    const datasetSelect = content.querySelector("#benchmark-dataset");
    const datasetContent = content.querySelector("#benchmark-dataset-content");
    if (!datasetSelect || !datasetContent) return;
    const renderDataset = () => {
      const dataset = rubricBenchmark.datasets[datasetSelect.value];
      datasetContent.innerHTML = rubricDatasetHtml(datasetSelect.value);
      wireRubricErrorControls(datasetContent, dataset);
    };
    datasetSelect.addEventListener("change", renderDataset);
    renderDataset();
  }

  function wireRubricErrorControls(content, dataset) {
    const modelSelect = content.querySelector("#benchmark-error-model");
    const dimensionSelect = content.querySelector("#benchmark-error-dimension");
    const results = content.querySelector("#benchmark-error-results");
    if (!modelSelect || !dimensionSelect || !results) return;
    const render = () => {
      const rows = dataset.error_analysis[modelSelect.value][dimensionSelect.value].map((row) =>
        `<tr><th scope="row">${row.group}</th><td>${number.format(row.rows)}</td>
          <td>${number.format(row.actual_units)}</td><td>${scorePercent.format(row.wape ?? 0)}</td>
          <td>${number.format(Math.round(row.absolute_error))}</td></tr>`).join("");
      results.innerHTML = table("Prediction error segments",
        ["Group", "Rows", "Actual units", "WAPE", "Absolute error (units)"], rows);
    };
    modelSelect.addEventListener("change", render);
    dimensionSelect.addEventListener("change", render);
    render();
  }

  function latestModelResults(latest, costs) {
    const [reference] = latest.models;
    const bestWape = Math.min(...latest.models.map((model) => model.wape));
    const bestNsc = Math.min(...latest.models.map((model) => model.nsc));
    const scale = Math.max(1, ...latest.models.map((model) => model.wape));
    const accuracy = [...latest.models].sort((a, b) => a.wape - b.wape).map((model) => `
      <div class="forecast-row ${model.wape === bestWape ? "is-point" : ""}">
        <span>${model.name}</span><strong>${scorePercent.format(model.wape)}</strong>
        <div class="track" aria-hidden="true"><span style="width:${100 * model.wape / scale}%"></span></div>
      </div>`).join("");
    const rows = latest.models.map((model) => `<tr><th scope="row">${model.name}</th>
      <td>${scorePercent.format(model.wape)}</td>
      <td>${scorePoints.format((model.wape - reference.wape) * 100)} pp</td>
      <td class="${model.bias < 0 ? "negative" : ""}">${signedPercent(model.bias)}</td>
      <td>${model.nsc.toFixed(4)}${model.nsc === bestNsc ? ' <span class="badge">Lowest NSC</span>' : ""}</td></tr>`).join("");
    const results = table("Latest-block comparison",
      ["Model", "WAPE", "Change vs. ref.", "Bias", "NSC"], rows);
    return `<div class="grid model-grid">
      ${panel("Accuracy and stock cost", results + `<p class="panel-note">
        NSC uses forecast quantity, with costs of ${costs.short} per short unit and ${costs.excess} per excess unit.</p>`)}
      ${panel("Forecast accuracy", `<div class="forecast-list">${accuracy}</div>`, "WAPE · lower is better")}
    </div>`;
  }

  function earlierFoldResults(folds, pooled) {
    const row = (label, { reference, round1, round3 }) => `<tr><th scope="row">${label}</th>
      <td>${scorePercent.format(reference)}</td><td>${scorePercent.format(round1)}</td>
      <td>${scorePercent.format(round3)}</td><td>${scorePoints.format((round3 - reference) * 100)} pp</td></tr>`;
    const rows = folds.map((fold) => row(dateRange(fold.start, fold.end), fold)).join("")
      + row("Pooled WAPE", pooled);
    return panel("WAPE by validation fold", table("Earlier validation folds",
      ["Date range", "Phase 7 reference", "Round 1", "Round 3", "Round 3 vs. ref."], rows)
      + '<p class="panel-note">Pooled WAPE weights each fold by units sold. Round 2 was evaluated on three of these six folds.</p>');
  }

  function renderErrors(content, rows, total) {
    const daily = timeline(rows);
    const showWape = chartMetric === "wape";
    const field = showWape ? "wape" : "error";
    const series = [
      { name: "LightGBM", color: "#234e39", value: (day) => day.forecasts.lightgbm[field] },
      { name: "Moving average", color: "#a65035", value: (day) => day.forecasts.moving_average[field], dashed: true },
    ];
    const useLogScale = showWape && daily.some((day) => series.some((line) => line.value(day) > 4));
    const metricButtons = `<div class="segmented" role="group" aria-label="Error chart metric">
      <button type="button" data-error-metric="units" aria-pressed="${!showWape}">Units</button>
      <button type="button" data-error-metric="wape" aria-pressed="${showWape}">WAPE</button></div>`;
    const storeRows = stores.filter((store) => rows.some((row) => row.store === store)).map((store) => {
      const summary = sumRows(rows.filter((row) => row.store === store));
      const point = summary.forecasts.lightgbm;
      return `<tr><th scope="row">${store.replace("_", "-")}</th><td>${quantity(summary.sales)}</td><td>${percent(point.wape)}</td>
        <td>${percent(summary.forecasts.moving_average.wape)}</td><td>${quantity(point.error)}</td>
        <td class="${point.bias < 0 ? "negative" : ""}">${signedPercent(point.bias)}</td></tr>`;
    });
    content.innerHTML = `<div class="grid">
      ${panel("Daily forecast error", legend(series) + chartContainer(showWape ? "Daily WAPE" : "Daily absolute forecast error"),
        showWape ? (useLogScale ? "WAPE · log scale" : "WAPE by date") : "Absolute error in units", metricButtons)}
      ${panel("Forecast accuracy", forecastBars(total), "WAPE · lower is better")}
      </div>
      ${panel("Daily breakdown", '<div id="daily-results"></div>', "", `<div class="compare-control">
        <label for="daily-sort">Sort by</label><select id="daily-sort">
        <option value="error">Absolute error</option><option value="wape">WAPE</option>
        <option value="date">Date</option></select></div>`)}
      ${panel("Error by store", table("Forecast error by store", ["Store", "Units sold", "LightGBM WAPE", "Moving avg. WAPE", "Absolute error (units)", "LightGBM bias"], storeRows.join(""))
        + '<p class="panel-note">WAPE is total absolute error divided by units sold. Bias is net forecast minus sales, as a share of units sold.</p>')}`;
    for (const button of content.querySelectorAll("[data-error-metric]")) {
      button.addEventListener("click", () => {
        chartMetric = button.dataset.errorMetric;
        render(view);
        content.querySelector(`[data-error-metric="${chartMetric}"]`).focus();
      });
    }
    const chart = mountChart(daily, series, showWape ? percent : quantity,
      { isPercentage: showWape, useLogScale });
    disposeChart = chart.dispose;
    const sort = byId("daily-sort");
    sort.value = dailyOrder;
    sort.addEventListener("change", () => {
      dailyOrder = sort.value;
      renderDailyRows(daily);
    });
    byId("daily-results").addEventListener("click", (event) => {
      const dateButton = event.target.closest("[data-chart-index]");
      if (dateButton) chart.focusPoint(Number(dateButton.dataset.chartIndex));
    });
    renderDailyRows(daily);
  }

  function renderDailyRows(daily) {
    const ranked = daily.map((day, index) => ({ day, index }));
    const compare = {
      error: (a, b) => b.forecasts.lightgbm.error - a.forecasts.lightgbm.error,
      wape: (a, b) => (b.forecasts.lightgbm.wape ?? -1) - (a.forecasts.lightgbm.wape ?? -1),
      date: (a, b) => a.first.localeCompare(b.first),
    };
    ranked.sort((a, b) => compare[dailyOrder](a.day, b.day) || a.index - b.index);
    const rows = ranked.map(({ day, index }) => {
      const point = day.forecasts.lightgbm;
      const label = monthDay.format(parseDate(day.first));
      return `<tr><th scope="row"><button class="date-button" type="button" data-chart-index="${index}"
        aria-label="Show ${label} on chart">${label}</button></th><td>${quantity(day.sales)}</td>
        <td>${quantity(point.units)}</td><td>${quantity(point.error)}</td><td>${percent(point.wape)}</td>
        <td class="${point.bias < 0 ? "negative" : ""}">${signedPercent(point.bias)}</td></tr>`;
    }).join("");
    byId("daily-results").innerHTML = table("Daily forecast breakdown",
      ["Date", "Units sold", "Forecast units", "Absolute error (units)", "WAPE", "Bias"], rows);
  }

  function table(label, headings, rows) {
    return `<div class="table-scroll" tabindex="0" role="region" aria-label="${label}">
      <table><thead><tr>${headings.map((heading) => `<th scope="col">${heading}</th>`).join("")}</tr></thead>
      <tbody>${rows}</tbody></table></div>`;
  }

  function policyTable(total, weights = defaultCosts) {
    const scored = Object.entries(total.stocking).map(([key, fields]) => [key, fields, normalizedCost(fields, total.sales, weights)]);
    const best = Math.min(...scored.map(([, , nsc]) => nsc ?? Infinity));
    const rows = scored.map(([key, fields, nsc]) => `<tr>
      <th scope="row">${policies[key]}${nsc === best ? ' <span class="badge">Lowest NSC</span>' : ""}</th>
      <td>${quantity(fields.units)}</td><td>${quantity(fields.short)}</td><td>${quantity(fields.excess)}</td>
      <td><strong>${cost(nsc)}</strong></td></tr>`);
    return table("Stocking policy comparison", ["Policy", "Stocked units", "Short units", "Excess units", "NSC"], rows.join(""));
  }

  function renderPolicies(content, total) {
    const scale = Math.max(1, ...Object.values(total.stocking).map((fields) => fields.short + fields.excess));
    const bars = Object.entries(total.stocking).map(([key, fields]) => `
      <div class="policy-bar-row"><span>${policies[key]}</span>
        <div class="stacked-track" aria-hidden="true"><span style="width:${100 * fields.short / scale}%"></span>
        <span style="width:${100 * fields.excess / scale}%"></span></div></div>`).join("");
    const keys = [{ name: "Short units", color: "#a65035" }, { name: "Excess units", color: "#234e39" }];
    const slider = (key, label) => `<div class="cost-control">
      <div><label for="cost-${key}">${label}</label><output id="weight-${key}" for="cost-${key}"></output></div>
      <input type="range" id="cost-${key}" min="0.25" max="${Math.max(6, Math.ceil(defaultCosts[key]))}" step="0.25" value="${scenario[key]}">
      </div>`;
    content.innerHTML = `<div class="grid">
      ${panel("Shortage and excess", legend(keys, true) + `<div class="policy-bars">${bars}</div>`, "Units by stocking policy")}
      ${panel("Cost simulator", `<div class="cost-controls">${slider("short", "Cost per short unit")}
        ${slider("excess", "Cost per excess unit")}</div>
        <button class="button button-secondary" type="button" id="reset-cost">Reset costs</button>`)}
      </div>
      ${panel("Stocking policy comparison", `<div id="policy-results"></div>
        <p class="panel-note">NSC divides weighted shortage and excess costs by units sold.</p>`)}
      ${panel("Order quantities", `<p class="metric-definition">Safety margin adds ${data.margin} units to each forecast and rounds up. The quantile policy rounds up the ${percent(data.quantile)} quantile forecast.</p>`)}`;
    const refresh = () => {
      for (const key of Object.keys(scenario)) byId("weight-" + key).value = scenario[key].toFixed(2);
      byId("policy-results").innerHTML = policyTable(total, scenario);
    };
    for (const key of Object.keys(scenario)) {
      byId("cost-" + key).addEventListener("input", (event) => {
        scenario[key] = Number(event.target.value);
        refresh();
      });
    }
    byId("reset-cost").addEventListener("click", () => {
      Object.assign(scenario, defaultCosts);
      for (const key of Object.keys(scenario)) byId("cost-" + key).value = scenario[key];
      refresh();
    });
    refresh();
  }

  function legend(series, blocks = false) {
    return `<div class="legend">${series.map(({ name, color, dashed }) => `<span class="legend-item">
      <span class="legend-line ${blocks ? "block" : dashed ? "dashed" : ""}" style="--series:${color}" aria-hidden="true"></span>${name}</span>`).join("")}</div>`;
  }

  function chartContainer(label) {
    return `<div id="chart" class="chart" tabindex="0" role="group"
      aria-label="${label}. Use arrow keys to inspect dates, Enter to pin, or Escape to dismiss.">
      <svg aria-hidden="true"></svg><div class="chart-tooltip" hidden aria-hidden="true"></div></div>`;
  }

  function mountChart(points, series, formatter, { isPercentage = false, useLogScale = false } = {}) {
    const chart = byId("chart");
    const svg = chart.querySelector("svg");
    const tip = chart.querySelector(".chart-tooltip");
    const maximum = Math.max(...points.flatMap((day) => series.map((line) => line.value(day) ?? 0)), isPercentage ? .1 : 1);
    const magnitude = 10 ** Math.floor(Math.log10(maximum / 4));
    const step = ([1, 2, 2.5, 5, 10].find((multiple) => multiple * magnitude >= maximum / 4) ?? 10) * magnitude;
    const tickCount = Math.ceil(maximum / step);
    const ceiling = useLogScale ? maximum * 1.08 : tickCount * step;
    const ticks = useLogScale
      ? [0, .5, 2, 10, ...Array.from({ length: Math.floor(Math.log10(ceiling)) + 1 }, (_, i) => 10 ** (i + 2))]
          .filter((value) => value <= ceiling)
      : Array.from({ length: tickCount + 1 }, (_, i) => i * step);
    const scale = useLogScale ? (value) => Math.log1p(value / .1) : (value) => value;
    let width, top, left, bottom, plotWidth, positionX, positionY, marker, activeIndex = -1;
    let pinned = false;

    function draw() {
      width = chart.clientWidth;
      const height = chart.clientHeight;
      left = useLogScale ? 67 : isPercentage ? 45 : 47;
      top = 10;
      bottom = height - 28;
      plotWidth = Math.max(width - left - 11, 1);
      positionX = (i) => left + (points.length === 1 ? .5 : i / (points.length - 1)) * plotWidth;
      positionY = (value) => bottom - scale(value) / scale(ceiling) * (bottom - top);
      svg.setAttribute("viewBox", `0 0 ${width} ${height}`);

      const grids = ticks.map((value) => {
        const y = positionY(value);
        const label = isPercentage ? `${quantity(value * 100)}%` : quantity(value);
        return `<line class="gridline" x1="${left}" y1="${y}" x2="${left + plotWidth}" y2="${y}"/>
          <text x="${left - 7}" y="${y + 4}" text-anchor="end">${label}</text>`;
      });
      const count = Math.min(points.length, width < 390 ? 4 : 7);
      const dateTicks = Array.from({ length: count }, (_, i) => {
        const index = count === 1 ? 0 : Math.round(i * (points.length - 1) / (count - 1));
        const anchor = count === 1 ? "middle" : i === 0 ? "start" : i === count - 1 ? "end" : "middle";
        return `<text x="${positionX(index)}" y="${height - 7}" text-anchor="${anchor}">${monthDay.format(parseDate(points[index].first))}</text>`;
      });
      const lines = series.map(({ value, color, dashed, dashPattern = "6 4", area }) => {
        let previous = false;
        const path = points.map((day, i) => {
          const current = value(day);
          const next = current == null ? "" : `${previous ? "L" : "M"}${positionX(i)},${positionY(current)}`;
          previous = current != null;
          return next;
        }).join(" ");
        const dots = points.length <= 7 ? points.map((day, i) => value(day) == null ? "" :
          `<circle cx="${positionX(i)}" cy="${positionY(value(day))}" r="3" fill="${color}"/>`).join("") : "";
        const fill = area && points.length > 1 ? `<path d="${path} L${positionX(points.length - 1)},${bottom} L${positionX(0)},${bottom} Z" fill="${color}" opacity=".07"/>` : "";
        return fill + `<path d="${path}" fill="none" stroke="${color}" stroke-width="2.5" stroke-linejoin="round"
          stroke-linecap="round" ${dashed ? `stroke-dasharray="${dashPattern}"` : ""}/>${dots}`;
      });
      svg.innerHTML = grids.join("") + dateTicks.join("") + lines.join("") + '<g class="marker"></g>';
      marker = svg.querySelector(".marker");
      if (activeIndex >= 0) show(activeIndex);
    }

    function show(index, announce = false) {
      activeIndex = index;
      const point = points[index];
      const x = positionX(index);
      const values = series.map((line) => ({ ...line, value: line.value(point) }));
      marker.innerHTML = `<line x1="${x}" y1="${top}" x2="${x}" y2="${bottom}" stroke="#869283" stroke-dasharray="3 3"/>`
        + values.filter(({ value }) => value != null).map(({ value, color }) =>
          `<circle cx="${x}" cy="${positionY(value)}" r="4" fill="${color}" stroke="#fffefa" stroke-width="1.5"/>`).join("");
      const label = dateRange(point.first, point.last);
      tip.innerHTML = `<strong>${label}</strong>` + values.map(({ name, value }) =>
        `<div class="tooltip-value"><span>${name}</span><strong>${value == null ? "—" : formatter(value)}</strong></div>`).join("");
      tip.hidden = false;
      const tooltipWidth = tip.offsetWidth;
      tip.style.left = `${Math.max(0, Math.min(width - tooltipWidth, x + tooltipWidth + 12 > width ? x - tooltipWidth - 10 : x + 10))}px`;
      tip.style.top = "8px";
      if (announce) byId("announcement").textContent = label + ". " + values.map(({ name, value }) =>
        name + " " + (value == null ? "unavailable" : formatter(value))).join(". ");
    }

    function hide() {
      activeIndex = -1;
      marker.replaceChildren();
      tip.hidden = true;
    }

    function indexAt(event) {
      const offset = event.clientX - chart.getBoundingClientRect().left;
      return Math.round(Math.max(0, Math.min(1, (offset - left) / plotWidth)) * (points.length - 1));
    }

    function togglePin(index) {
      pinned = !(pinned && activeIndex === index);
      if (pinned) show(index, true);
      else hide();
    }

    chart.addEventListener("pointermove", (event) => {
      if (!pinned) show(indexAt(event));
    });
    chart.addEventListener("click", (event) => togglePin(indexAt(event)));
    chart.addEventListener("pointerleave", () => { if (!pinned) hide(); });
    chart.addEventListener("blur", () => { if (!pinned) hide(); });
    chart.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        pinned = false;
        hide();
        return;
      }
      if (event.key === "Enter") {
        event.preventDefault();
        togglePin(Math.max(0, activeIndex));
        return;
      }
      const delta = event.key === "ArrowLeft" ? -1 : event.key === "ArrowRight" ? 1 : 0;
      if (!delta) return;
      event.preventDefault();
      show(activeIndex < 0 ? (delta > 0 ? 0 : points.length - 1) :
        Math.max(0, Math.min(points.length - 1, activeIndex + delta)), true);
    });
    draw();
    const observer = new ResizeObserver(draw);
    observer.observe(chart);
    return {
      dispose: () => observer.disconnect(),
      focusPoint(index) {
        chart.focus({ preventScroll: true });
        chart.scrollIntoView({ block: "nearest" });
        pinned = true;
        show(index, true);
      },
    };
  }

  function downloadCsv(records, filename) {
    const csv = records.map((fields) => fields.join(",")).join("\n");
    const url = URL.createObjectURL(new Blob([csv + "\n"], { type: "text/csv;charset=utf-8" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    link.click();
    byId("announcement").textContent = "CSV prepared for download.";
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function exportModelComparison() {
    const { latest, folds, pooled } = modelComparison;
    if (modelWindow === "latest") {
      downloadCsv([
        ["start", "end", "model", "wape", "forecast_bias", "nsc"],
        ...latest.models.map(({ name, wape, bias, nsc }) => [latest.start, latest.end, name, wape, bias, nsc]),
      ], "high-4-models-latest.csv");
    } else {
      downloadCsv([
        ["aggregate", "start", "end", "reference_wape", "round_1_wape", "round_3_wape"],
        ...folds.map(({ start, end, reference, round1, round3 }) => ["fold", start, end, reference, round1, round3]),
        ["pooled", "", "", pooled.reference, pooled.round1, pooled.round3],
      ], "high-4-models-folds.csv");
    }
  }

  byId("export").addEventListener("click", () => {
    if (view === "models") {
      exportModelComparison();
      return;
    }
    const { rows, start, end } = selection();
    const headings = ["date", "store_id", "units_sold"];
    const modelFields = ["units", "error"];
    const policyFields = ["units", "short", "excess"];
    const includeScenario = view === "policies";
    for (const key of Object.keys(models)) headings.push(...modelFields.map((field) => `${key}_${field}`));
    for (const key of Object.keys(policies)) headings.push(...policyFields.map((field) => `${key}_${field}`));
    if (includeScenario) headings.push("short_unit_cost", "excess_unit_cost", ...Object.keys(policies).map((key) => `${key}_scenario_nsc`));
    const records = [headings, ...rows.map((row) => [row.date, row.store, row.sales,
      ...Object.keys(models).flatMap((key) => modelFields.map((field) => row.forecasts[key][field])),
      ...Object.keys(policies).flatMap((key) => policyFields.map((field) => row.policies[key][field])),
      ...(includeScenario ? [scenario.short, scenario.excess, ...Object.keys(policies).map((key) =>
        normalizedCost(row.policies[key], row.sales, scenario))] : []),
    ])];
    downloadCsv(records, `high-4-${view}-${storeSelect.value}-${start}_${end}.csv`);
  });
  window.addEventListener("hashchange", readRoute);
  readRoute();
})();
