(() => {
  "use strict";
  const data = window.HIGH4_FINAL;
  const $ = (id) => document.getElementById(id);
  if (!data?.datasets) {
    $("missing").hidden = false;
    $("download").disabled = true;
    return;
  }

  const labels = {
    pca_ridge: "PCA + Ridge",
    decision_tree: "Decision Tree",
    random_forest: "Random Forest",
    adaboost: "AdaBoost",
    gradient_boosting: "Gradient Boosting",
    hist_gradient_boosting: "Histogram Gradient Boosting",
    xgboost: "XGBoost",
    lightgbm_l1: "LightGBM",
    moving_average: "28-day moving average",
    seasonal_naive: "Sales two weeks earlier",
    series_average: "Historical average",
  };
  const esc = (value) => String(value).replace(/[&<>"']/g,
    (symbol) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[symbol]));
  const number = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });
  const dateFormat = new Intl.DateTimeFormat("en-US", { dateStyle: "medium", timeZone: "UTC" });
  const num = (value) => value == null ? "—" : number.format(value);
  const pct = (value) => value == null ? "—" : (100 * value).toFixed(2) + "%";
  const dec = (value) => value == null ? "—" : value.toFixed(4);
  const displayDate = (date) => dateFormat.format(new Date(date + "T00:00:00Z"));
  const modelPicker = $("model");
  const dayPicker = $("day-picker");
  let dailyRows = [];
  let dailyScope = "";

  for (const key of Object.keys(data.datasets.m5.models)) modelPicker.add(new Option(labels[key], key));
  modelPicker.value = "lightgbm_l1";

  function state() {
    const dataset = $("dataset").value;
    const split = $("split").value;
    const key = modelPicker.value;
    const panel = data.datasets[dataset];
    return { dataset, split, key, panel, current: panel.models[key].splits[split] };
  }

  function table(headings, rows, selected = -1) {
    return "<table><thead><tr>" + headings.map((value) => '<th scope="col">' + esc(value) + "</th>").join("")
      + "</tr></thead><tbody>" + rows.map((row, index) =>
        '<tr' + (index === selected ? ' class="selected"' : '') + '>' + row.map((value, column) =>
          column === 0 ? '<th scope="row">' + esc(value) + "</th>" : "<td>" + esc(value) + "</td>").join("") + "</tr>"
      ).join("") + "</tbody></table>";
  }

  function renderRanking(panel, split, current) {
    const scores = Object.entries(panel.models).map(([key, model]) => [key, model.splits[split].wape]);
    const largest = Math.max(1, ...scores.map(([, wape]) => wape ?? 0));
    scores.sort(([, a], [, b]) => (a ?? Infinity) - (b ?? Infinity));
    $("ranking").innerHTML = '<div class="ranking-list">' + scores.map(([key, wape]) => `
      <button type="button" class="ranking-row" data-model="${key}" aria-pressed="${key === current}">
        <span>${esc(labels[key])}</span><strong>${pct(wape)}</strong>
        <span class="track" aria-hidden="true"><span style="width:${100 * (wape ?? 0) / largest}%"></span></span>
      </button>`).join("") + "</div>";
  }

  function renderDay() {
    if (!dailyRows.length) {
      $("chart-controls").hidden = true;
      $("chart").innerHTML = '<p class="chart-empty">Daily sales totals are available under Validation and Final comparison.</p>';
      return;
    }
    $("chart-controls").hidden = false;
    const index = Number(dayPicker.value);
    const day = dailyRows[index];
    const summary = displayDate(day.group) + " · " + num(day.actual_units) + " sold · " + num(day.predicted_sales) + " forecast";
    $("day-summary").textContent = summary;
    dayPicker.ariaValueText = summary;

    const width = 720;
    const height = 260;
    const left = 59;
    const right = 14;
    const top = 14;
    const bottom = 224;
    const max = Math.max(1, ...dailyRows.flatMap((row) => [row.actual_units, row.predicted_sales]));
    const x = (i) => left + i * (width - left - right) / Math.max(1, dailyRows.length - 1);
    const y = (units) => bottom - (bottom - top) * units / max;
    const points = (field) => dailyRows.map((row, i) => x(i) + "," + y(row[field])).join(" ");
    const grid = [0, 0.25, 0.5, 0.75, 1].map((part) => `
      <line x1="${left}" x2="${width - right}" y1="${y(max * part)}" y2="${y(max * part)}" stroke="#dce4d8"/>
      <text x="${left - 5}" y="${y(max * part) + 4}" text-anchor="end" fill="#5a645a" font-size="12">${num(Math.round(max * part))}</text>`).join("");
    $("chart").innerHTML = `
      <svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Daily recorded and forecast sales">
        ${grid}
        <polyline fill="none" stroke="#234e39" stroke-width="2" points="${points("actual_units")}"/>
        <polyline fill="none" stroke="#a65035" stroke-width="2" points="${points("predicted_sales")}"/>
        <line x1="${x(index)}" x2="${x(index)}" y1="${top}" y2="${bottom}" stroke="#879481" stroke-dasharray="3 4"/>
        <circle cx="${x(index)}" cy="${y(day.actual_units)}" r="4" fill="#234e39" stroke="#fffefa" stroke-width="2"/>
        <circle cx="${x(index)}" cy="${y(day.predicted_sales)}" r="4" fill="#a65035" stroke="#fffefa" stroke-width="2"/>
        <text x="${left}" y="246" fill="#5a645a" font-size="12">${displayDate(dailyRows[0].group)}</text>
        <text x="${width - right}" y="246" fill="#5a645a" font-size="12" text-anchor="end">${displayDate(dailyRows.at(-1).group)}</text>
      </svg>`;
  }

  function render() {
    const { dataset, split, key, panel, current } = state();
    const training = split === "training_sample";
    const window = split === "test"
      ? displayDate(panel.test_start) + " to " + displayDate(panel.end)
      : split === "validation"
        ? displayDate(panel.validation_start) + " to " + displayDate(panel.validation_end)
        : "Days used to train the model";
    const exclusions = panel.excluded_test_series ? " · " + num(panel.excluded_test_series) + " products at stores without earlier sales history excluded" : "";
    $("context").textContent = window + " · " + num(current.rows) + " sales records"
      + " · " + num(panel.training_sample_rows) + " training records per model" + (split === "test" ? exclusions : "");

    $("metrics").innerHTML = [
      ["Sales error", pct(current.wape), "Units off per 100 units sold"],
      ["Stock cost", dec(current.nsc), "Cost per unit sold, stocking the forecast"],
      ["Average sales", num(current.mean_sales), "Units sold per daily record"],
      ["Days with no sales", pct(current.zero_fraction), "Share of daily sales records"],
    ].map(([label, value, detail]) =>
      `<article><p>${label}</p><strong>${value}</strong><small>${detail}</small></article>`
    ).join("");

    const models = Object.entries(panel.models);
    const selected = models.findIndex(([id]) => id === key);
    $("comparison").innerHTML = table(
      ["Model", "Training error", "Validation error", "Final error", "Stock cost (as forecast)", "Stock cost (quantity rule)"],
      models.map(([id, model]) => {
        const score = model.splits[split];
        return [labels[id], pct(model.splits.training_sample.wape), pct(model.splits.validation.wape),
          pct(model.splits.test.wape), dec(score.nsc), dec(score.operational_nsc)];
      }), selected,
    );
    if (!training) {
      $("comparison").innerHTML += "<h3>Simple forecasts</h3>" + table(["Method", "Sales error", "Stock cost"],
        Object.entries(panel.baselines).map(([id, scores]) => [labels[id], pct(scores[split].wape), dec(scores[split].nsc)]));
    }
    $("operational").innerHTML = table(
      ["Model", "Quantity rule", "Units short", "Units left over", "Total cost", "Cost per unit sold"],
      models.map(([id, model]) => {
        const score = model.splits[split];
        return [labels[id], dataset === "m5" ? "Nearest whole unit" : "Stock the forecast",
          num(score.operational_shortage), num(score.operational_excess),
          num(data.shortage_cost * score.operational_shortage + data.excess_cost * score.operational_excess),
          dec(score.operational_nsc)];
      }), selected,
    );

    renderRanking(panel, split, key);
    dailyRows = current.analysis?.date ?? [];
    dayPicker.max = String(Math.max(0, dailyRows.length - 1));
    const scope = dataset + "/" + split;
    if (scope !== dailyScope) dayPicker.value = dayPicker.max;
    dailyScope = scope;
    renderDay();
    $("daily-table").innerHTML = dailyRows.length
      ? table(["Day", "Recorded sales", "Forecast sales", "Sales error"],
          dailyRows.map((row) => [displayDate(row.group), num(row.actual_units), num(row.predicted_sales), pct(row.wape)]))
      : "<p class=\"chart-empty\">Choose Validation or Final comparison to see daily numbers.</p>";

    const slowest = Math.max(1, ...models.map(([, model]) => model.training_seconds));
    $("efficiency").innerHTML = [...models].sort(([, a], [, b]) => a.training_seconds - b.training_seconds)
      .map(([id, model]) => `
        <div class="training-bar"><span>${esc(labels[id])}</span>
          <span class="track"><span style="width:${100 * model.training_seconds / slowest}%"></span></span>
          <strong>${num(model.training_seconds)} s</strong>
        </div>`).join("");
    $("efficiency-table").innerHTML = table(["Model", "Train (seconds)", "Forecast (seconds)", "Saved size (MB)", "Sales error"],
      models.map(([id, model]) => [labels[id], num(model.training_seconds), num(model.splits[split].inference_seconds),
        (model.model_bytes / 1_000_000).toFixed(3), pct(model.splits[split].wape)]), selected);
    const groups = current.analysis?.[$("group").value] ?? [];
    $("errors").innerHTML = groups.length
      ? table(["Group", "Records", "Recorded sales", "Sales error", "Total units off", "Share of total error", "Over or under forecast"],
          groups.map((row) => [row.group, num(row.rows), num(row.actual_units), pct(row.wape), num(row.absolute_error),
            pct(current.absolute_error ? row.absolute_error / current.absolute_error : null), pct(row.bias)]))
      : '<p class="chart-empty">Choose Validation or Final comparison to see where forecasts miss.</p>';
    const sizes = current.analysis?.calibration ?? [];
    $("calibration").innerHTML = sizes.length
      ? table(["Forecast size group", "Records", "Average actual sales", "Average forecast"],
          sizes.map((row) => [row.group, num(row.rows), num(row.actual_mean), num(row.forecast_mean)]))
      : '<p class="chart-empty">Choose Validation or Final comparison to compare forecast sizes.</p>';
  }

  for (const id of ["dataset", "split", "model", "group"]) $(id).addEventListener("change", render);
  dayPicker.addEventListener("input", renderDay);
  $("ranking").addEventListener("click", (event) => {
    const row = event.target.closest("button[data-model]");
    if (!row) return;
    modelPicker.value = row.dataset.model;
    render();
    $("ranking").querySelector('[aria-pressed="true"]').focus();
  });
  $("download").addEventListener("click", () => {
    const { dataset, panel, split } = state();
    const headings = ["dataset", "model", "partition", "wape", "nsc_q_equal_yhat", "operational_nsc", "shortage", "excess", "rows", "fit_seconds"];
    const rows = Object.entries(panel.models).map(([key, model]) => {
      const score = model.splits[split];
      return [dataset, key, split, score.wape, score.nsc, score.operational_nsc,
        score.shortage, score.excess, score.rows, model.training_seconds];
    });
    const csv = [headings, ...rows].map((row) => row.join(",")).join("\n") + "\n";
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "high4-" + dataset + "-" + split + ".csv";
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  render();
})();
