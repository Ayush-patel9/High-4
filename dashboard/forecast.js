(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const form = $("forecast-form");
  const dataset = $("forecast-model");
  const forecastDate = $("forecast-date");
  const history = $("sales-history");
  const file = $("sales-file");
  const button = $("run-forecast");
  const forecastLead = 14;
  const maxBytes = 128 * 1024;
  const number = new Intl.NumberFormat("en", { maximumFractionDigits: 2 });
  const dateFormat = new Intl.DateTimeFormat("en", { dateStyle: "medium", timeZone: "UTC" });
  let source = "";
  let result = null;
  let activeRequest = null;
  let fileRead = 0;

  function shift(day, delta) {
    const value = new Date(day + "T00:00:00Z");
    if (!day || Number.isNaN(value.getTime())) return "";
    value.setUTCDate(value.getUTCDate() + delta);
    return value.toISOString().slice(0, 10);
  }

  function displayDate(iso) {
    return dateFormat.format(new Date(iso + "T00:00:00Z"));
  }

  function localToday() {
    const today = new Date();
    return [
      today.getFullYear(),
      String(today.getMonth() + 1).padStart(2, "0"),
      String(today.getDate()).padStart(2, "0"),
    ].join("-");
  }

  function showError(message = "") {
    $("forecast-error").textContent = message;
    $("forecast-error").hidden = !message;
  }

  function resetResult() {
    activeRequest?.abort();
    activeRequest = null;
    result = null;
    $("forecast-values").hidden = true;
    $("forecast-pending").hidden = false;
    $("forecast-pending").textContent = "Add sales history and run a forecast to see your stock plan.";
    button.disabled = false;
    button.textContent = "Get forecast";
    showError();
  }

  function updateCutoff() {
    const cutoff = shift(forecastDate.value, -forecastLead);
    $("cutoff-note").textContent = cutoff
      ? "Use sales through " + displayDate(cutoff) + " or earlier."
      : "Use sales recorded at least 14 days before the forecast date.";
  }

  function setSource(value) {
    source = value;
    $("history-source").textContent = value;
  }

  function loadExample() {
    const target = forecastDate.value;
    if (!target || !forecastDate.validity.valid) {
      forecastDate.reportValidity();
      return;
    }
    fileRead++;
    file.value = "";
    resetResult();
    const family = dataset.value === "favorita";
    const pattern = [3, 2, 0, 4, 2, 7, 9];
    const sales = (i) => family ? (pattern[i % pattern.length] * 32.5 + 82.25).toFixed(2) : pattern[i % pattern.length];
    const rows = ["date,sales", shift(target, -364) + "," + sales(0)];
    for (let i = 0; i < 56; i++) rows.push(shift(target, i - 69) + "," + sales(i));
    history.value = rows.join("\n");
    setSource("Example sales");
  }

  $("load-example").addEventListener("click", loadExample);
  $("clear-history").addEventListener("click", () => {
    fileRead++;
    file.value = "";
    history.value = "";
    setSource("");
    resetResult();
    history.focus();
  });
  history.addEventListener("input", () => {
    fileRead++;
    file.value = "";
    setSource("");
    resetResult();
  });
  for (const field of [dataset, forecastDate]) {
    field.addEventListener("change", () => {
      resetResult();
      updateCutoff();
      if (source === "Example sales" && forecastDate.value) loadExample();
    });
  }
  file.addEventListener("change", async () => {
    const selected = file.files[0];
    const read = ++fileRead;
    if (!selected) return;
    resetResult();
    history.value = "";
    setSource("");
    if (selected.size > maxBytes) {
      file.value = "";
      showError("Choose a sales file smaller than 128 KB.");
      return;
    }
    try {
      const contents = await selected.text();
      if (read !== fileRead) return;
      history.value = contents;
      setSource("File loaded");
    } catch {
      if (read === fileRead) showError("This file could not be read. You can paste your sales instead.");
    }
  });

  function renderResult(output) {
    result = output;
    $("forecast-pending").hidden = true;
    $("forecast-values").hidden = false;
    $("result-date").textContent = displayDate(output.forecast_date);
    $("expected-sales").textContent = number.format(output.sales_forecast);
    $("stock-quantity").textContent = number.format(output.stock_quantity);
    $("quantity-note").textContent = output.dataset === "m5"
      ? "Stock quantity rounds expected sales to the nearest whole unit."
      : "Stock quantity follows the forecast in family sales units, which can include fractions.";
    $("result-cutoff").textContent = displayDate(output.sales_cutoff);
    $("result-days").textContent = output.recent_days + " of 56";
    $("result-annual").textContent = output.annual_day_available ? "Included" : "Not supplied";
    $("result-model").textContent = output.model;
    $("short-history").hidden = output.recent_days === 56;
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    resetResult();
    if (window.location.protocol === "file:") {
      $("server-message").hidden = false;
      showError("Open this page from the local forecast server.");
      return;
    }
    const body = JSON.stringify({ dataset: dataset.value, forecast_date: forecastDate.value, sales_csv: history.value });
    if (new TextEncoder().encode(body).length > maxBytes) {
      showError("Your sales history is too large. Include sales for only one store and product.");
      return;
    }
    const request = new AbortController();
    activeRequest = request;
    button.disabled = true;
    button.textContent = "Forecasting…";
    $("forecast-pending").textContent = "The model is reading your sales history.";

    try {
      const response = await fetch("/api/forecast", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body,
        signal: request.signal,
      });
      const output = await response.json();
      if (activeRequest !== request) return;
      $("server-message").hidden = true;
      if (response.ok) renderResult(output);
      else {
        $("forecast-pending").textContent = "Update your sales history and try again.";
        showError(output.error || "The forecast could not run.");
      }
    } catch (error) {
      if (activeRequest !== request || error.name === "AbortError") return;
      $("server-message").hidden = false;
      $("forecast-pending").textContent = "The forecast service could not be reached.";
      showError("Start the local forecast server and try again.");
    } finally {
      if (activeRequest === request) {
        activeRequest = null;
        button.disabled = false;
        button.textContent = "Get forecast";
      }
    }
  });

  $("download-forecast").addEventListener("click", () => {
    if (!result) return;
    const fields = ["dataset", "model", "forecast_date", "sales_cutoff", "sales_forecast", "stock_quantity", "recent_days", "annual_day_available"];
    const csv = fields.join(",") + "\n" + fields.map((key) => result[key]).join(",") + "\n";
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = "high4-forecast-" + result.forecast_date + ".csv";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });

  forecastDate.value = shift(localToday(), forecastLead);
  updateCutoff();
  if (window.location.protocol === "file:") $("server-message").hidden = false;
  else fetch("/api/health").then(async (response) => {
    if (!response.ok || !(await response.json()).ready) $("server-message").hidden = false;
  }).catch(() => { $("server-message").hidden = false; });
})();
