// Exercise data aggregation and control logic without browser automation.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");
const root = path.resolve(__dirname, "..");

class Element {
  constructor(id) {
    this.id = id;
    this.value = "";
    this.innerHTML = "";
    this.textContent = "";
    this.hidden = false;
    this.clientWidth = 800;
    this.options = [];
    this.listeners = {};
  }
  add(option) {
    this.options.push(option);
    if (this.options.length === 1) this.value = option.value;
  }
  addEventListener(event, callback) { this.listeners[event] = callback; }
  replaceChildren(...children) { this.children = children; }
  getContext() { return new Proxy({}, { get: () => () => {} }); }
  getBoundingClientRect() { return { left: 0, width: 800 }; }
  click() { this.clicked = true; }
}
const elements = new Map();
const get = (id) => {
  if (!elements.has(id)) elements.set(id, new Element(id));
  return elements.get(id);
};
get("metric").value = "wape";
get("cohort").value = "store_id";
let exportedBlob;
const browserUrl = class extends URL {};
browserUrl.createObjectURL = (blob) => { exportedBlob = blob; return "blob:test"; };
browserUrl.revokeObjectURL = () => {};
const context = {
  window: { devicePixelRatio: 1, addEventListener() {} },
  document: { getElementById: get, createElement: (tag) => new Element(tag) },
  Option: class { constructor(text, value) { this.text = text; this.value = value; } },
  location: { search: "" }, history: { replaceState() {} },
  URLSearchParams, URL: browserUrl, Blob, Intl, Map, setTimeout: () => {},
};
vm.createContext(context);
vm.runInContext(fs.readFileSync(path.join(root, "dashboard/benchmark-data.js"), "utf8"), context);
vm.runInContext(fs.readFileSync(path.join(root, "dashboard/benchmarks.js"), "utf8"), context);
const report = context.window.HIGH4_BENCHMARKS;
const change = (id, value) => {
  get(id).value = value;
  get(id).listeners.change();
};
assert.equal(get("results").hidden, false);
assert.equal(get("download").disabled, false);
assert.match(get("metrics").innerHTML, /NSC whole units/);
assert.equal((get("metrics").innerHTML.match(/<tr>/g) || []).length, 9);
assert.match(get("metrics").innerHTML, /LightGBM<\/td><td>63\.86%/);
let cases = 0;
for (const start of ["all", ...new Set(report.records.map((r) => r.fold.start))]) {
  change("window", start);
  for (const model of new Set(report.records.map((r) => r.model))) {
    change("model", model);
    for (const cohort of ["store_id", "volume", "zero_frequency"]) {
      change("cohort", cohort);
      assert.match(get("groups").innerHTML, /Error share/);
      assert.ok(!get("groups").innerHTML.includes("NaN"));
      assert.ok(!get("metrics").innerHTML.includes("Infinity"));
      assert.match(get("chart-readout").textContent, /observed/);
      cases++;
    }
  }
}
change("window", "2015-11-28");
change("model", "pca_ridge");
assert.match(get("pca-result").textContent, /13 of 21/);
for (const metric of ["wape", "nsc", "fit_seconds", "predict_seconds", "model_bytes"]) {
  change("metric", metric);
  assert.equal((get("ranking").innerHTML.match(/class='ranking'/g) || []).length, 8);
}
get("prediction-chart").listeners.keydown({ key: "ArrowRight", preventDefault() {} });
assert.match(get("chart-readout").textContent, /2015-11-29/);
get("download").listeners.click();
exportedBlob.text().then((csv) => {
  assert.equal(csv.split("\r\n").length, 9);
  assert.ok(csv.includes('"2015-11-28"'));
  assert.ok(csv.includes('"nsc"'));
  assert.ok(csv.includes('"integer_nsc"'));
  console.log("Dashboard logic passed", cases, "window/model/cohort combinations, rankings, chart keys and CSV export.");
});
