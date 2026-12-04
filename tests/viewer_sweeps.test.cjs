// Run with `node --test tests/viewer_sweeps.test.cjs` (no npm dependencies).
// Exercise real viewer state/request handlers; WebGL drawing is stubbed because
// these checks concern mode selection, cache routing and asynchronous races.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../visualization/viewer.js"), "utf8")
  .replace(/^import .*;\n/gm, "")
  .replace(/main\(\)\.catch\(fail\);\s*$/, "");

function element() {
  return {
    value: "0", textContent: "", dataset: {}, hidden: true, disabled: false,
    checked: false, options: [], style: {},
    appendChild(option) { this.options.push(option); },
    replaceChildren() { this.options = []; },
    addEventListener() {},
    get selectedIndex() { return this.options.findIndex((option) => option.value === this.value); },
  };
}

function payload(sweeps = 1, used = sweeps) {
  const point = (kind, name) => ({
    kind, name, count: 3, features: true,
    origin_coord: [[0, 0, -1], [1, 0, 0], [0, 1, 2]],
    coord: [[0, 0, -1], [1, 0, 0], [0, 1, 2]],
  });
  return {
    sweeps,
    meta: {
      sample_token: "sample", sweeps_requested: sweeps, sweeps_used: used,
      source_sweeps: Array.from({ length: used }, (_, i) => ({ timestamp_us: 1000000 - i * 50000 })),
    },
    views: [point("original", "Original"), point("shared", "Shared"),
      point("global", "Global 0"), point("global", "Global 1"),
      point("local", "Local 0"), point("local", "Local 1")],
  };
}

function harness(fetch = async () => { throw new Error("unexpected fetch"); }) {
  const elements = new Map();
  const document = {
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, element());
      return elements.get(id);
    },
    createElement: () => element(), body: { dataset: {} },
  };
  const context = vm.createContext({
    document, fetch, console, AbortController, URLSearchParams,
    THREE: {},
  });
  vm.runInContext(source, context);
  vm.runInContext(`
    selectView = (options) => { globalThis.lastSelection = { options, view: views[Number(viewSelect.value)] }; };
    globalThis.actualUpdateColorMode = updateColorMode;
    globalThis.colorRefreshes = 0;
    updateColorMode = () => { globalThis.colorRefreshes++; };
    renderer = { preserve: "renderer" }; camera = { preserve: "camera" };
    controls = { preserve: "orbit target" }; cloud = { preserve: "old cloud" };
    activeSweeps = 1;
  `, context);
  context.initial = payload();
  vm.runInContext("applyPayload(initial, { initial: true })", context);
  return {
    context, elements,
    run(code) { return vm.runInContext(code, context); },
  };
}

function deferred() {
  let resolve;
  const promise = new Promise((done) => { resolve = done; });
  return { promise, resolve };
}

const response = (body, ok = true) => ({ ok, status: ok ? 200 : 500, json: async () => body });

test("switching to four sweeps preserves view ordinal, camera and color preference", async () => {
  const urls = [];
  const h = harness(async (url) => { urls.push(url); return response(payload(4)); });
  h.run('viewSelect.value = "3"; sweepSelect.value = "4"; preferredColorMode = "pca"; selectedPoint = 1;');
  const camera = h.run("camera");
  const controls = h.run("controls");
  await h.run("switchSweeps()");
  assert.deepEqual(urls, ["/api/views?sweeps=4"]);
  assert.equal(h.run("activeSweeps"), 4);
  assert.equal(h.run("lastSelection.view.name"), "Global 1");
  assert.equal(h.run("lastSelection.options.fit"), false);
  assert.equal(h.run("preferredColorMode"), "pca");
  assert.equal(h.run("camera"), camera);
  assert.equal(h.run("controls"), controls);
  assert.equal(h.run("selectedPoint"), null);
  assert.match(h.elements.get("sweep-info").textContent, /4 sweeps.*150\.0 ms/);
});

test("returning to the current sweep ignores an aborted older four-sweep response", async () => {
  const pending = deferred();
  let signal;
  const h = harness(async (_url, options) => { signal = options.signal; return pending.promise; });
  h.run('sweepSelect.value = "4"');
  const first = h.run("switchSweeps()");
  h.run('sweepSelect.value = "1"');
  await h.run("switchSweeps()");
  assert.equal(signal.aborted, true);
  pending.resolve(response(payload(4)));
  await first;
  assert.equal(h.run("activeSweeps"), 1);
  assert.equal(h.run("currentPayload.sweeps"), 1);
  assert.equal(h.run("colorRefreshes"), 1);
  assert.equal(h.elements.get("sweep-info").dataset.state, "");
  assert.match(h.elements.get("sweep-info").textContent, /^1 sweep/);
});

test("AV2 sweep metadata reports its native time span and reference ego frame", () => {
  const h = harness();
  h.context.ego = payload(4);
  delete h.context.ego.meta.source_sweeps;
  h.context.ego.meta.sweep_ages_s = [0, 0.1, 0.2, 0.30001];
  h.context.ego.meta.coordinate_frame = "ego";
  h.run("applyPayload(ego)");
  assert.match(h.elements.get("sweep-info").textContent, /^4 sweeps.*300\.0 ms/);
  assert.match(h.elements.get("sweep-info").textContent, /aligned to the current ego frame/);
  assert.equal(h.elements.get("point-cloud").dataset.sweepsUsed, "4");
});

test("a failed four-sweep load retains previous data and allows retry", async () => {
  let attempt = 0;
  const h = harness(async () => ++attempt === 1
    ? response({ error: "Previous LiDAR file is missing" }, false)
    : response(payload(4)));
  const previous = h.run("views");
  const cloud = h.run("cloud");
  h.run('sweepSelect.value = "4"');
  await h.run("switchSweeps()");
  assert.equal(h.run("views"), previous);
  assert.equal(h.run("cloud"), cloud);
  assert.equal(h.elements.get("sweep-select").value, "1");
  assert.equal(h.elements.get("sweep-info").dataset.state, "error");
  assert.match(h.elements.get("sweep-info").textContent, /Previous LiDAR file is missing/);
  assert.equal(h.run("colorRefreshes"), 1);
  h.run('sweepSelect.value = "4"');
  await h.run("switchSweeps()");
  assert.equal(h.run("activeSweeps"), 4);
  assert.equal(h.elements.get("sweep-info").dataset.state, "");
});

test("an empty mode response does not replace the previous point cloud", async () => {
  const h = harness(async () => response({ sweeps: 4, views: [] }));
  const previous = h.run("views");
  h.run('sweepSelect.value = "4"');
  await h.run("switchSweeps()");
  assert.equal(h.run("views"), previous);
  assert.equal(h.run("activeSweeps"), 1);
  assert.match(h.elements.get("sweep-info").textContent, /no point cloud views/);
});

test("scene-start shortages show actual sweep count and supplied reason", () => {
  const h = harness();
  h.context.partial = payload(4, 2);
  h.context.partial.meta.sweep_warning = "Scene starts after two sweeps";
  h.run("applyPayload(partial)");
  assert.match(h.elements.get("sweep-info").textContent, /^2 sweeps.*50\.0 ms/);
  assert.match(h.elements.get("sweep-info").textContent, /requested 4; Scene starts after two sweeps/);
  assert.equal(h.elements.get("point-cloud").dataset.sweepsUsed, "2");
});

test("feature queries are scoped to the active mode and legacy queries remain unchanged", async () => {
  for (const mode of [null, 1, 4]) {
    const urls = [];
    const h = harness(async (url) => {
      urls.push(url);
      return response({ colors: [[0, 0, 0], [1, 1, 1], [.5, .5, .5]], channels: 900, style: "sonata" });
    });
    h.context.mode = mode;
    h.run(`
      updateColorMode = actualUpdateColorMode;
      activeSweeps = mode; viewSelect.value = "1"; colorSelect.value = "pca";
      paintHeightColors = () => {}; render = () => {}; paintPointColors = () => {};
      cloud = { geometry: { getAttribute: () => ({ count: 3 }) } };
    `);
    await h.run("updateColorMode()");
    const query = new URL(urls[0], "http://localhost").searchParams;
    assert.equal(query.get("view"), "1");
    assert.equal(query.get("sweeps"), mode === null ? null : String(mode));
    assert.match(h.elements.get("color-info").textContent, /900-channel/);
  }
});

test("switching sweeps cancels feature requests and prevents stale colors from painting", async () => {
  const feature = deferred();
  let featureSignal;
  const h = harness(async (url, options) => {
    if (url.startsWith("/api/features")) { featureSignal = options.signal; return feature.promise; }
    return response(payload(4));
  });
  h.run(`
    updateColorMode = actualUpdateColorMode;
    viewSelect.value = "1"; colorSelect.value = "pca";
    globalThis.paints = 0;
    paintHeightColors = () => {}; render = () => {}; paintPointColors = () => { globalThis.paints++; };
    cloud = { geometry: { getAttribute: () => ({ count: 3 }) } };
  `);
  const oldFeature = h.run("updateColorMode()");
  h.run('sweepSelect.value = "4"');
  await h.run("switchSweeps()");
  assert.equal(featureSignal.aborted, true);
  feature.resolve(response({ colors: [[1, 0, 0], [1, 0, 0], [1, 0, 0]], channels: 900 }));
  await oldFeature;
  assert.equal(h.run("paints"), 0);
});

test("cancelling a sweep switch restarts interrupted PCA and clears its computing status", async () => {
  const oldFeature = deferred();
  const newFeature = deferred();
  const modeLoad = deferred();
  let featureCalls = 0;
  let oldSignal;
  const h = harness(async (url, options) => {
    if (url.startsWith("/api/views")) return modeLoad.promise;
    featureCalls++;
    if (featureCalls === 1) { oldSignal = options.signal; return oldFeature.promise; }
    return newFeature.promise;
  });
  h.run(`
    updateColorMode = actualUpdateColorMode;
    viewSelect.value = "1"; colorSelect.value = "pca";
    paintHeightColors = () => {}; render = () => {}; paintPointColors = () => {};
    cloud = { geometry: { getAttribute: () => ({ count: 3 }) } };
  `);
  const firstPCA = h.run("updateColorMode()");
  h.run('sweepSelect.value = "4"');
  const pendingSwitch = h.run("switchSweeps()");
  assert.equal(oldSignal.aborted, true);
  h.run('sweepSelect.value = "1"');
  await h.run("switchSweeps()");
  assert.equal(featureCalls, 2);
  assert.match(h.elements.get("feature-info").textContent, /Computing/);
  newFeature.resolve(response({ colors: [[0, 0, 0], [1, 1, 1], [.5, .5, .5]], channels: 900 }));
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(h.elements.get("feature-info").textContent, "");
  assert.match(h.elements.get("color-info").textContent, /900-channel/);
  oldFeature.resolve(response({ colors: [[1, 0, 0]], channels: 100 }));
  modeLoad.resolve(response(payload(4)));
  await Promise.all([firstPCA, pendingSwitch]);
  assert.equal(h.run("activeSweeps"), 1);
  assert.match(h.elements.get("color-info").textContent, /900-channel/);
});

test("failed sweep loads clear old similarity colors and restore the pick prompt", async () => {
  const h = harness(async () => response({ error: "No previous scan" }, false));
  h.run(`
    updateColorMode = actualUpdateColorMode;
    viewSelect.value = "1"; colorSelect.value = "similarity"; selectedPoint = 1;
    globalThis.heightPaints = 0;
    paintHeightColors = () => { globalThis.heightPaints++; };
    render = () => {};
    similarityLegend.hidden = false;
    featureInfo.textContent = "Point 2 selected. Click another point to compare.";
    sweepSelect.value = "4";
  `);
  await h.run("switchSweeps()");
  assert.equal(h.run("selectedPoint"), null);
  assert.equal(h.run("heightPaints"), 1);
  assert.equal(h.elements.get("similarity-legend").hidden, true);
  assert.match(h.elements.get("feature-info").textContent, /Click a point/);
  assert.equal(h.elements.get("sweep-info").dataset.state, "error");
});
