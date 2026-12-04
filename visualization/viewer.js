import * as THREE from "three";
import { OrbitControls } from "/vendor/OrbitControls.js";

const viewSelect = document.getElementById("view-select");
const sweepControl = document.getElementById("sweep-control");
const sweepSelect = document.getElementById("sweep-select");
const sweepInfo = document.getElementById("sweep-info");
const frameSelect = document.getElementById("frame-select");
const colorControl = document.getElementById("color-control");
const colorSelect = document.getElementById("color-select");
const colorInfo = document.getElementById("color-info");
const featureInfo = document.getElementById("feature-info");
const similarityLegend = document.getElementById("similarity-legend");
const selectedPointMarker = document.getElementById("selected-point-marker");
const pointSize = document.getElementById("point-size");
const fitButton = document.getElementById("fit-view");
const showMasked = document.getElementById("show-masked");
const rgbDropControl = document.getElementById("rgb-drop-control");
const showRGBDropped = document.getElementById("show-rgb-dropped");
const rgbDropoutInfo = document.getElementById("rgb-dropout-info");
const viewport = document.getElementById("viewport");
const status = document.getElementById("status");
const canvas = document.getElementById("point-cloud");

let renderer;
let camera;
let controls;
let scene;
let cloud;
let views;
let heightMin;
let heightMax;
let preferredColorMode = "height";
let featureRequest;
let selectedPoint = null;
let pointerStart;
let whiteBackground = false;
let activeSweeps = null;
let sweepRequest;
let currentPayload;

const clickTolerance = 5;

function fail(error) {
  status.hidden = false;
  status.dataset.state = "error";
  status.textContent = error.message || String(error);
  document.body.dataset.ready = "false";
}

function render() {
  renderer.render(scene, camera);
  selectedPointMarker.hidden = true;
  if (selectedPoint === null || colorSelect.value !== "similarity") return;
  const position = cloud.geometry.getAttribute("position");
  const projected = new THREE.Vector3().fromBufferAttribute(position, selectedPoint).project(camera);
  if (Math.max(Math.abs(projected.x), Math.abs(projected.y), Math.abs(projected.z)) > 1) return;
  selectedPointMarker.style.left = `${(projected.x + 1) * 50}%`;
  selectedPointMarker.style.top = `${(1 - projected.y) * 50}%`;
  selectedPointMarker.hidden = false;
}

function resize() {
  const width = viewport.clientWidth;
  const height = viewport.clientHeight;
  if (width === 0 || height === 0) return;
  renderer.setSize(width, height, false);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  render();
}

function fitView() {
  if (!cloud) return;
  const sphere = cloud.geometry.boundingSphere;
  const radius = Math.max(sphere.radius, 0.5);
  const verticalFov = THREE.MathUtils.degToRad(camera.fov);
  const horizontalFov = 2 * Math.atan(Math.tan(verticalFov / 2) * camera.aspect);
  const distance = radius / Math.sin(Math.min(verticalFov, horizontalFov) / 2) * 1.12;
  const direction = camera.position.clone().sub(controls.target).normalize();
  if (direction.lengthSq() === 0) direction.set(1, -1, 0.8).normalize();
  controls.target.copy(sphere.center);
  camera.position.copy(sphere.center).addScaledVector(direction, distance);
  camera.near = Math.max(distance / 10000, 0.01);
  camera.far = Math.max(distance * 100, 1000);
  camera.updateProjectionMatrix();
  controls.update();
  render();
}

function selectFrame({ fit = false } = {}) {
  const view = views[Number(viewSelect.value)];
  const positions = view[frameSelect.value];
  if (!Array.isArray(positions) || positions.length === 0 || view.origin_coord.length !== positions.length) {
    throw new Error(`View "${view.name}" has no valid point coordinates.`);
  }
  let positionAttribute = cloud.geometry.getAttribute("position");
  if (!positionAttribute) {
    positionAttribute = new THREE.BufferAttribute(new Float32Array(positions.length * 3), 3);
    cloud.geometry.setAttribute("position", positionAttribute);
  }
  for (let i = 0; i < positions.length; i++) positionAttribute.array.set(positions[i], i * 3);
  positionAttribute.needsUpdate = true;
  cloud.geometry.computeBoundingSphere();

  const countUnit = view.grid_size != null ? "occupied voxels (one point each)" : "points";
  document.getElementById("view-info").textContent = `${view.name} · ${positions.length.toLocaleString()} ${countUnit} · ${frameSelect.options[frameSelect.selectedIndex].text}`;
  canvas.dataset.pointCount = String(positions.length);
  canvas.dataset.view = view.name;
  canvas.dataset.frame = frameSelect.value;
  if (fit) fitView();
  else render();
}

function selectView({ fit = false } = {}) {
  const view = views[Number(viewSelect.value)];
  const count = view.origin_coord.length;
  const hasMask = Array.isArray(view.mask);
  if (hasMask && view.mask.length !== count) {
    throw new Error(`View "${view.name}" has a mask that does not match its points.`);
  }
  if (Array.isArray(view.color_dropped) && view.color_dropped.length !== count) {
    throw new Error(`View "${view.name}" has RGB dropout flags that do not match its points.`);
  }
  if (cloud) {
    scene.remove(cloud);
    cloud.geometry.dispose();
    cloud.material.dispose();
  }
  selectedPoint = null;
  pointerStart = null;
  for (const option of colorSelect.options) {
    option.disabled = !colorModeAvailable(view, option.value);
  }
  colorSelect.disabled = !view.features && !hasCameraColors(view);
  colorSelect.value = colorModeAvailable(view, preferredColorMode)
    ? preferredColorMode : "height";
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(count * 3), 3));
  cloud = new THREE.Points(geometry, new THREE.PointsMaterial({
    size: Number(pointSize.value),
    sizeAttenuation: false,
    vertexColors: true,
  }));
  scene.add(cloud);
  selectFrame({ fit });
  updateColorMode();
}

function hasCameraColors(view) {
  return Array.isArray(view.color) && view.color.length === view.count
    && Array.isArray(view.color_valid) && view.color_valid.length === view.count;
}

function colorModeAvailable(view, mode) {
  if (mode === "height") return true;
  if (mode === "rgb") return hasCameraColors(view);
  return (mode === "pca" || mode === "similarity") && Boolean(view.features);
}

function paintPointColors(view, highlightMask, colorPoint) {
  const colors = cloud.geometry.getAttribute("color");
  const color = new THREE.Color();
  const maskColor = highlightMask ? new THREE.Color(whiteBackground ? 0x777777 : 0xff4d9b) : null;
  for (let i = 0; i < colors.count; i++) {
    const selected = maskColor && view.mask[i] ? maskColor : colorPoint(color, i);
    selected.toArray(colors.array, i * 3);
  }
  colors.needsUpdate = true;
}

function paintCameraColors(view, highlightMask) {
  paintPointColors(view, highlightMask, (color, i) => {
    if (showRGBDropped.checked && view.color_dropped?.[i]) return color.setHex(0x00e5ff);
    const [r, g, b] = view.color[i];
    return color.setRGB(r, g, b, THREE.SRGBColorSpace);
  });
  const validCount = view.color_valid.filter(Boolean).length;
  const droppedCount = view.color_dropped?.filter(Boolean).length || 0;
  const observedDroppedCount = view.color_dropped?.filter((dropped, index) => dropped && view.color_valid[index]).length || 0;
  const visibleColorCount = validCount - observedDroppedCount;
  const dropoutInfo = Array.isArray(view.color_dropped)
    ? ` · ${droppedCount.toLocaleString()} selected for RGB dropout (${observedDroppedCount.toLocaleString()} had camera color) · ${visibleColorCount.toLocaleString()} retain observed RGB`
    : "";
  const highlightInfo = showRGBDropped.checked && droppedCount
    ? " Cyan highlights dropout selections for inspection only; the model receives black RGB."
    : " Unobserved and deliberately dropped colors remain black.";
  colorInfo.textContent = `Color: camera RGB · ${validCount.toLocaleString()} / ${view.count.toLocaleString()} originally observed · ${(view.count - validCount).toLocaleString()} unobserved${dropoutInfo}.${highlightInfo}`;
  canvas.dataset.rgbDroppedCount = String(droppedCount);
}

function paintHeightColors(view, highlightMask) {
  const heightRange = Math.max(heightMax - heightMin, 1e-6);
  paintPointColors(view, highlightMask, (color, i) => {
    // A point keeps its original-height color across augmentations and crops.
    const t = THREE.MathUtils.clamp((view.origin_coord[i][2] - heightMin) / heightRange, 0, 1);
    return color.setHSL((1 - t) * 0.66, 0.85, 0.57);
  });
  colorInfo.textContent = `Color: original height, blue (${heightMin.toFixed(1)} m) → red (${heightMax.toFixed(1)} m), shared by every view. Axes: X red, Y green, Z blue.`;
}

function updateMaskInfo(view, hasMask, highlightMask) {
  const maskedCount = hasMask ? view.mask.filter(Boolean).length : 0;
  const count = view.origin_coord.length;
  const scheduleInfo = view.mask_step != null && view.mask_total_steps != null
    ? ` · training step ${view.mask_step.toLocaleString()} / ${view.mask_total_steps.toLocaleString()}`
    : "";
  const highlightInfo = highlightMask
    ? ` ${whiteBackground ? "Gray" : "Pink"} marks features replaced by a learned token in the model.`
    : "";
  document.getElementById("mask-info").textContent = hasMask
    ? `${maskedCount.toLocaleString()} / ${count.toLocaleString()} points selected for feature masking (${(100 * maskedCount / count).toFixed(1)}%) · patch width ${view.mask_size} m · requested occupied-patch ratio ${(100 * view.mask_ratio).toFixed(1)}%${scheduleInfo}. All points retained.${highlightInfo}`
    : "";
  canvas.dataset.maskedCount = String(maskedCount);
}

async function updateColorMode() {
  featureRequest?.abort();
  featureRequest = null;
  const view = views[Number(viewSelect.value)];
  const mode = colorSelect.value;
  const hasMask = Array.isArray(view.mask);
  const heightMode = mode === "height";
  const similarityMode = mode === "similarity";
  const canHighlightMask = hasMask && (heightMode || whiteBackground);
  const highlightMask = canHighlightMask && showMasked.checked;

  canvas.dataset.colorMode = mode;
  showMasked.disabled = !canHighlightMask;
  showRGBDropped.disabled = mode !== "rgb" || !view.color_dropped?.some(Boolean);
  updateMaskInfo(view, hasMask, highlightMask);
  similarityLegend.hidden = true;
  featureInfo.dataset.state = "";
  featureInfo.textContent = views.some((candidate) => candidate.features) && !view.features
    ? "Feature colors are available for voxel-sampled views."
    : "";
  if (mode === "rgb") {
    featureInfo.textContent = "";
    paintCameraColors(view, highlightMask);
    render();
    return;
  }
  paintHeightColors(view, highlightMask);
  render();
  if (heightMode) return;
  if (similarityMode && selectedPoint === null) {
    featureInfo.textContent = "Click a point to compare its backbone feature with the other voxels.";
    return;
  }

  const request = new AbortController();
  featureRequest = request;
  const query = new URLSearchParams({ view: viewSelect.value });
  if (activeSweeps !== null) query.set("sweeps", String(activeSweeps));
  const pointLabel = similarityMode ? `Point ${(selectedPoint + 1).toLocaleString()}` : "";
  if (similarityMode) query.set("point", String(selectedPoint));
  featureInfo.textContent = similarityMode
    ? `${pointLabel} selected. Computing feature similarity…`
    : "Computing backbone features and PCA colors…";
  try {
    const response = await fetch(`/api/features?${query}`, { signal: request.signal });
    const result = await response.json();
    if (request !== featureRequest) return;
    if (!response.ok) throw new Error(result.error || `HTTP ${response.status}`);
    const colors = cloud.geometry.getAttribute("color");
    if (!Array.isArray(result.colors) || result.colors.length !== colors.count) {
      throw new Error("Feature colors do not match the displayed points.");
    }
    paintPointColors(view, highlightMask, (color, i) => {
      const [r, g, b] = result.colors[i];
      return color.setRGB(r, g, b, THREE.SRGBColorSpace);
    });
    const pcaStyle = result.style === "utonia" ? "Utonia outdoor" : "Sonata";
    colorInfo.textContent = similarityMode
      ? "Color: cosine similarity to the selected voxel."
      : `Color: ${pcaStyle} PCA projection of ${result.channels.toLocaleString()}-channel backbone features into RGB.`;
    featureInfo.textContent = similarityMode ? `${pointLabel} selected. Click another point to compare.` : "";
    similarityLegend.hidden = !similarityMode;
    render();
  } catch (error) {
    if (request !== featureRequest) return;
    featureInfo.dataset.state = "error";
    featureInfo.textContent = `Could not load feature colors. ${error.message}`;
  } finally {
    if (request === featureRequest) featureRequest = null;
  }
}

function pickPoint(clientX, clientY) {
  const bounds = canvas.getBoundingClientRect();
  const x = clientX - bounds.left;
  const y = clientY - bounds.top;
  if (x < 0 || x > bounds.width || y < 0 || y > bounds.height) return null;

  const positions = cloud.geometry.getAttribute("position");
  const projection = new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
  const projected = new THREE.Vector3();
  const pointRadius = cloud.material.size / 2;
  let visiblePoint = null;
  let visibleDepth = Infinity;
  let nearbyPoint = null;
  let nearbyDistance = 6 ** 2;
  for (let i = 0; i < positions.count; i++) {
    projected.fromBufferAttribute(positions, i).applyMatrix4(projection);
    if (Math.max(Math.abs(projected.x), Math.abs(projected.y), Math.abs(projected.z)) > 1) continue;
    const dx = Math.abs((projected.x + 1) * bounds.width / 2 - x);
    const dy = Math.abs((1 - projected.y) * bounds.height / 2 - y);
    if (dx <= pointRadius && dy <= pointRadius && projected.z <= visibleDepth) {
      visiblePoint = i;
      visibleDepth = projected.z;
    }
    const distance = dx * dx + dy * dy;
    if (distance < nearbyDistance) {
      nearbyPoint = i;
      nearbyDistance = distance;
    }
  }
  return visiblePoint ?? nearbyPoint;
}

function updateSweepInfo(payload) {
  sweepInfo.dataset.state = "";
  const meta = payload.meta || {};
  if (activeSweeps === null) {
    sweepInfo.textContent = "";
    return;
  }
  const requested = Number(meta.sweeps_requested ?? activeSweeps);
  const used = Number(meta.sweeps_used ?? requested);
  const sources = Array.isArray(meta.source_sweeps) ? meta.source_sweeps : [];
  const times = sources.map((source) => Number(source.timestamp_us)).filter(Number.isFinite);
  const ages = Array.isArray(meta.sweep_ages_s)
    ? meta.sweep_ages_s.map(Number).filter(Number.isFinite) : [];
  const span = times.length > 1 ? (Math.max(...times) - Math.min(...times)) / 1000
    : ages.length > 1 ? (Math.max(...ages) - Math.min(...ages)) * 1000 : 0;
  const count = used === 1 ? "1 sweep" : `${used} sweeps`;
  const period = times.length > 1 || ages.length > 1
    ? ` · ${span.toFixed(1)} ms between sweep references` : "";
  const shortage = used < requested
    ? ` · requested ${requested}; ${meta.sweep_warning || meta.sweeps_note || "fewer previous sweeps are available in this scene"}`
    : "";
  const referenceFrame = meta.coordinate_frame === "ego" ? "current ego frame" : "current LiDAR frame";
  sweepInfo.textContent = `${count}${period} · aligned to the ${referenceFrame}${shortage}.`;
  canvas.dataset.sweeps = String(activeSweeps);
  canvas.dataset.sweepsUsed = String(used);
}

function updatePayloadInfo(payload, { initial = false } = {}) {
  const meta = payload.meta || {};
  colorControl.hidden = !meta.backbone && !views.some((view) => view.features || hasCameraColors(view));
  rgbDropControl.hidden = !views.some((view) => Array.isArray(view.color_dropped));
  rgbDropoutInfo.textContent = "";
  if (meta.rgb_dropout) {
    if (initial) preferredColorMode = "rgb";
    const draw = meta.rgb_dropout;
    const whole = draw.whole_cloud_applied ? "applied" : "skipped";
    const partial = draw.point_dropout_applied ? "applied" : "skipped";
    const wholeChance = draw.whole_cloud_probability != null
      ? ` (${(100 * draw.whole_cloud_probability).toFixed(1)}% chance)` : "";
    const partialChance = draw.point_dropout_probability != null
      ? ` (${(100 * draw.point_dropout_probability).toFixed(1)}% chance)` : "";
    const ratio = draw.point_drop_ratio != null ? ` (${(100 * draw.point_drop_ratio).toFixed(1)}% requested)` : "";
    const selected = draw.selected_points != null && draw.input_points != null
      ? ` · ${draw.selected_points.toLocaleString()} / ${draw.input_points.toLocaleString()} crop-input points selected`
      : "";
    rgbDropoutInfo.textContent = `RGB augmentation draw: whole cloud ${whole}${wholeChance} · partial ${partial}${partialChance}${ratio}${selected}. Compare the shared keyframes before/after RGB dropout. Original raw colors are unchanged.`;
  }
  const details = [meta.coordinate_frame, meta.version, meta.grid_size != null ? `voxel ${meta.grid_size} m` : null, meta.seed != null ? `seed ${meta.seed}` : null, meta.backbone ? `backbone ${meta.backbone}` : null].filter(Boolean);
  document.getElementById("sample-info").textContent = `Sample: ${meta.sample_token || "unknown"}${details.length ? " · " + details.join(" · ") : ""}`;
  updateSweepInfo(payload);
}

function applyPayload(payload, { initial = false } = {}) {
  const nextViews = payload.views;
  if (!Array.isArray(nextViews) || nextViews.length === 0) throw new Error("The server returned no point cloud views.");
  const previousIndex = Number(viewSelect.value);
  const previous = views?.[previousIndex];
  const previousOrdinal = previous
    ? views.slice(0, previousIndex).filter((view) => view.kind === previous.kind).length : 0;
  const matching = previous
    ? nextViews.filter((view) => view.kind === previous.kind)[previousOrdinal] : null;
  const comparison = matching || nextViews.find((view) => view.kind === "shared") || nextViews[0];
  views = nextViews;
  currentPayload = payload;
  if (activeSweeps !== null) activeSweeps = Number(payload.sweeps ?? payload.meta?.sweeps_requested ?? activeSweeps);
  if (initial) {
    const original = views.find((view) => view.kind === "original") || views[0];
    heightMin = Infinity;
    heightMax = -Infinity;
    for (const position of original.origin_coord) {
      heightMin = Math.min(heightMin, position[2]);
      heightMax = Math.max(heightMax, position[2]);
    }
  }
  viewSelect.replaceChildren();
  views.forEach((view, index) => {
    const option = document.createElement("option");
    option.value = String(index);
    option.textContent = `${view.name} (${view.count.toLocaleString()})`;
    viewSelect.appendChild(option);
  });
  viewSelect.value = String(views.indexOf(comparison));
  if (activeSweeps !== null) sweepSelect.value = String(activeSweeps);
  updatePayloadInfo(payload, { initial });
  selectView({ fit: initial });
}

async function switchSweeps() {
  const requested = Number(sweepSelect.value);
  sweepRequest?.abort();
  sweepRequest = null;
  if (requested === activeSweeps) {
    updateSweepInfo(currentPayload);
    updateColorMode();
    return;
  }
  featureRequest?.abort();
  featureRequest = null;
  selectedPoint = null;
  pointerStart = null;
  selectedPointMarker.hidden = true;
  const request = new AbortController();
  sweepRequest = request;
  sweepInfo.dataset.state = "loading";
  sweepInfo.textContent = `Loading ${requested === 1 ? "the current sweep" : "the current sweep and up to three previous sweeps"}… The first load may take longer while metadata and RGB are prepared.`;
  try {
    const response = await fetch(`/api/views?sweeps=${requested}`, { signal: request.signal });
    const payload = await response.json();
    if (request !== sweepRequest) return;
    if (!response.ok) throw new Error(payload.error || `HTTP ${response.status}`);
    applyPayload(payload);
  } catch (error) {
    if (request !== sweepRequest) return;
    sweepSelect.value = String(activeSweeps);
    sweepInfo.dataset.state = "error";
    sweepInfo.textContent = `Could not load sweeps. ${error.message} The previous view remains available.`;
    updateColorMode();
  } finally {
    if (request === sweepRequest) sweepRequest = null;
  }
}

async function main() {
  const response = await fetch("/api/views");
  if (!response.ok) throw new Error(`Could not load views: HTTP ${response.status}. Check the terminal running the viewer.`);
  const payload = await response.json();
  whiteBackground = payload.white_background === true;
  if (whiteBackground) viewport.dataset.background = "white";
  const sweepOptions = Array.isArray(payload.sweep_options) ? payload.sweep_options : [];
  if (sweepOptions.length) {
    activeSweeps = Number(payload.sweeps ?? payload.meta?.sweeps_requested ?? 1);
    for (const entry of sweepOptions) {
      const option = document.createElement("option");
      option.value = String(entry.value);
      option.textContent = entry.label;
      sweepSelect.appendChild(option);
    }
    sweepControl.hidden = false;
    sweepSelect.disabled = false;
    sweepSelect.addEventListener("change", switchSweeps);
  }
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  } catch {
    throw new Error("WebGL is unavailable. Enable browser hardware acceleration or use a browser with WebGL 2 support.");
  }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(whiteBackground ? 0xffffff : 0x10151c);
  scene = new THREE.Scene();
  scene.add(new THREE.AxesHelper(2));
  camera = new THREE.PerspectiveCamera(50, 1, 0.01, 10000);
  camera.up.set(0, 0, 1);
  camera.position.set(1, -1, 0.8);
  controls = new OrbitControls(camera, canvas);
  controls.addEventListener("change", render);
  canvas.addEventListener("pointerdown", (event) => {
    pointerStart = event.isPrimary && event.button === 0 && colorSelect.value === "similarity"
      ? { id: event.pointerId, x: event.clientX, y: event.clientY }
      : null;
  });
  canvas.addEventListener("pointermove", (event) => {
    if (pointerStart?.id === event.pointerId && Math.hypot(event.clientX - pointerStart.x, event.clientY - pointerStart.y) > clickTolerance) {
      pointerStart = null;
    }
  });
  canvas.addEventListener("pointerup", (event) => {
    if (pointerStart?.id !== event.pointerId) return;
    const distance = Math.hypot(event.clientX - pointerStart.x, event.clientY - pointerStart.y);
    pointerStart = null;
    if (distance > clickTolerance || colorSelect.value !== "similarity") return;
    const point = pickPoint(event.clientX, event.clientY);
    if (point === null) return;
    selectedPoint = point;
    updateColorMode();
  });
  canvas.addEventListener("pointercancel", () => { pointerStart = null; });
  canvas.addEventListener("webglcontextlost", (event) => {
    event.preventDefault();
    fail(new Error("The browser lost its WebGL context. Reload this page to restart the viewer."));
  });

  frameSelect.value = "origin_coord";
  viewSelect.addEventListener("change", () => {
    try { selectView(); } catch (error) { fail(error); }
  });
  frameSelect.addEventListener("change", () => {
    try { selectFrame({ fit: true }); } catch (error) { fail(error); }
  });
  pointSize.addEventListener("input", () => {
    document.getElementById("point-size-value").textContent = `${pointSize.value} px`;
    if (cloud) {
      cloud.material.size = Number(pointSize.value);
      render();
    }
  });
  showMasked.addEventListener("change", updateColorMode);
  showRGBDropped.addEventListener("change", updateColorMode);
  colorSelect.addEventListener("change", () => {
    preferredColorMode = colorSelect.value;
    updateColorMode();
  });
  fitButton.addEventListener("click", fitView);
  resize();
  applyPayload(payload, { initial: true });
  new ResizeObserver(resize).observe(viewport);
  viewSelect.disabled = false;
  frameSelect.disabled = false;
  fitButton.disabled = false;
  status.hidden = true;
  status.dataset.state = "ready";
  document.body.dataset.ready = "true";
}

main().catch(fail);
