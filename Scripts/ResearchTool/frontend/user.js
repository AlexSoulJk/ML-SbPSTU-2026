import { resultContext } from "./result_context.js?v=user-u1";

const $ = (id) => document.getElementById(id);
const shell = window.forestMapShell.create("userMap", { center: [55.7, 42], zoom: 6 });
const state = { context: null, readiness: null, selectionLayer: null, sequence: 0, busy: false };

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options, headers: { "Content-Type": "application/json", ...options.headers },
  });
  const payload = await response.json();
  if (!response.ok) throw new Error(typeof payload.detail === "string"
    ? payload.detail : "Не удалось обработать запрос. Проверьте выбранные координаты.");
  return payload;
}

function showError(error) {
  $("userError").textContent = error.message || "Не удалось получить данные";
  $("userError").hidden = false;
}

function readinessIcon(status) {
  const button = $("readinessToggle");
  button.dataset.status = status;
  const label = status === "ready" ? "Ресурсы доступны"
    : status === "blocked" ? "Анализ недоступен: проверить готовность" : "Проверяем готовность";
  button.title = label;
  button.setAttribute("aria-label", label);
  // SVG icons need the attribute; HTMLElement.hidden does not reflect on SVG.
  $("readinessReadyIcon").toggleAttribute("hidden", status !== "ready");
  $("readinessBlockedIcon").toggleAttribute("hidden", status !== "blocked");
  $("readinessPendingIcon").toggleAttribute("hidden", status !== "pending");
}

function updateAnalyzeButton() {
  const readiness = state.readiness;
  $("analyzeButton").disabled = state.busy || !state.context || !readiness?.analysis_enabled
    || !readiness.resource_files_available || readiness.coverage_available !== true;
}

function readinessFailure(message) {
  state.context = null;
  state.busy = false;
  readinessIcon("blocked");
  updateAnalyzeButton();
  const row = document.createElement("li");
  const dot = document.createElement("span");
  dot.className = "userResourceDot";
  dot.setAttribute("aria-hidden", "true");
  row.append(dot, document.createTextNode(message));
  $("resourceChecks").replaceChildren(row);
}

function resources(payload) {
  state.readiness = payload;
  const checks = [...payload.checks];
  if (payload.coverage_available !== null) checks.push({
    key: "coverage", label: "Данные для выбранного региона", available: payload.coverage_available,
  });
  $("resourceChecks").replaceChildren(...checks.map((check) => {
    const row = document.createElement("li");
    const dot = document.createElement("span");
    dot.className = `userResourceDot${check.available ? " available" : ""}`;
    dot.setAttribute("aria-hidden", "true");
    row.append(dot, document.createTextNode(`${check.label}: ${check.available ? "доступно" : "не подготовлено"}`));
    return row;
  }));
  readinessIcon(checks.every((check) => check.available) ? "ready" : "blocked");
  updateAnalyzeButton();
}

function display(payload, fit = false) {
  const context = resultContext(payload.context);
  state.context = context;
  state.busy = false;
  if (state.selectionLayer) shell.map.removeLayer(state.selectionLayer);
  state.selectionLayer = L.layerGroup([
    L.geoJSON(context.aoi.geometry, {
      pane: "aoiPane", interactive: false,
      style: { color: "#25635a", weight: 2, fillColor: "#65a591", fillOpacity: 0.12 },
    }),
    L.circleMarker([context.point.lat, context.point.lon], {
      radius: 7, color: "white", weight: 2, fillColor: "#25635a", fillOpacity: 1, interactive: false,
    }),
  ]).addTo(shell.map);
  $("pointCoordinates").textContent = `${context.point.lat.toFixed(6)}, ${context.point.lon.toFixed(6)}`;
  $("selectionStatus").textContent = payload.resources.coverage_available === false
    ? "Для этого региона пока нет данных."
    : !payload.resources.resource_files_available ? "Для анализа недоступны необходимые ресурсы."
      : payload.selection_saved ? "Участок сохранён." : "Участок выбран.";
  $("userError").hidden = true;
  if (payload.resources.message) showError({ message: payload.resources.message });
  resources(payload.resources);
  setPanel("pointPanel", true);
  if (fit) {
    const [west, south, east, north] = context.aoi.bbox;
    shell.map.fitBounds([[south, west], [north, east]], { paddingBottomRight: [360, 30], maxZoom: 15 });
  }
}

function setPanel(id, open) {
  $(id).hidden = !open;
  if (id === "layersPanel") {
    $("layersToggle").hidden = open;
    $("layersToggle").setAttribute("aria-expanded", String(open));
    if (open) {
      $("pointPanel").hidden = true;
      $("infoToggle").setAttribute("aria-expanded", "false");
    }
  }
  if (id === "pointPanel") {
    $("infoToggle").setAttribute("aria-expanded", String(open));
    if (open) setPanel("layersPanel", false);
  }
  if (id === "historyPanel") $("historyToggle").setAttribute("aria-expanded", String(open));
  if (id === "readinessPanel") {
    $("readinessToggle").setAttribute("aria-expanded", String(open));
    if (open) setPanel("historyPanel", false);
  }
  if (id === "historyPanel" && open) setPanel("readinessPanel", false);
}

async function history() {
  const payload = await api("/api/user/history");
  $("historyItems").replaceChildren();
  for (const item of payload.items) {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.analysisId = item.context_id;
    button.textContent = `${item.point.lat.toFixed(5)}, ${item.point.lon.toFixed(5)}`;
    const date = document.createElement("small");
    date.textContent = `${new Date(item.created_at).toLocaleString("ru-RU")} · Выбран участок`;
    button.append(date);
    button.addEventListener("click", async () => {
      const sequence = ++state.sequence;
      state.busy = true;
      updateAnalyzeButton();
      readinessIcon("pending");
      try {
        const result = await api(`/api/user/analyses/${encodeURIComponent(item.context_id)}`);
        if (sequence === state.sequence) display(result, true);
      } catch (error) {
        if (sequence === state.sequence) {
          readinessFailure("Не удалось проверить выбранный участок.");
          showError(error);
        }
      }
    });
    $("historyItems").append(button);
  }
  if (!payload.items.length) $("historyItems").textContent = "Выбранных участков пока нет.";
}

shell.map.on("click", async ({ latlng }) => {
  const sequence = ++state.sequence;
  state.busy = true;
  state.context = null;
  updateAnalyzeButton();
  readinessIcon("pending");
  $("userError").hidden = true;
  $("selectionStatus").textContent = "Проверяем выбранный участок…";
  try {
    const payload = await api("/api/user/points", {
      method: "POST", body: JSON.stringify({ lat: latlng.lat, lon: latlng.wrap().lng }),
    });
    if (sequence !== state.sequence) return;
    display(payload);
    if (payload.selection_saved) {
      try { await history(); }
      catch (error) { if (sequence === state.sequence) showError(error); }
    }
  } catch (error) {
    if (sequence !== state.sequence) return;
    readinessFailure("Не удалось проверить выбранный участок.");
    $("selectionStatus").textContent = "Не удалось выбрать участок. Попробуйте другую точку.";
    showError(error);
  }
});

$("layersToggle").addEventListener("click", () => setPanel("layersPanel", true));
$("layersClose").addEventListener("click", () => setPanel("layersPanel", false));
$("infoToggle").addEventListener("click", () => setPanel("pointPanel", $("pointPanel").hidden));
$("infoClose").addEventListener("click", () => setPanel("pointPanel", false));
$("historyToggle").addEventListener("click", () => setPanel("historyPanel", $("historyPanel").hidden));
$("historyClose").addEventListener("click", () => setPanel("historyPanel", false));
$("readinessToggle").addEventListener("click", () => setPanel("readinessPanel", $("readinessPanel").hidden));
$("readinessClose").addEventListener("click", () => setPanel("readinessPanel", false));
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") setPanel("readinessPanel", false);
});
document.querySelectorAll("input[name='userBase']").forEach((input) => {
  input.addEventListener("change", () => window.forestMapShell.setBaseLayer(shell, input.value));
});

try {
  const [runtime, readiness] = await Promise.all([api("/api/runtime"), api("/api/user/resources")]);
  $("researchLink").hidden = !runtime.research_enabled;
  // A late startup response must not replace the readiness of a selected point.
  if (state.sequence === 0) resources(readiness);
  await history();
} catch (error) {
  if (state.sequence === 0) {
    readinessFailure("Не удалось проверить готовность сервера.");
    showError(error);
  }
}

// Useful for map resize and the following stages; contains no research state.
window.userWorkspace = { shell, state };
