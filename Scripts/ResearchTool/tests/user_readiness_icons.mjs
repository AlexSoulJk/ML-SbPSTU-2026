import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import vm from "node:vm";

// SVGElement has no HTMLElement.hidden reflection. Changing a JS property alone
// must not hide the spinner or reveal the initially hidden result icons.
class Element {
  constructor(hidden = false) {
    this.attributes = new Set(hidden ? ["hidden"] : []);
    this.dataset = {};
    this.children = [];
  }
  setAttribute(name) { this.attributes.add(name); }
  toggleAttribute(name, force) {
    if (force) this.attributes.add(name);
    else this.attributes.delete(name);
  }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  addEventListener() {}
}

const source = await readFile(new URL("../frontend/user.js", import.meta.url), "utf8");
const contextSource = await readFile(new URL("../frontend/result_context.js", import.meta.url), "utf8");

for (const scenario of ["ready", "blocked", "error"]) {
  const elements = new Map();
  const get = (id) => {
    if (!elements.has(id)) elements.set(id, new Element(
      id === "readinessReadyIcon" || id === "readinessBlockedIcon",
    ));
    return elements.get(id);
  };
  let finishResources;
  const response = (payload) => ({ ok: true, json: async () => payload });
  const sandbox = vm.createContext({
    document: {
      getElementById: get,
      createElement: () => new Element(),
      createTextNode: (text) => text,
      querySelectorAll: () => [],
      addEventListener() {},
    },
    window: { forestMapShell: { create: () => ({ map: { on() {} } }) } },
    fetch: async (path) => {
      if (path === "/api/runtime") return response({ research_enabled: false });
      if (path === "/api/user/history") return response({ items: [] });
      return new Promise((resolve, reject) => {
        finishResources = () => scenario === "error" ? reject(new Error("offline")) : resolve(response({
          checks: [{ label: "Resources", available: scenario === "ready" }],
          resource_files_available: scenario === "ready",
          coverage_available: null,
          analysis_enabled: false,
        }));
      });
    },
  });
  const module = new vm.SourceTextModule(source, { context: sandbox });
  await module.link(() => new vm.SourceTextModule(contextSource, { context: sandbox }));
  const evaluation = module.evaluate();
  assert.equal(typeof finishResources, "function");
  finishResources();
  await evaluation;
  assert.equal(get("readinessToggle").dataset.status, scenario === "ready" ? "ready" : "blocked");
  assert.equal(get("readinessPendingIcon").attributes.has("hidden"), true, scenario);
  assert.equal(get("readinessReadyIcon").attributes.has("hidden"), scenario !== "ready", scenario);
  assert.equal(get("readinessBlockedIcon").attributes.has("hidden"), scenario === "ready", scenario);
}
console.log("Readiness icon transitions: ready, blocked, network error PASS");
