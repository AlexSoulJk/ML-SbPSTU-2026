/* Shared Leaflet base used by the user workspace and the research viewer. */
window.forestMapShell = {
  create(elementId, { center = [56.02, 50.33], zoom = 10 } = {}) {
    const map = L.map(elementId, { zoomControl: true }).setView(center, zoom);
    for (const [name, zIndex] of Object.entries({
      rasterPane: 300, aoiPane: 430, boundaryPane: 500, centerlinePane: 510, segmentPane: 520,
    })) {
      map.createPane(name);
      map.getPane(name).style.zIndex = zIndex;
    }
    const osm = L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19, attribution: "&copy; OpenStreetMap",
    });
    const baseLayers = { osm, blank: L.layerGroup() };
    osm.addTo(map);
    return { map, baseLayers };
  },
  setBaseLayer(shell, key) {
    if (!shell.baseLayers[key]) return;
    for (const [name, layer] of Object.entries(shell.baseLayers)) {
      if (name === key && !shell.map.hasLayer(layer)) layer.addTo(shell.map);
      if (name !== key && shell.map.hasLayer(layer)) shell.map.removeLayer(layer);
    }
  },
};
