// One display contract. Source-specific storage IDs remain in their own context.
export function resultContext(payload, source = "user") {
  if (!payload) return null;
  if (source === "research") {
    return {
      source, contextId: payload.sample_id,
      point: { lat: payload.lat, lon: payload.lon },
      aoi: { geometry: payload.geometry?.viewer_aoi, bbox: payload.geometry?.viewer_aoi_bbox },
      events: payload.events || [], result: payload,
    };
  }
  return {
    source, contextId: payload.context_id, point: payload.point, aoi: payload.aoi,
    events: payload.events || [], status: payload.status, result: payload.result,
    createdAt: payload.created_at,
  };
}
