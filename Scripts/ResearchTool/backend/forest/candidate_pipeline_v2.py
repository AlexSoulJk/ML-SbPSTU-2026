from __future__ import annotations

import hashlib
import html
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import rasterio
from rasterio.features import shapes as raster_shapes
from rasterio.warp import transform_geom
from scipy import ndimage
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .event_review_service import event_review_payload
from .hansen_service import mask_tif_path
from .models import (
    CandidatePreparationRun,
    EventEligibilityAssessment,
    HansenAnalysis,
    HansenCandidate,
    HansenCandidateRun,
    HansenCandidateRunItem,
    HansenMask,
    PreparedEvent,
    PreparedEventLabel,
    PreparedEventMember,
    PreparedEventMergeReview,
    PreparedEventMergeReviewReason,
    PreparedEventMergeReviewRevision,
    PreparedEventReview,
    PreparedEventReviewReason,
    PreparedEventReviewRevision,
    Sample,
    SampleEvent,
)
from .storage_paths import resolve_storage_path, to_storage_path


PIPELINE_NAME = "CandidatePipeline"
PIPELINE_VERSION = "v2"
ALGORITHM_VERSION = "graph_rule_v2.0"
GEOMETRY_MASK_PREFERENCE = ("aoi_all_loss", "all_loss")
MODEL_MATRIX = {
    "REMOTECLIP_LOGREG": ("legacy_v1", "v2"),
    "XGBOOST": ("legacy_v1", "v2"),
}


@dataclass(frozen=True)
class CandidatePipelineV2Config:
    pipeline_name: str = PIPELINE_NAME
    pipeline_version: str = PIPELINE_VERSION
    algorithm_version: str = ALGORITHM_VERSION
    dominant_tie_breaker: str = "EARLIEST_YEAR"
    adjacent_year_distance: int = 1
    tail_relative_area_max: float = 0.50
    touch_dilation_pixels: int = 1
    diagnostic_audit_mode: bool = True
    small_area_ha_max: float = 3.285
    small_pixels_max: int = 84
    small_aoi_share_percent_max: float = 0.821
    small_threshold_version: str = "small_event_v1"
    geometry_mask_preference: tuple[str, ...] = GEOMETRY_MASK_PREFERENCE

    def payload(self) -> dict[str, Any]:
        result = asdict(self)
        result["geometry_mask_preference"] = list(self.geometry_mask_preference)
        return result


DEFAULT_CONFIG = CandidatePipelineV2Config()


def _stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha1(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()


def _sha256(value: Any) -> str:
    return hashlib.sha256(_stable_json(value).encode("utf-8")).hexdigest()


def _json_value(raw: str | None, fallback: Any) -> Any:
    try:
        value = json.loads(raw or "")
    except (json.JSONDecodeError, TypeError):
        return fallback
    return value


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _event_snapshot(event: SampleEvent) -> dict[str, Any]:
    return {
        "event_id": event.event_id,
        "sample_id": event.sample_id,
        "event_year": int(event.event_year),
        "source": event.source,
        "source_analysis_id": event.source_analysis_id,
        "loss_area_ha": event.loss_area_ha,
        "loss_share": event.loss_share,
        "is_dominant": bool(event.is_dominant),
        "metadata": _json_value(event.metadata_json, {}),
    }


def _candidate_sample_ids(db: Session, source_candidate_run_id: str) -> list[str]:
    run = db.get(HansenCandidateRun, source_candidate_run_id)
    if run is None:
        raise ValueError(f"Hansen candidate run not found: {source_candidate_run_id}")
    rows = db.execute(
        select(HansenCandidateRunItem, HansenCandidate)
        .join(
            HansenCandidate,
            HansenCandidate.candidate_id == HansenCandidateRunItem.candidate_id,
        )
        .where(
            HansenCandidateRunItem.run_id == source_candidate_run_id,
            HansenCandidate.created_sample_id.is_not(None),
        )
        .order_by(HansenCandidate.created_sample_id, HansenCandidateRunItem.id)
    ).all()
    return list(
        dict.fromkeys(
            candidate.created_sample_id
            for _, candidate in rows
            if candidate.created_sample_id is not None
        )
    )


def _selected_events(
    db: Session,
    *,
    source_candidate_run_id: str | None,
    sample_ids: Iterable[str] | None,
    limit_samples: int | None,
) -> tuple[str, list[SampleEvent]]:
    explicit_ids = list(dict.fromkeys(str(value) for value in (sample_ids or []) if value))
    if source_candidate_run_id:
        candidate_ids = _candidate_sample_ids(db, source_candidate_run_id)
        if explicit_ids:
            allowed = set(explicit_ids)
            candidate_ids = [sample_id for sample_id in candidate_ids if sample_id in allowed]
        selected_ids = candidate_ids
        source_run_id = source_candidate_run_id
    elif explicit_ids:
        selected_ids = explicit_ids
        source_run_id = f"explicit:{_sha1('|'.join(sorted(explicit_ids)))[:16]}"
    else:
        selected_ids = list(
            db.scalars(
                select(SampleEvent.sample_id)
                .distinct()
                .order_by(SampleEvent.sample_id)
            )
        )
        source_run_id = "all_hansen_events"
    if limit_samples is not None:
        selected_ids = selected_ids[: max(0, int(limit_samples))]
    if not selected_ids:
        return source_run_id, []
    events = list(
        db.scalars(
            select(SampleEvent)
            .where(SampleEvent.sample_id.in_(selected_ids))
            .order_by(SampleEvent.sample_id, SampleEvent.event_year, SampleEvent.event_id)
        )
    )
    return source_run_id, events


def _mask_source(
    db: Session,
    sample_id: str,
    events: list[SampleEvent],
    preference: tuple[str, ...],
) -> tuple[HansenMask | None, HansenAnalysis | None]:
    analysis_ids = list(
        dict.fromkeys(event.source_analysis_id for event in events if event.source_analysis_id)
    )
    masks = list(
        db.scalars(
            select(HansenMask)
            .where(HansenMask.sample_id == sample_id)
            .order_by(HansenMask.created_at.desc(), HansenMask.mask_id.desc())
        )
    )
    preference_rank = {mask_type: index for index, mask_type in enumerate(preference)}
    masks = [mask for mask in masks if mask.mask_type in preference_rank]
    masks.sort(
        key=lambda mask: (
            0 if mask.analysis_id in analysis_ids else 1,
            preference_rank.get(mask.mask_type, len(preference_rank)),
            str(mask.analysis_id),
            str(mask.mask_id),
        )
    )
    for mask in masks:
        path = mask_tif_path(mask)
        if path.exists():
            return mask, db.get(HansenAnalysis, mask.analysis_id)
    return None, None


def _raster_fingerprint(data: np.ndarray, transform: Any, crs: Any) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(data).tobytes())
    digest.update(str(transform).encode("utf-8"))
    digest.update(str(crs).encode("utf-8"))
    return digest.hexdigest()


def _pixel_size_m(transform: Any, crs: Any, latitude: float) -> float:
    if crs is not None and bool(getattr(crs, "is_projected", False)):
        return math.sqrt(abs(float(transform.a) * float(transform.e)))
    metres_x = abs(float(transform.a)) * 111_320.0 * max(0.01, math.cos(math.radians(latitude)))
    metres_y = abs(float(transform.e)) * 110_540.0
    return math.sqrt(max(0.0, metres_x * metres_y))


def _geometry_collection(mask: np.ndarray, transform: Any, crs: Any) -> dict[str, Any] | None:
    if not bool(np.any(mask)):
        return None
    geometries: list[dict[str, Any]] = []
    for geometry, value in raster_shapes(
        mask.astype(np.uint8),
        mask=mask,
        transform=transform,
    ):
        if int(value) != 1:
            continue
        if crs is not None and str(crs).upper() not in {"EPSG:4326", "OGC:CRS84"}:
            geometry = transform_geom(crs, "EPSG:4326", geometry, precision=7)
        geometries.append(geometry)
    if not geometries:
        return None
    if len(geometries) == 1:
        return geometries[0]
    return {"type": "GeometryCollection", "geometries": geometries}


def _centroid(mask: np.ndarray) -> tuple[float, float] | None:
    if not bool(np.any(mask)):
        return None
    row, column = ndimage.center_of_mass(mask)
    return float(row), float(column)


def _pair_features(
    left: dict[str, Any],
    right: dict[str, Any],
    *,
    pixel_size_m: float,
    config: CandidatePipelineV2Config,
) -> dict[str, Any]:
    left_area = float(left.get("loss_area_ha") or 0.0)
    right_area = float(right.get("loss_area_ha") or 0.0)
    left_order = (left_area, -int(left["event_year"]), str(left["event_id"]))
    right_order = (right_area, -int(right["event_year"]), str(right["event_id"]))
    smaller, larger = (left, right) if left_order < right_order else (right, left)
    larger_area = float(larger.get("loss_area_ha") or 0.0)
    relative_area = (
        float(smaller.get("loss_area_ha") or 0.0) / larger_area
        if larger_area > 0
        else None
    )
    smaller_mask = smaller.get("mask")
    larger_mask = larger.get("mask")
    geometry_ready = isinstance(smaller_mask, np.ndarray) and isinstance(larger_mask, np.ndarray)
    touch_1 = None
    touch_2 = None
    minimum_distance_m = None
    centroid_distance_m = None
    if geometry_ready and bool(np.any(smaller_mask)) and bool(np.any(larger_mask)):
        touch_1 = bool(
            np.any(ndimage.binary_dilation(smaller_mask, iterations=1) & larger_mask)
        )
        touch_2 = bool(
            np.any(ndimage.binary_dilation(smaller_mask, iterations=2) & larger_mask)
        )
        distances = ndimage.distance_transform_edt(~larger_mask)
        minimum_distance_m = float(np.min(distances[smaller_mask]) * pixel_size_m)
        smaller_centroid = _centroid(smaller_mask)
        larger_centroid = _centroid(larger_mask)
        if smaller_centroid and larger_centroid:
            centroid_distance_m = float(
                math.dist(smaller_centroid, larger_centroid) * pixel_size_m
            )
    adjacent = abs(int(left["event_year"]) - int(right["event_year"])) == int(
        config.adjacent_year_distance
    )
    merge_edge = bool(
        adjacent
        and relative_area is not None
        and relative_area <= config.tail_relative_area_max
        and touch_1 is True
    )
    reasons = []
    if adjacent:
        reasons.append("ADJACENT_YEAR")
    if relative_area is not None and relative_area <= config.tail_relative_area_max:
        reasons.append("RELATIVE_AREA_AT_MOST_0_50")
    if touch_1 is True:
        reasons.append("TOUCH_AFTER_1PX_DILATION")
    return {
        "left_event_id": left["event_id"],
        "right_event_id": right["event_id"],
        "smaller_event_id": smaller["event_id"],
        "larger_event_id": larger["event_id"],
        "year_distance": abs(int(left["event_year"]) - int(right["event_year"])),
        "relative_area": relative_area,
        "touch_after_1px_dilation": touch_1,
        "touch_after_2px_dilation": touch_2,
        "spatial_min_distance_m": minimum_distance_m,
        "centroid_distance_m": centroid_distance_m,
        "geometry_ready": geometry_ready,
        "merge_edge": merge_edge,
        "merge_reasons": reasons if merge_edge else [],
    }


def _connected_components(event_ids: list[str], edges: list[tuple[str, str]]) -> list[list[str]]:
    parent = {event_id: event_id for event_id in event_ids}

    def find(value: str) -> str:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: str, right: str) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    for left, right in edges:
        union(left, right)
    groups: dict[str, list[str]] = defaultdict(list)
    for event_id in event_ids:
        groups[find(event_id)].append(event_id)
    return sorted((sorted(values) for values in groups.values()), key=lambda values: values[0])


def _dominant(events: list[dict[str, Any]]) -> dict[str, Any]:
    return sorted(
        events,
        key=lambda item: (
            -float(item.get("loss_area_ha") or 0.0),
            int(item["event_year"]),
            str(item["event_id"]),
        ),
    )[0]


def _sample_plan(
    db: Session,
    sample_id: str,
    events: list[SampleEvent],
    config: CandidatePipelineV2Config,
) -> dict[str, Any]:
    mask_row, analysis = _mask_source(db, sample_id, events, config.geometry_mask_preference)
    raster_data = None
    transform = None
    crs = None
    mask_hash = None
    mask_path = None
    geometry_error = None
    pixel_size_m = None
    if mask_row is None:
        geometry_error = "HANSEN_MASK_NOT_FOUND"
    else:
        mask_path = mask_tif_path(mask_row)
        try:
            with rasterio.open(mask_path) as dataset:
                raster_data = dataset.read(1)
                transform = dataset.transform
                crs = dataset.crs
            mask_hash = _raster_fingerprint(raster_data, transform, crs)
            sample = db.get(Sample, sample_id)
            pixel_size_m = _pixel_size_m(
                transform,
                crs,
                float(sample.lat) if sample is not None else 0.0,
            )
        except Exception as exc:  # pragma: no cover - exercised by integration data
            geometry_error = f"HANSEN_MASK_READ_FAILED:{type(exc).__name__}:{str(exc)[:160]}"

    aoi_area_ha = None
    if analysis is not None and analysis.plot_size_m:
        aoi_area_ha = float(analysis.plot_size_m) ** 2 / 10_000.0
    event_rows: list[dict[str, Any]] = []
    for event in events:
        metadata = _json_value(event.metadata_json, {})
        event_mask = None
        if isinstance(raster_data, np.ndarray):
            event_mask = raster_data == int(event.event_year) - 2000
            if not bool(np.any(event_mask)):
                event_mask = None
        pixels = int(np.count_nonzero(event_mask)) if event_mask is not None else metadata.get("pixels")
        pixels = int(pixels) if pixels is not None else None
        area = float(event.loss_area_ha or 0.0)
        aoi_share = area / aoi_area_ha * 100.0 if aoi_area_ha else None
        small_by_area = area <= config.small_area_ha_max
        small_by_pixels = pixels is not None and pixels <= config.small_pixels_max
        small_by_aoi_share = (
            aoi_share is not None and aoi_share <= config.small_aoi_share_percent_max
        )
        event_rows.append(
            {
                **_event_snapshot(event),
                "event_hansen_pixels": pixels,
                "hansen_loss_aoi_percent": aoi_share,
                "small_by_area": small_by_area,
                "small_by_pixels": small_by_pixels,
                "small_by_aoi_share": small_by_aoi_share,
                "small_event_flag": bool(
                    small_by_area or small_by_pixels or small_by_aoi_share
                ),
                "geometry_status": "READY" if event_mask is not None else "MISSING",
                "mask": event_mask,
            }
        )

    sample_dominant = _dominant(event_rows)
    pair_rows: list[dict[str, Any]] = []
    for index, left in enumerate(event_rows):
        for right in event_rows[index + 1 :]:
            if abs(int(left["event_year"]) - int(right["event_year"])) > int(
                config.adjacent_year_distance
            ):
                continue
            pair_rows.append(
                _pair_features(
                    left,
                    right,
                    pixel_size_m=float(pixel_size_m or 1.0),
                    config=config,
                )
            )
    merge_edges = [
        (str(row["left_event_id"]), str(row["right_event_id"]))
        for row in pair_rows
        if row["merge_edge"]
    ]
    groups = _connected_components(
        [str(row["event_id"]) for row in event_rows],
        merge_edges,
    )
    by_id = {str(row["event_id"]): row for row in event_rows}
    tail_event_ids = {
        str(row["smaller_event_id"])
        for row in pair_rows
        if row["merge_edge"]
    }
    connected_event_ids = {value for edge in merge_edges for value in edge}
    for row in event_rows:
        event_id = str(row["event_id"])
        if row["geometry_status"] != "READY":
            role = "UNRESOLVED"
        elif event_id == sample_dominant["event_id"]:
            role = "DOMINANT"
        elif event_id in tail_event_ids:
            role = "LIKELY_TEMPORAL_TAIL"
        elif event_id in connected_event_ids:
            role = "SECONDARY"
        else:
            role = "LIKELY_INDEPENDENT"
        row["candidate_role"] = role
        row["year_offset_from_sample_dominant"] = int(row["event_year"]) - int(
            sample_dominant["event_year"]
        )
        dominant_area = float(sample_dominant.get("loss_area_ha") or 0.0)
        dominant_pixels = sample_dominant.get("event_hansen_pixels")
        row["relative_area_to_sample_dominant"] = (
            float(row.get("loss_area_ha") or 0.0) / dominant_area
            if dominant_area > 0
            else None
        )
        row["relative_pixels_to_sample_dominant"] = (
            float(row["event_hansen_pixels"]) / float(dominant_pixels)
            if row.get("event_hansen_pixels") is not None and dominant_pixels
            else None
        )

    prepared_rows: list[dict[str, Any]] = []
    for group_index, member_ids in enumerate(groups):
        members = [by_id[event_id] for event_id in member_ids]
        dominant = _dominant(members)
        dominant_area = float(dominant.get("loss_area_ha") or 0.0)
        union_mask = None
        ready_masks = [row["mask"] for row in members if isinstance(row.get("mask"), np.ndarray)]
        if ready_masks:
            union_mask = np.logical_or.reduce(ready_masks)
        geometry = (
            _geometry_collection(union_mask, transform, crs)
            if isinstance(union_mask, np.ndarray) and transform is not None
            else None
        )
        group_pairs = [
            row
            for row in pair_rows
            if row["left_event_id"] in member_ids and row["right_event_id"] in member_ids
        ]
        member_payloads = []
        for member in sorted(members, key=lambda item: (item["event_year"], item["event_id"])):
            spatial_pairs = [
                row
                for row in pair_rows
                if member["event_id"] in {row["left_event_id"], row["right_event_id"]}
            ]
            member_payloads.append(
                {
                    "source_event_id": member["event_id"],
                    "event_year": int(member["event_year"]),
                    "year_offset": int(member["event_year"]) - int(dominant["event_year"]),
                    "member_role": (
                        "DOMINANT" if member["event_id"] == dominant["event_id"] else "MEMBER"
                    ),
                    "candidate_role": member["candidate_role"],
                    "relative_area": (
                        float(member.get("loss_area_ha") or 0.0) / dominant_area
                        if dominant_area > 0
                        else None
                    ),
                    "spatial_features": {
                        "event_hansen_pixels": member.get("event_hansen_pixels"),
                        "relative_hansen_pixels": member.get(
                            "relative_pixels_to_sample_dominant"
                        ),
                        "hansen_loss_aoi_percent": member.get(
                            "hansen_loss_aoi_percent"
                        ),
                        "geometry_status": member["geometry_status"],
                        "small_by_area": member["small_by_area"],
                        "small_by_pixels": member["small_by_pixels"],
                        "small_by_aoi_share": member["small_by_aoi_share"],
                        "small_event_flag": member["small_event_flag"],
                        "pairwise": spatial_pairs,
                    },
                }
            )
        prepared_rows.append(
            {
                "group_index": group_index,
                "sample_id": sample_id,
                "dominant_year": int(dominant["event_year"]),
                "hansen_years": sorted(int(row["event_year"]) for row in members),
                "source_event_ids": sorted(member_ids),
                "aggregate_geometry": geometry,
                "aggregate_features": {
                    "source_event_count": len(members),
                    "total_loss_area_ha": sum(
                        float(row.get("loss_area_ha") or 0.0) for row in members
                    ),
                    "dominant_loss_area_ha": dominant_area,
                    "event_hansen_pixels": sum(
                        int(row.get("event_hansen_pixels") or 0) for row in members
                    ),
                    "hansen_loss_aoi_percent": sum(
                        float(row.get("hansen_loss_aoi_percent") or 0.0) for row in members
                    ),
                    "small_event_count": sum(bool(row["small_event_flag"]) for row in members),
                    "tail_event_count": sum(
                        row["candidate_role"] == "LIKELY_TEMPORAL_TAIL" for row in members
                    ),
                    "merge_edges": [row for row in group_pairs if row["merge_edge"]],
                    "mask_type": mask_row.mask_type if mask_row else None,
                    "mask_id": mask_row.mask_id if mask_row else None,
                    "mask_fingerprint": mask_hash,
                },
                "temporal_analysis_status": (
                    "READY" if geometry is not None else "FAILED_MISSING_GEOMETRY"
                ),
                "diagnostic_flags": sorted(
                    {
                        *(
                            ["MULTI_YEAR_GROUP"]
                            if len(members) > 1
                            else ["SINGLE_YEAR_GROUP"]
                        ),
                        *(
                            ["SMALL_EVENT"]
                            if any(row["small_event_flag"] for row in members)
                            else []
                        ),
                        *(
                            ["LIKELY_TEMPORAL_TAIL"]
                            if any(
                                row["candidate_role"] == "LIKELY_TEMPORAL_TAIL"
                                for row in members
                            )
                            else []
                        ),
                        *(["MISSING_GEOMETRY"] if geometry is None else []),
                    }
                ),
                "members": member_payloads,
            }
        )

    public_event_rows = []
    for row in event_rows:
        public_event_rows.append({key: value for key, value in row.items() if key != "mask"})
    return {
        "sample_id": sample_id,
        "source_event_count": len(events),
        "sample_dominant_year": int(sample_dominant["event_year"]),
        "geometry_status": "READY" if geometry_error is None else "FAILED_MISSING_GEOMETRY",
        "geometry_error": geometry_error,
        "mask": {
            "mask_id": mask_row.mask_id if mask_row else None,
            "analysis_id": mask_row.analysis_id if mask_row else None,
            "mask_type": mask_row.mask_type if mask_row else None,
            "local_path": to_storage_path(mask_path) if mask_path else None,
            "fingerprint": mask_hash,
        },
        "events": public_event_rows,
        "pairwise": pair_rows,
        "prepared_events": prepared_rows,
    }


def build_candidate_pipeline_plan(
    db: Session,
    *,
    source_candidate_run_id: str | None = None,
    sample_ids: Iterable[str] | None = None,
    limit_samples: int | None = None,
    config: CandidatePipelineV2Config = DEFAULT_CONFIG,
) -> dict[str, Any]:
    source_run_id, events = _selected_events(
        db,
        source_candidate_run_id=source_candidate_run_id,
        sample_ids=sample_ids,
        limit_samples=limit_samples,
    )
    if not events:
        raise ValueError("CandidatePipeline v2 selection contains no SampleEvent rows.")
    grouped: dict[str, list[SampleEvent]] = defaultdict(list)
    for event in events:
        grouped[event.sample_id].append(event)
    sample_plans = [
        _sample_plan(db, sample_id, sample_events, config)
        for sample_id, sample_events in sorted(grouped.items())
    ]
    source_snapshot = [
        _event_snapshot(event)
        for event in sorted(events, key=lambda item: (item.sample_id, item.event_year, item.event_id))
    ]
    geometry_snapshot = [
        {
            "sample_id": row["sample_id"],
            "mask_id": row["mask"]["mask_id"],
            "mask_fingerprint": row["mask"]["fingerprint"],
            "geometry_error": row["geometry_error"],
        }
        for row in sample_plans
    ]
    database_fingerprint = _sha256(
        {"events": source_snapshot, "geometry": geometry_snapshot}
    )
    config_payload = config.payload()
    config_hash = _sha256(config_payload)
    run_id = _sha1(
        f"candidate-preparation|{source_run_id}|{config_hash}|{database_fingerprint}"
    )
    prepared_events: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    for sample_plan in sample_plans:
        event_rows.extend(sample_plan["events"])
        for proposed in sample_plan["prepared_events"]:
            source_event_ids = sorted(proposed["source_event_ids"])
            prepared_event_id = _sha1(
                f"prepared-event|{run_id}|{'|'.join(source_event_ids)}"
            )
            idempotency_key = _sha256(
                {
                    "run_id": run_id,
                    "source_event_ids": source_event_ids,
                    "algorithm_version": config.algorithm_version,
                }
            )
            members = []
            for member in proposed["members"]:
                members.append(
                    {
                        **member,
                        "member_id": _sha1(
                            f"prepared-member|{run_id}|{member['source_event_id']}"
                        ),
                    }
                )
            prepared_events.append(
                {
                    **proposed,
                    "prepared_event_id": prepared_event_id,
                    "run_id": run_id,
                    "source_run_id": source_run_id,
                    "idempotency_key": idempotency_key,
                    "members": members,
                }
            )
    summary = {
        "samples": len(sample_plans),
        "source_events": len(events),
        "prepared_events": len(prepared_events),
        "multi_year_prepared_events": sum(
            len(row["source_event_ids"]) > 1 for row in prepared_events
        ),
        "single_year_prepared_events": sum(
            len(row["source_event_ids"]) == 1 for row in prepared_events
        ),
        "geometry_failures": sum(
            row["geometry_status"] != "READY" for row in sample_plans
        ),
        "small_source_events": sum(bool(row["small_event_flag"]) for row in event_rows),
        "tail_source_events": sum(
            row["candidate_role"] == "LIKELY_TEMPORAL_TAIL" for row in event_rows
        ),
        "role_counts": dict(Counter(row["candidate_role"] for row in event_rows)),
    }
    return {
        "run": {
            "run_id": run_id,
            "pipeline_name": config.pipeline_name,
            "pipeline_version": config.pipeline_version,
            "algorithm_version": config.algorithm_version,
            "config": config_payload,
            "config_hash": config_hash,
            "database_fingerprint": database_fingerprint,
            "source_run_id": source_run_id,
            "source_candidate_run_id": source_candidate_run_id,
        },
        "summary": summary,
        "samples": sample_plans,
        "events": event_rows,
        "prepared_events": prepared_events,
    }


def assert_candidate_pipeline_plan_safe(plan: dict[str, Any]) -> None:
    prepared = plan.get("prepared_events") or []
    source_ids = [
        member["source_event_id"]
        for row in prepared
        for member in row.get("members") or []
    ]
    if len(source_ids) != int(plan["summary"]["source_events"]):
        raise ValueError("CandidatePipeline plan does not cover every selected source event.")
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("A source event appears in more than one PreparedEvent in the run.")
    prepared_ids = [row["prepared_event_id"] for row in prepared]
    if len(prepared_ids) != len(set(prepared_ids)):
        raise ValueError("CandidatePipeline plan contains duplicate PreparedEvent IDs.")
    if plan["run"]["config_hash"] != _sha256(plan["run"]["config"]):
        raise ValueError("CandidatePipeline config hash does not match config_json.")


def materialize_candidate_pipeline_plan(
    db: Session,
    plan: dict[str, Any],
    *,
    report_path: str | None = None,
) -> dict[str, Any]:
    assert_candidate_pipeline_plan_safe(plan)
    run_payload = plan["run"]
    source_event_ids = {
        member["source_event_id"]
        for row in plan["prepared_events"]
        for member in row["members"]
    }
    existing_source_ids = set(
        db.scalars(select(SampleEvent.event_id).where(SampleEvent.event_id.in_(source_event_ids)))
    )
    missing = sorted(source_event_ids - existing_source_ids)
    if missing:
        raise ValueError(f"Source SampleEvents disappeared before apply: {missing[:10]}")

    run = db.get(CandidatePreparationRun, run_payload["run_id"])
    created_runs = 0
    if run is None:
        run = CandidatePreparationRun(
            run_id=run_payload["run_id"],
            pipeline_name=run_payload["pipeline_name"],
            pipeline_version=run_payload["pipeline_version"],
            algorithm_version=run_payload["algorithm_version"],
            config_json=_stable_json(run_payload["config"]),
            config_hash=run_payload["config_hash"],
            database_fingerprint=run_payload["database_fingerprint"],
            source_run_id=run_payload["source_run_id"],
            source_candidate_run_id=run_payload.get("source_candidate_run_id"),
            status="COMPLETED",
            report_path=report_path,
            completed_at=datetime.now(timezone.utc),
        )
        db.add(run)
        created_runs = 1
    else:
        if (
            run.config_hash != run_payload["config_hash"]
            or run.database_fingerprint != run_payload["database_fingerprint"]
            or run.algorithm_version != run_payload["algorithm_version"]
        ):
            raise ValueError("Existing preparation run identity conflicts with the plan.")
        if report_path and not run.report_path:
            run.report_path = report_path

    created_prepared = 0
    created_members = 0
    for row in plan["prepared_events"]:
        prepared = db.get(PreparedEvent, row["prepared_event_id"])
        if prepared is None:
            prepared = PreparedEvent(
                prepared_event_id=row["prepared_event_id"],
                run_id=run_payload["run_id"],
                sample_id=row["sample_id"],
                dominant_year=row["dominant_year"],
                hansen_years_json=_stable_json(row["hansen_years"]),
                aggregate_geometry_json=(
                    _stable_json(row["aggregate_geometry"])
                    if row.get("aggregate_geometry") is not None
                    else None
                ),
                aggregate_features_json=_stable_json(row["aggregate_features"]),
                temporal_analysis_status=row["temporal_analysis_status"],
                diagnostic_flags_json=_stable_json(row["diagnostic_flags"]),
                source_run_id=run_payload["source_run_id"],
                is_legacy_backfill=False,
                backfill_version=None,
                idempotency_key=row["idempotency_key"],
            )
            db.add(prepared)
            created_prepared += 1
        elif prepared.idempotency_key != row["idempotency_key"]:
            raise ValueError(
                f"PreparedEvent identity conflict: {row['prepared_event_id']}"
            )
        for member_row in row["members"]:
            member = db.get(PreparedEventMember, member_row["member_id"])
            if member is not None:
                if (
                    member.prepared_event_id != row["prepared_event_id"]
                    or member.source_event_id != member_row["source_event_id"]
                ):
                    raise ValueError(
                        f"PreparedEventMember identity conflict: {member_row['member_id']}"
                    )
                continue
            db.add(
                PreparedEventMember(
                    member_id=member_row["member_id"],
                    prepared_event_id=row["prepared_event_id"],
                    run_id=run_payload["run_id"],
                    source_event_id=member_row["source_event_id"],
                    event_year=member_row["event_year"],
                    year_offset=member_row["year_offset"],
                    member_role=member_row["member_role"],
                    candidate_role=member_row["candidate_role"],
                    relative_area=member_row["relative_area"],
                    spatial_features_json=_stable_json(member_row["spatial_features"]),
                )
            )
            created_members += 1
    db.commit()
    return {
        "run_id": run_payload["run_id"],
        "created_preparation_runs": created_runs,
        "created_prepared_events": created_prepared,
        "created_prepared_event_members": created_members,
        "expected_prepared_events": len(plan["prepared_events"]),
        "expected_source_events": len(source_event_ids),
    }


def _review_reason_rows(db: Session, prepared_event_id: str) -> list[dict[str, Any]]:
    return [
        {"reason_code": row.reason_code, "reason_text": row.reason_text}
        for row in db.scalars(
            select(PreparedEventReviewReason)
            .where(PreparedEventReviewReason.prepared_event_id == prepared_event_id)
            .order_by(PreparedEventReviewReason.reason_code)
        )
    ]


def _merge_reason_rows(db: Session, prepared_event_id: str) -> list[dict[str, Any]]:
    return [
        {"reason_code": row.reason_code, "reason_text": row.reason_text}
        for row in db.scalars(
            select(PreparedEventMergeReviewReason)
            .where(PreparedEventMergeReviewReason.prepared_event_id == prepared_event_id)
            .order_by(PreparedEventMergeReviewReason.reason_code)
        )
    ]


def _label_payload(row: PreparedEventLabel | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return {
        "label_id": row.label_id,
        "source_name": row.source_name,
        "source_version": row.source_version,
        "artifact_hash": row.artifact_hash,
        "label": row.label,
        "confidence": row.confidence,
        "probabilities": _json_value(row.probabilities_json, None),
        "input_fingerprint": row.input_fingerprint,
        "execution_id": row.execution_id,
        "label_run_id": row.label_run_id,
        "created_at": _iso(row.created_at),
    }


def _model_matrix(labels: list[PreparedEventLabel]) -> dict[str, Any]:
    matrix: dict[str, dict[str, Any]] = {
        model: {version: None for version in versions}
        for model, versions in MODEL_MATRIX.items()
    }
    for label in sorted(labels, key=lambda item: (item.created_at, item.label_id)):
        source_name = label.source_name.upper()
        if source_name not in matrix:
            continue
        version = "v2" if label.source_version.lower().startswith("v2") else "legacy_v1"
        matrix[source_name][version] = _label_payload(label)
    return matrix


def _prepared_review_payload(db: Session, prepared_event_id: str) -> dict[str, Any] | None:
    row = db.get(PreparedEventReview, prepared_event_id)
    if row is None:
        return None
    revisions = list(
        db.scalars(
            select(PreparedEventReviewRevision)
            .where(PreparedEventReviewRevision.prepared_event_id == prepared_event_id)
            .order_by(PreparedEventReviewRevision.created_at, PreparedEventReviewRevision.revision_id)
        )
    )
    return {
        "review_status": row.review_status,
        "event_class": row.event_class,
        "accepted_label_id": row.accepted_label_id,
        "comment": row.comment,
        "reviewer_name": row.reviewer_name,
        "reasons": _review_reason_rows(db, prepared_event_id),
        "revision_count": len(revisions),
        "revisions": [
            {
                "revision_id": revision.revision_id,
                "review_status": revision.review_status,
                "event_class": revision.event_class,
                "reason_codes": _json_value(revision.reason_codes_json, []),
                "review_comment": revision.review_comment,
                "accepted_label_id": revision.accepted_label_id,
                "reviewer_name": revision.reviewer_name,
                "created_at": _iso(revision.created_at),
            }
            for revision in revisions
        ],
        "updated_at": _iso(row.updated_at),
    }


def _merge_review_payload(db: Session, prepared_event_id: str) -> dict[str, Any] | None:
    row = db.get(PreparedEventMergeReview, prepared_event_id)
    if row is None:
        return None
    revisions = list(
        db.scalars(
            select(PreparedEventMergeReviewRevision)
            .where(PreparedEventMergeReviewRevision.prepared_event_id == prepared_event_id)
            .order_by(
                PreparedEventMergeReviewRevision.created_at,
                PreparedEventMergeReviewRevision.revision_id,
            )
        )
    )
    return {
        "merge_status": row.merge_status,
        "partition_id": row.partition_id,
        "comment": row.comment,
        "reviewer_name": row.reviewer_name,
        "reasons": _merge_reason_rows(db, prepared_event_id),
        "revision_count": len(revisions),
        "revisions": [
            {
                "revision_id": revision.revision_id,
                "merge_status": revision.merge_status,
                "reason_codes": _json_value(revision.reason_codes_json, []),
                "review_comment": revision.review_comment,
                "partition_id": revision.partition_id,
                "reviewer_name": revision.reviewer_name,
                "created_at": _iso(revision.created_at),
            }
            for revision in revisions
        ],
        "updated_at": _iso(row.updated_at),
    }


def _eligibility_payload(db: Session, prepared_event_id: str) -> dict[str, Any]:
    row = db.scalar(
        select(EventEligibilityAssessment)
        .where(EventEligibilityAssessment.prepared_event_id == prepared_event_id)
        .order_by(
            EventEligibilityAssessment.created_at.desc(),
            EventEligibilityAssessment.assessment_id.desc(),
        )
        .limit(1)
    )
    if row is None:
        return {"status": "NOT_ASSESSED", "assessment": None}
    return {
        "status": row.status,
        "assessment": {
            "assessment_id": row.assessment_id,
            "assessment_version": row.assessment_version,
            "input_hash": row.input_hash,
            "details": _json_value(row.details_json, None),
            "created_at": _iso(row.created_at),
        },
    }


def _prepared_event_payload(db: Session, prepared: PreparedEvent) -> dict[str, Any]:
    members = list(
        db.scalars(
            select(PreparedEventMember)
            .where(PreparedEventMember.prepared_event_id == prepared.prepared_event_id)
            .order_by(PreparedEventMember.event_year, PreparedEventMember.source_event_id)
        )
    )
    labels = list(
        db.scalars(
            select(PreparedEventLabel)
            .where(PreparedEventLabel.prepared_event_id == prepared.prepared_event_id)
            .order_by(PreparedEventLabel.created_at, PreparedEventLabel.label_id)
        )
    )
    return {
        "prepared_event_id": prepared.prepared_event_id,
        "run_id": prepared.run_id,
        "sample_id": prepared.sample_id,
        "dominant_year": prepared.dominant_year,
        "hansen_years": _json_value(prepared.hansen_years_json, []),
        "aggregate_geometry": _json_value(prepared.aggregate_geometry_json, None),
        "aggregate_features": _json_value(prepared.aggregate_features_json, {}),
        "temporal_analysis_status": prepared.temporal_analysis_status,
        "diagnostic_flags": _json_value(prepared.diagnostic_flags_json, []),
        "is_legacy_backfill": bool(prepared.is_legacy_backfill),
        "members": [
            {
                "member_id": member.member_id,
                "source_event_id": member.source_event_id,
                "event_year": member.event_year,
                "year_offset": member.year_offset,
                "member_role": member.member_role,
                "candidate_role": member.candidate_role,
                "relative_area": member.relative_area,
                "spatial_features": _json_value(member.spatial_features_json, {}),
            }
            for member in members
        ],
        "eligibility": _eligibility_payload(db, prepared.prepared_event_id),
        "model_matrix": _model_matrix(labels),
        "review": _prepared_review_payload(db, prepared.prepared_event_id),
        "merge_review": _merge_review_payload(db, prepared.prepared_event_id),
        "created_at": _iso(prepared.created_at),
    }


def list_candidate_preparation_runs(db: Session, *, limit: int = 25) -> list[dict[str, Any]]:
    runs = list(
        db.scalars(
            select(CandidatePreparationRun)
            .order_by(CandidatePreparationRun.created_at.desc(), CandidatePreparationRun.run_id)
            .limit(limit)
        )
    )
    result = []
    for run in runs:
        prepared_count = db.scalar(
            select(func.count(PreparedEvent.prepared_event_id)).where(
                PreparedEvent.run_id == run.run_id
            )
        )
        sample_count = db.scalar(
            select(func.count(func.distinct(PreparedEvent.sample_id))).where(
                PreparedEvent.run_id == run.run_id
            )
        )
        result.append(
            {
                "run_id": run.run_id,
                "pipeline_name": run.pipeline_name,
                "pipeline_version": run.pipeline_version,
                "algorithm_version": run.algorithm_version,
                "config_hash": run.config_hash,
                "database_fingerprint": run.database_fingerprint,
                "source_run_id": run.source_run_id,
                "source_candidate_run_id": run.source_candidate_run_id,
                "status": run.status,
                "prepared_event_count": int(prepared_count or 0),
                "sample_count": int(sample_count or 0),
                "report_path": run.report_path,
                "created_at": _iso(run.created_at),
                "completed_at": _iso(run.completed_at),
            }
        )
    return result


def candidate_preparation_run_payload(
    db: Session,
    run_id: str,
    *,
    limit: int = 500,
) -> dict[str, Any]:
    run = db.get(CandidatePreparationRun, run_id)
    if run is None:
        raise ValueError(f"Candidate preparation run not found: {run_id}")
    prepared = list(
        db.scalars(
            select(PreparedEvent)
            .where(PreparedEvent.run_id == run_id)
            .order_by(PreparedEvent.sample_id, PreparedEvent.dominant_year, PreparedEvent.prepared_event_id)
            .limit(limit)
        )
    )
    return {
        "run": {
            "run_id": run.run_id,
            "pipeline_name": run.pipeline_name,
            "pipeline_version": run.pipeline_version,
            "algorithm_version": run.algorithm_version,
            "config": _json_value(run.config_json, {}),
            "config_hash": run.config_hash,
            "database_fingerprint": run.database_fingerprint,
            "source_run_id": run.source_run_id,
            "source_candidate_run_id": run.source_candidate_run_id,
            "status": run.status,
            "report_path": run.report_path,
            "created_at": _iso(run.created_at),
            "completed_at": _iso(run.completed_at),
        },
        "prepared_events": [_prepared_event_payload(db, row) for row in prepared],
        "limit": limit,
    }


def pipeline_sample_payload(db: Session, run_id: str, sample_id: str) -> dict[str, Any]:
    run = db.get(CandidatePreparationRun, run_id)
    if run is None:
        raise ValueError(f"Candidate preparation run not found: {run_id}")
    prepared = list(
        db.scalars(
            select(PreparedEvent)
            .where(PreparedEvent.run_id == run_id, PreparedEvent.sample_id == sample_id)
            .order_by(PreparedEvent.dominant_year, PreparedEvent.prepared_event_id)
        )
    )
    if not prepared:
        raise ValueError(f"Sample is not present in preparation run: {sample_id}")
    member_ids = {
        member.source_event_id
        for member in db.scalars(
            select(PreparedEventMember).where(
                PreparedEventMember.run_id == run_id,
                PreparedEventMember.prepared_event_id.in_(
                    [row.prepared_event_id for row in prepared]
                ),
            )
        )
    }
    events = list(
        db.scalars(
            select(SampleEvent)
            .where(SampleEvent.event_id.in_(member_ids))
            .order_by(SampleEvent.event_year, SampleEvent.event_id)
        )
    )
    from .pipeline_review_service import latest_expert_partition_payload

    return {
        "run_id": run_id,
        "sample_id": sample_id,
        "pipeline_partition": [_prepared_event_payload(db, row) for row in prepared],
        "hansen_partition": [
            {
                **_event_snapshot(event),
                "review": event_review_payload(db, event),
            }
            for event in events
        ],
        "expert_partition": latest_expert_partition_payload(db, run_id, sample_id),
    }


def write_candidate_pipeline_artifacts(
    plan: dict[str, Any],
    output_dir: Path,
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "plan_summary.json"
    rows_path = output_dir / "candidate_pipeline_plan.csv"
    html_path = output_dir / "candidate_pipeline_examples.html"
    summary_path.write_text(
        json.dumps(
            {"run": plan["run"], "summary": plan["summary"]},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    import csv

    fieldnames = [
        "sample_id",
        "prepared_event_id",
        "dominant_year",
        "hansen_years",
        "source_event_count",
        "temporal_analysis_status",
        "diagnostic_flags",
        "source_event_id",
        "event_year",
        "candidate_role",
        "relative_area",
        "small_event_flag",
        "geometry_status",
    ]
    with rows_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for prepared in plan["prepared_events"]:
            for member in prepared["members"]:
                spatial = member.get("spatial_features") or {}
                writer.writerow(
                    {
                        "sample_id": prepared["sample_id"],
                        "prepared_event_id": prepared["prepared_event_id"],
                        "dominant_year": prepared["dominant_year"],
                        "hansen_years": "|".join(map(str, prepared["hansen_years"])),
                        "source_event_count": len(prepared["members"]),
                        "temporal_analysis_status": prepared["temporal_analysis_status"],
                        "diagnostic_flags": "|".join(prepared["diagnostic_flags"]),
                        "source_event_id": member["source_event_id"],
                        "event_year": member["event_year"],
                        "candidate_role": member["candidate_role"],
                        "relative_area": member["relative_area"],
                        "small_event_flag": spatial.get("small_event_flag"),
                        "geometry_status": spatial.get("geometry_status"),
                    }
                )
    body_rows = []
    for row in plan["prepared_events"]:
        merge_reasons = [
            "+".join(edge.get("merge_reasons") or [])
            for edge in (row.get("aggregate_features") or {}).get("merge_edges", [])
        ]
        body_rows.append(
            "<tr>"
            f"<td>{html.escape(row['sample_id'])}</td>"
            f"<td>{html.escape(', '.join(map(str, row['hansen_years'])))}</td>"
            f"<td>{row['dominant_year']}</td>"
            f"<td>{html.escape(', '.join(member['candidate_role'] for member in row['members']))}</td>"
            f"<td>{html.escape('; '.join(merge_reasons) or 'single/no edge')}</td>"
            f"<td>{html.escape(', '.join(row['diagnostic_flags']))}</td>"
            f"<td>{html.escape(row['temporal_analysis_status'])}</td>"
            "</tr>"
        )
    html_path.write_text(
        "<!doctype html><meta charset='utf-8'><title>CandidatePipeline v2 plan</title>"
        "<style>body{font-family:system-ui;margin:24px}table{border-collapse:collapse;width:100%}"
        "th,td{border:1px solid #ccd5cc;padding:6px;text-align:left;vertical-align:top}"
        "th{background:#eef5ee;position:sticky;top:0}</style>"
        f"<h1>CandidatePipeline v2 read-only plan</h1><pre>{html.escape(json.dumps(plan['summary'], ensure_ascii=False, indent=2))}</pre>"
        "<table><thead><tr><th>Sample</th><th>Hansen years</th><th>Dominant</th>"
        "<th>Roles</th><th>Merge evidence</th><th>Flags</th><th>Geometry</th></tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody></table>",
        encoding="utf-8",
    )
    return {
        "summary": to_storage_path(summary_path) or str(summary_path),
        "csv": to_storage_path(rows_path) or str(rows_path),
        "html": to_storage_path(html_path) or str(html_path),
    }
