from __future__ import annotations

import json
import math
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.mask import mask as rio_mask
from rasterio.transform import array_bounds
from rasterio.warp import transform_bounds, transform_geom
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import FOREST_HANSEN_CACHE_DIR
from .event_service import sync_hansen_events
from .geometry import DEFAULT_SAMPLE_PLOT_M, sample_geometries
from .hansen_provider import (
    HANSEN_MAX_LOSS_CODE,
    HANSEN_VERSION,
    download_hansen_tile,
    tile_id_for_lonlat,
    tile_model,
)
from .models import HansenAnalysis, HansenMask, HansenTile, Sample, SampleStatus, utc_now
from .storage_paths import forest_cache_url, resolve_storage_path, to_storage_path


ProgressCallback = Callable[[str, str], None]
CancelCallback = Callable[[], bool]
TOO_OLD_EVENT_YEAR_CUTOFF = 2016
MULTIPLE_EVENT_YEAR_CUTOFF = 2016
MULTIPLE_EVENT_MIN_YEAR_COUNT = 3
HANSEN_LOSS_YEAR_ALPHA = 205
HANSEN_TILE_PREVIEW_MAX_SIZE = 2048
HANSEN_TILE_PREVIEW_SCHEMA_VERSION = 1
HANSEN_LOSS_YEAR_COLORS = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
    "#393b79",
    "#637939",
    "#8c6d31",
    "#843c39",
    "#7b4173",
    "#3182bd",
    "#31a354",
    "#756bb1",
    "#e6550d",
    "#969696",
    "#6baed6",
    "#74c476",
    "#9e9ac8",
    "#fd8d3c",
    "#de2d26",
]

def existing_hansen_analysis(db: Session, sample_id: str) -> HansenAnalysis | None:
    return db.scalar(
        select(HansenAnalysis)
        .where(HansenAnalysis.sample_id == sample_id)
        .order_by(HansenAnalysis.created_at.desc())
        .limit(1)
    )

def report(progress: ProgressCallback | None, stage: str, message: str) -> None:
    if progress:
        progress(stage, message)


def raise_if_cancelled(should_cancel: CancelCallback | None) -> None:
    if should_cancel and should_cancel():
        raise RuntimeError("Hansen analysis cancelled.")


def pixel_area_ha(transform: Any, crs: Any, lat: float) -> float:
    width = abs(float(transform.a))
    height = abs(float(transform.e))
    if crs and getattr(crs, "is_geographic", False):
        width_m = width * 111_320.0 * math.cos(math.radians(lat))
        height_m = height * 110_574.0
    else:
        width_m = width
        height_m = height
    return max(0.0, width_m * height_m / 10_000.0)


def lonlat_bbox(transform: Any, width: int, height: int, crs: Any) -> list[float]:
    left, bottom, right, top = array_bounds(height, width, transform)
    if crs and str(crs).upper() not in {"EPSG:4326", "OGC:CRS84"}:
        left, bottom, right, top = transform_bounds(crs, "EPSG:4326", left, bottom, right, top)
    return [left, bottom, right, top]


def hex_to_rgb(color: str) -> tuple[int, int, int]:
    value = color.lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def loss_year_color_hex(code: int) -> str:
    if code <= 0:
        return "#000000"
    return HANSEN_LOSS_YEAR_COLORS[(code - 1) % len(HANSEN_LOSS_YEAR_COLORS)]


def loss_year_color_rgb(code: int) -> tuple[int, int, int]:
    return hex_to_rgb(loss_year_color_hex(code))


def loss_year_legend(loss: np.ndarray) -> list[dict[str, Any]]:
    codes = np.unique(np.asarray(loss, dtype=np.uint8))
    return [
        {
            "code": int(code),
            "year": 2000 + int(code),
            "color": loss_year_color_hex(int(code)),
        }
        for code in codes.tolist()
        if 0 < int(code) <= HANSEN_MAX_LOSS_CODE
    ]


def rgba_loss_year(loss: np.ndarray) -> np.ndarray:
    data = np.asarray(loss, dtype=np.uint8)
    rgba = np.zeros((*data.shape, 4), dtype=np.uint8)
    for code in np.unique(data[(data > 0) & (data <= HANSEN_MAX_LOSS_CODE)]).tolist():
        color = loss_year_color_rgb(int(code))
        mask = data == code
        rgba[mask, 0] = color[0]
        rgba[mask, 1] = color[1]
        rgba[mask, 2] = color[2]
        rgba[mask, 3] = HANSEN_LOSS_YEAR_ALPHA
    return rgba


def rgba_binary(mask: np.ndarray, color: tuple[int, int, int], alpha: int = 210) -> np.ndarray:
    data = np.asarray(mask, dtype=bool)
    rgba = np.zeros((*data.shape, 4), dtype=np.uint8)
    rgba[..., 0] = color[0]
    rgba[..., 1] = color[1]
    rgba[..., 2] = color[2]
    rgba[..., 3] = np.where(data, alpha, 0).astype(np.uint8)
    return rgba


def rgba_treecover(treecover: np.ndarray) -> np.ndarray:
    data = np.clip(np.asarray(treecover, dtype=np.float32), 0, 100)
    rgba = np.zeros((*data.shape, 4), dtype=np.uint8)
    rgba[..., 0] = 35
    rgba[..., 1] = 130
    rgba[..., 2] = 82
    rgba[..., 3] = np.where(data > 0, np.clip(data * 1.8, 35, 180), 0).astype(np.uint8)
    return rgba


def write_raster(path: Path, data: np.ndarray, profile: dict[str, Any], dtype: str = "uint8") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out_profile = profile.copy()
    out_profile.update(
        count=1,
        dtype=dtype,
        nodata=0,
        compress="deflate",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
    )
    with rasterio.open(path, "w", **out_profile) as dataset:
        dataset.write(data.astype(dtype), 1)


def write_png(path: Path, rgba: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(path)


def cache_url(path: Path) -> str | None:
    return forest_cache_url(path)


def safe_cache_segment(value: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_", "."} else "_" for char in value)


def existing_lossyear_tile(db: Session, tile_id: str) -> tuple[HansenTile | None, Path, str]:
    canonical = FOREST_HANSEN_CACHE_DIR / HANSEN_VERSION / "lossyear" / f"{tile_id}.tif"
    if canonical.exists():
        row = db.scalar(
            select(HansenTile).where(
                HansenTile.layer == "lossyear",
                HansenTile.tile_id == tile_id,
                HansenTile.version == HANSEN_VERSION,
            )
        )
        return row, canonical, HANSEN_VERSION

    rows = list(
        db.scalars(
            select(HansenTile)
            .where(HansenTile.layer == "lossyear", HansenTile.tile_id == tile_id)
            .order_by(HansenTile.downloaded_at.desc(), HansenTile.id.desc())
        )
    )
    for row in rows:
        path = resolve_storage_path(row.local_path)
        if path.exists():
            return row, path, row.version

    local_matches = sorted(
        FOREST_HANSEN_CACHE_DIR.glob(f"*/lossyear/{tile_id}.tif"),
        key=lambda path: path.stat().st_mtime_ns,
        reverse=True,
    )
    if local_matches:
        path = local_matches[0]
        return None, path, path.parent.parent.name

    raise FileNotFoundError(
        f"Hansen lossyear tile {tile_id} is not available in the local cache. "
        "Run Hansen analysis for this sample first."
    )


def hansen_tile_preview_payload(
    db: Session,
    sample: Sample,
    *,
    max_size: int = HANSEN_TILE_PREVIEW_MAX_SIZE,
) -> dict[str, Any]:
    """Build a browser-sized categorical preview for the sample's full 10x10 degree tile."""
    if max_size < 64:
        raise ValueError("Hansen tile preview max_size must be at least 64 pixels.")

    tile_id = tile_id_for_lonlat(sample.lon, sample.lat)
    tile_row, source_path, version = existing_lossyear_tile(db, tile_id)
    source_stat = source_path.stat()
    fingerprint = {
        "schema_version": HANSEN_TILE_PREVIEW_SCHEMA_VERSION,
        "source_path": to_storage_path(source_path) or str(source_path),
        "source_size": source_stat.st_size,
        "source_mtime_ns": source_stat.st_mtime_ns,
        "max_size": int(max_size),
    }
    preview_dir = (
        FOREST_HANSEN_CACHE_DIR
        / "tile_previews"
        / safe_cache_segment(version)
        / "lossyear"
    )
    png_path = preview_dir / f"{tile_id}.png"
    metadata_path = preview_dir / f"{tile_id}.json"
    metadata: dict[str, Any] | None = None
    cache_hit = False

    if png_path.exists() and metadata_path.exists():
        try:
            cached = json.loads(metadata_path.read_text(encoding="utf-8"))
            if cached.get("fingerprint") == fingerprint:
                metadata = cached
                cache_hit = True
        except (OSError, ValueError, TypeError):
            metadata = None

    if metadata is None:
        with rasterio.open(source_path) as dataset:
            scale = min(1.0, float(max_size) / max(dataset.width, dataset.height))
            preview_width = max(1, int(round(dataset.width * scale)))
            preview_height = max(1, int(round(dataset.height * scale)))
            loss = dataset.read(
                1,
                out_shape=(preview_height, preview_width),
                resampling=Resampling.nearest,
            )
            bbox = lonlat_bbox(dataset.transform, dataset.width, dataset.height, dataset.crs)
            source_width = dataset.width
            source_height = dataset.height
            source_crs = str(dataset.crs) if dataset.crs else None

        preview_dir.mkdir(parents=True, exist_ok=True)
        temporary_png = png_path.with_name(f".{png_path.stem}.{uuid.uuid4().hex}.tmp.png")
        write_png(temporary_png, rgba_loss_year(loss))
        temporary_png.replace(png_path)
        metadata = {
            "fingerprint": fingerprint,
            "tile_id": tile_id,
            "version": version,
            "layer": "lossyear",
            "bbox": [round(float(value), 10) for value in bbox],
            "legend": loss_year_legend(loss),
            "source_dimensions": [source_width, source_height],
            "preview_dimensions": [preview_width, preview_height],
            "source_crs": source_crs,
        }
        temporary_metadata = metadata_path.with_name(
            f".{metadata_path.stem}.{uuid.uuid4().hex}.tmp.json"
        )
        temporary_metadata.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary_metadata.replace(metadata_path)

    png_url = cache_url(png_path)
    if png_url is None:
        raise RuntimeError(f"Hansen tile preview is outside the forest cache: {png_path}")

    return {
        "preview_kind": "hansen_tile_lossyear",
        "sample_id": sample.sample_id,
        "tile_id": tile_id,
        "tile_row_id": tile_row.id if tile_row is not None else None,
        "version": metadata["version"],
        "layer": metadata["layer"],
        "mask_type": "tile_all_loss",
        "png_url": f"{png_url}?v={fingerprint['source_mtime_ns']}",
        "png_exists": True,
        "bbox": metadata["bbox"],
        "legend": metadata["legend"],
        "source_dimensions": metadata["source_dimensions"],
        "preview_dimensions": metadata["preview_dimensions"],
        "source_crs": metadata["source_crs"],
        "cache_hit": cache_hit,
    }


def mask_tif_path(mask: HansenMask) -> Path:
    stored_path = resolve_storage_path(mask.local_path)
    if stored_path.exists():
        return stored_path
    canonical_path = (
        FOREST_HANSEN_CACHE_DIR
        / "masks"
        / mask.sample_id
        / mask.analysis_id
        / f"{mask.mask_type}.tif"
    )
    if canonical_path.exists():
        return canonical_path
    return stored_path


def ensure_mask_png(mask: HansenMask) -> tuple[Path, bool, str | None]:
    """Return a usable derived PNG, rebuilding it from the mask TIFF when needed."""
    tif_path = mask_tif_path(mask)
    png_path = tif_path.with_suffix(".png")
    if png_path.exists():
        return png_path, False, None
    if not tif_path.exists():
        return png_path, False, "HANSEN_MASK_TIFF_MISSING"

    temporary_png = png_path.with_name(
        f".{png_path.stem}.{uuid.uuid4().hex}.tmp.png"
    )
    try:
        with rasterio.open(tif_path) as dataset:
            data = dataset.read(1)
        if mask.mask_type in {"all_loss", "aoi_all_loss"}:
            rgba = rgba_loss_year(data)
        elif mask.mask_type in {"dominant_year", "aoi_dominant_year"}:
            rgba = rgba_binary(data > 0, (220, 70, 45))
        elif mask.mask_type in {"treecover2000", "aoi_treecover2000"}:
            rgba = rgba_treecover(data)
        else:
            return png_path, False, f"UNSUPPORTED_HANSEN_MASK_TYPE:{mask.mask_type}"
        write_png(temporary_png, rgba)
        temporary_png.replace(png_path)
        return png_path, True, None
    except Exception as exc:  # Keep a missing preview from breaking sample details.
        temporary_png.unlink(missing_ok=True)
        return png_path, False, f"{type(exc).__name__}:{str(exc)[:200]}"


def mask_png_payload(mask: HansenMask) -> dict[str, Any]:
    png_path, generated, error = ensure_mask_png(mask)
    png_exists = png_path.exists()
    return {
        "png_url": cache_url(png_path) if png_exists else None,
        "png_exists": png_exists,
        "png_generated": generated,
        "png_error": error,
    }


def mask_legend(mask: HansenMask) -> list[dict[str, Any]]:
    if mask.mask_type not in {"all_loss", "aoi_all_loss"}:
        return []
    path = mask_tif_path(mask)
    if not path.exists():
        return []
    with rasterio.open(path) as dataset:
        data = dataset.read(1)
    return loss_year_legend(data)


def status_for_loss(total_loss_area_ha: float, dominant_area_ha: float, share: float) -> str:
    if total_loss_area_ha == 0:
        return "NO_LOSS"
    if share >= 0.60 and dominant_area_ha >= 1.0:
        return "GOOD"
    return "AMBIGUOUS"


def multiple_event_metrics(histogram: list[dict[str, Any]]) -> dict[str, Any]:
    recent_events = [
        item
        for item in histogram
        if int(item.get("year") or 0) >= MULTIPLE_EVENT_YEAR_CUTOFF
        and float(item.get("loss_area_ha") or 0) > 0
    ]
    recent_years = sorted({int(item["year"]) for item in recent_events})
    return {
        "has_multiple_events": len(recent_years) >= MULTIPLE_EVENT_MIN_YEAR_COUNT,
        "multiple_event_years": recent_years,
        "multiple_event_year_count": len(recent_years),
        "multiple_event_cutoff_year": MULTIPLE_EVENT_YEAR_CUTOFF,
        "multiple_event_min_year_count": MULTIPLE_EVENT_MIN_YEAR_COUNT,
    }


def apply_sample_multiple_event_flag(sample: Sample, histogram: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = multiple_event_metrics(histogram)
    sample.has_multiple_events = bool(metrics["has_multiple_events"])
    sample.updated_at = utc_now()
    return metrics


def upsert_tile(db: Session, layer: str, tile_id: str, local_path: str) -> None:
    existing = db.scalar(
        select(HansenTile).where(
            HansenTile.layer == layer,
            HansenTile.tile_id == tile_id,
            HansenTile.version == HANSEN_VERSION,
        )
    )
    if existing is None:
        db.add(tile_model(layer, tile_id, local_path))
        return
    existing.local_path = to_storage_path(local_path) or local_path


def upsert_hansen_status(
    db: Session,
    sample_id: str,
    status: str,
    metrics: dict[str, Any],
) -> None:
    existing = db.scalar(
        select(SampleStatus).where(
            SampleStatus.sample_id == sample_id,
            SampleStatus.source == "hansen",
        )
    )
    if existing is None:
        existing = SampleStatus(sample_id=sample_id, source="hansen", status=status)
        db.add(existing)
    existing.status = status
    existing.reason = metrics.get("reason")
    existing.metrics_json = json.dumps(metrics, ensure_ascii=False, sort_keys=True)
    existing.updated_at = utc_now()


def read_masked_layer(path: str, geometry_lonlat: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    with rasterio.open(resolve_storage_path(path)) as dataset:
        geometry = geometry_lonlat
        if dataset.crs and str(dataset.crs).upper() not in {"EPSG:4326", "OGC:CRS84"}:
            geometry = transform_geom("EPSG:4326", dataset.crs, geometry_lonlat)
        data, transform = rio_mask(dataset, [geometry], crop=True, filled=True, nodata=0)
        profile = dataset.profile.copy()
        profile.update(transform=transform, height=data.shape[1], width=data.shape[2])
        return data[0], profile


def latest_hansen_payload(db: Session, sample_id: str) -> dict[str, Any] | None:
    analyses = list(
        db.scalars(
            select(HansenAnalysis)
            .where(HansenAnalysis.sample_id == sample_id)
            .order_by(HansenAnalysis.created_at.desc(), HansenAnalysis.analysis_id.desc())
        )
    )
    if not analyses:
        return None

    analysis = analyses[0]
    masks: list[HansenMask] = []
    for candidate in analyses:
        candidate_masks = list(
            db.scalars(
                select(HansenMask).where(HansenMask.analysis_id == candidate.analysis_id)
            )
        )
        has_usable_loss_mask = any(
            mask.mask_type
            in {"all_loss", "aoi_all_loss", "dominant_year", "aoi_dominant_year"}
            and mask_tif_path(mask).exists()
            for mask in candidate_masks
        )
        if has_usable_loss_mask:
            analysis = candidate
            masks = candidate_masks
            break
    if not masks:
        masks = list(
            db.scalars(
                select(HansenMask).where(HansenMask.analysis_id == analysis.analysis_id)
            )
        )
    mask_payloads = []
    for mask in masks:
        png_payload = mask_png_payload(mask)
        mask_payloads.append(
            {
                "mask_id": mask.mask_id,
                "mask_type": mask.mask_type,
                "local_path": mask.local_path,
                **png_payload,
                "bbox": json.loads(mask.bbox_json),
                "legend": mask_legend(mask),
            }
        )

    return {
        "analysis_id": analysis.analysis_id,
        "event_year": analysis.event_year,
        "total_loss_area_ha": analysis.total_loss_area_ha,
        "dominant_loss_area_ha": analysis.dominant_loss_area_ha,
        "dominant_year_share": analysis.dominant_year_share,
        "status": analysis.status,
        "histogram": json.loads(analysis.histogram_json),
        "created_at": analysis.created_at.isoformat() if analysis.created_at else None,
        "masks": mask_payloads,
    }


def analyze_sample_hansen(
    db: Session,
    sample: Sample,
    *,
    include_treecover: bool = False,
    skip_existing: bool = True,
    progress: ProgressCallback | None = None,
    should_cancel: CancelCallback | None = None,
) -> dict[str, Any]:
    if skip_existing:
        existing = existing_hansen_analysis(db, sample.sample_id)
        if existing is not None:
            histogram = json.loads(existing.histogram_json)
            apply_sample_multiple_event_flag(sample, histogram)
            sync_hansen_events(db, sample, existing)
            db.commit()
            report(
                progress,
                "done",
                f"Hansen already exists for {sample.sample_id[:8]}, skipping",
            )
            return latest_hansen_payload(db, sample.sample_id) or {}

    report(progress, "loading", f"Loading sample {sample.sample_id[:8]}")
    raise_if_cancelled(should_cancel)

    geometries = sample_geometries(sample.lon, sample.lat)
    sample_plot = geometries["sample_plot"]
    tile_id = tile_id_for_lonlat(sample.lon, sample.lat)

    report(progress, "cache", f"Checking Hansen cache for tile {tile_id}")
    lossyear_path = download_hansen_tile(
        "lossyear",
        tile_id,
        progress=progress,
        should_cancel=should_cancel,
    )
    raise_if_cancelled(should_cancel)
    upsert_tile(db, "lossyear", tile_id, lossyear_path)

    treecover_path = None
    if include_treecover:
        treecover_path = download_hansen_tile(
            "treecover2000",
            tile_id,
            progress=progress,
            should_cancel=should_cancel,
        )
        raise_if_cancelled(should_cancel)
        upsert_tile(db, "treecover2000", tile_id, treecover_path)

    report(progress, "analysis", "Reading Hansen raster windows")
    loss, loss_profile = read_masked_layer(lossyear_path, sample_plot)
    treecover = None
    treecover_profile = None
    if treecover_path:
        treecover, treecover_profile = read_masked_layer(treecover_path, sample_plot)
    raise_if_cancelled(should_cancel)
    viewer_aoi = geometries["viewer_aoi"]
    report(progress, "analysis", "Reading Hansen AOI context")
    aoi_loss, aoi_loss_profile = read_masked_layer(lossyear_path, viewer_aoi)
    aoi_treecover = None
    aoi_treecover_profile = None
    if treecover_path:
        aoi_treecover, aoi_treecover_profile = read_masked_layer(treecover_path, viewer_aoi)
    raise_if_cancelled(should_cancel)

    report(progress, "analysis", "Computing loss histogram")
    area_ha = pixel_area_ha(loss_profile["transform"], loss_profile.get("crs"), sample.lat)
    valid_loss = loss[(loss > 0) & (loss <= HANSEN_MAX_LOSS_CODE)]
    loss_codes, counts = np.unique(valid_loss, return_counts=True)
    histogram = [
        {
            "year": 2000 + int(code),
            "pixels": int(count),
            "loss_area_ha": round(float(count) * area_ha, 4),
        }
        for code, count in zip(loss_codes.tolist(), counts.tolist(), strict=True)
    ]

    total_loss_area_ha = round(sum(item["loss_area_ha"] for item in histogram), 4)
    dominant = max(histogram, key=lambda item: item["loss_area_ha"], default=None)
    event_year = dominant["year"] if dominant else None
    dominant_area = float(dominant["loss_area_ha"]) if dominant else 0.0
    share = round(dominant_area / total_loss_area_ha, 4) if total_loss_area_ha > 0 else 0.0
    status = (
        "TOO_OLD"
        if event_year is not None and event_year < TOO_OLD_EVENT_YEAR_CUTOFF
        else status_for_loss(total_loss_area_ha, dominant_area, share)
    )

    analysis_id = uuid.uuid4().hex
    analysis = HansenAnalysis(
        analysis_id=analysis_id,
        sample_id=sample.sample_id,
        analysis_area_type="sample_plot",
        plot_size_m=DEFAULT_SAMPLE_PLOT_M,
        treecover_threshold=None,
        event_year=event_year,
        total_loss_area_ha=total_loss_area_ha,
        dominant_loss_area_ha=dominant_area,
        dominant_year_share=share,
        status=status,
        histogram_json=json.dumps(histogram, ensure_ascii=False, sort_keys=True),
    )
    db.add(analysis)

    mask_dir = FOREST_HANSEN_CACHE_DIR / "masks" / sample.sample_id / analysis_id
    report(progress, "analysis", "Writing Hansen masks")
    mask_specs = [
        ("all_loss", loss.astype(np.uint8), rgba_loss_year(loss), loss_profile),
        (
            "dominant_year",
            (loss == event_year - 2000).astype(np.uint8) if event_year else np.zeros_like(loss),
            rgba_binary(loss == event_year - 2000, (220, 70, 45)) if event_year else rgba_binary(loss, (220, 70, 45), 0),
            loss_profile,
        ),
        ("aoi_all_loss", aoi_loss.astype(np.uint8), rgba_loss_year(aoi_loss), aoi_loss_profile),
        (
            "aoi_dominant_year",
            (aoi_loss == event_year - 2000).astype(np.uint8) if event_year else np.zeros_like(aoi_loss),
            rgba_binary(aoi_loss == event_year - 2000, (220, 70, 45)) if event_year else rgba_binary(aoi_loss, (220, 70, 45), 0),
            aoi_loss_profile,
        ),
    ]
    if treecover is not None and treecover_profile is not None:
        mask_specs.append(
            ("treecover2000", treecover.astype(np.uint8), rgba_treecover(treecover), treecover_profile)
        )
    if aoi_treecover is not None and aoi_treecover_profile is not None:
        mask_specs.append(
            (
                "aoi_treecover2000",
                aoi_treecover.astype(np.uint8),
                rgba_treecover(aoi_treecover),
                aoi_treecover_profile,
            )
        )

    for mask_type, raster_data, png_data, profile in mask_specs:
        raise_if_cancelled(should_cancel)
        tif_path = mask_dir / f"{mask_type}.tif"
        png_path = tif_path.with_suffix(".png")
        layer_bbox = lonlat_bbox(
            profile["transform"],
            profile["width"],
            profile["height"],
            profile.get("crs"),
        )
        write_raster(tif_path, raster_data, profile)
        write_png(png_path, png_data)
        db.add(
            HansenMask(
                mask_id=uuid.uuid4().hex,
                sample_id=sample.sample_id,
                analysis_id=analysis_id,
                mask_type=mask_type,
                local_path=to_storage_path(tif_path) or str(tif_path),
                bbox_json=json.dumps(layer_bbox),
            )
        )

    event_sync = sync_hansen_events(db, sample, analysis)
    metrics = {
        "event_year": event_year,
        "total_loss_area_ha": total_loss_area_ha,
        "dominant_loss_area_ha": dominant_area,
        "dominant_year_share": share,
        "tile_id": tile_id,
        "include_treecover": include_treecover,
        "too_old_cutoff_year": TOO_OLD_EVENT_YEAR_CUTOFF,
        **apply_sample_multiple_event_flag(sample, histogram),
        "event_sync": event_sync,
    }
    upsert_hansen_status(db, sample.sample_id, status, metrics)
    db.commit()
    report(progress, "done", f"Hansen ready: {status}, event {event_year or 'n/a'}")
    return latest_hansen_payload(db, sample.sample_id) or {}
