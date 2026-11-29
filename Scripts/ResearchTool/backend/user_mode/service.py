from __future__ import annotations

import json
import os
import re
from pathlib import Path

from ..forest.geometry import square_around_point
from ..forest.hansen_provider import tile_id_for_lonlat
from .runtime import RuntimeSettings


AOI_SIZE_M = 2000


def point_context(lon: float, lat: float) -> dict:
    geometry, bbox = square_around_point(lon, lat, AOI_SIZE_M)
    if bbox[2] - bbox[0] > 1:
        raise ValueError("Участок пересекает линию перемены дат. Выберите точку дальше от границы карты.")
    return {
        "schema_version": 1,
        "source": "user",
        "point": {"lat": lat, "lon": lon},
        "aoi": {"size_m": AOI_SIZE_M, "geometry": geometry, "bbox": bbox},
        "events": [],
        "result": None,
        "message": "Участок выбран.",
    }


def _artifact_check(root: Path, directory: str, artifact: str, producer: str) -> bool:
    folder = root / directory / "v2"
    try:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        return bool(
            isinstance(manifest, dict)
            and (folder / artifact).is_file()
            and manifest.get("producer_name") == producer
            and manifest.get("producer_version") == "v2"
        )
    except (OSError, ValueError):
        return False


def prepared_tiles(root: Path) -> dict[str, Path]:
    # Only source tiles: never scan masks/candidate previews as source data.
    result = {}
    for path in root.glob("*.tif"):
        match = re.search(r"(?:^|_)(\d{2}[NS]_\d{3}[EW])$", path.stem)
        if match and path.is_file():
            result[match.group(1)] = path
    return result


def resource_status(settings: RuntimeSettings, context: dict | None = None) -> dict:
    tiles = prepared_tiles(settings.hansen_dir)
    checks = [
        {"key": "remoteclip", "label": "Модель RemoteCLIP", "available": _artifact_check(
            settings.models_dir, "remoteclip_logreg", "classifier.joblib", "REMOTECLIP_LOGREG")},
        {"key": "xgboost", "label": "Модель XGBoost", "available": _artifact_check(
            settings.models_dir, "xgboost", "model.json", "XGBOOST")},
        {"key": "checkpoint", "label": "Веса обработки изображений", "available": settings.checkpoint.is_file()},
        {"key": "source_data", "label": "Подготовленные данные территории", "available": bool(tiles)},
        {"key": "satellite_access", "label": "Доступ к спутниковым данным", "available": bool(
            os.environ.get("CDSE_SH_CLIENT_ID") and os.environ.get("CDSE_SH_CLIENT_SECRET"))},
    ]
    coverage = None
    if context:
        west, south, east, north = context["aoi"]["bbox"]
        required = {tile_id_for_lonlat(lon, lat)
                    for lon in (west, east) for lat in (south, north)}
        coverage = required.issubset(tiles)
    return {
        "checks": checks,
        "resource_files_available": all(check["available"] for check in checks),
        "coverage_available": coverage,
        "analysis_enabled": False,
        "implementation_stage": "U1",
        "message": (
            "Для этого региона пока нет данных." if coverage is False
            else "Не все необходимые ресурсы доступны. Проверьте готовность сервера."
            if not all(check["available"] for check in checks) else ""
        ),
    }
