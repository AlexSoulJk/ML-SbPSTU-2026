from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

_here = Path(__file__).resolve()
for _p in _here.parents:
    if (_p / "backend").exists():
        sys.path.insert(0, str(_p))
        break

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject
from scipy.ndimage import gaussian_filter, binary_dilation
from skimage.measure import label, regionprops
from sqlalchemy import select

from backend.config import FOREST_CHANGE_CACHE_DIR
from backend.forest.database import SessionLocal
from backend.forest.models import HansenAnalysis, SentinelDownload, HansenMask
from backend.forest.storage_paths import resolve_storage_path

CHANGE_MAP_DIR = FOREST_CHANGE_CACHE_DIR / "dnbr"
BAND_ORDER = ["B02", "B03", "B04", "B08", "B11", "B12", "SCL", "dataMask"]
SCL_BAD = {0, 1, 3, 8, 9, 10, 11}

CHANGE_THRESHOLD = -0.10
MIN_COMPONENT_PX = 20
HANSEN_OVERLAP_GOOD = 0.3
LIMIT_EVENTS: int | None = None


def read_bands(tif_path: Path) -> tuple[dict[str, np.ndarray], dict]:
    with rasterio.open(tif_path) as src:
        bands = {name: src.read(i + 1).astype("float32") for i, name in enumerate(BAND_ORDER)}
        meta = {"transform": src.transform, "crs": src.crs}
    return bands, meta


def resample_hansen(hansen, hansen_meta, sentinel_meta, target_shape):
    out = np.zeros(target_shape, dtype="uint8")
    reproject(source=hansen.astype("uint8"), destination=out, src_transform=hansen_meta["transform"],
              src_crs=hansen_meta["crs"],
              dst_transform=sentinel_meta["transform"], dst_crs=sentinel_meta["crs"], resampling=Resampling.nearest)
    return out


def scene_datetime(download: SentinelDownload) -> datetime | None:
    try:
        md = json.loads(download.metadata_json or "{}")
        dt = (md.get("item") or {}).get("datetime")
        if not dt: return None
        return datetime.fromisoformat(dt.replace("Z", "+00:00")).replace(tzinfo=None)
    except Exception:
        return None


def aggregate_period(db, sample_id: str, event_year: int, is_pre: bool):
    # Ищем PRE в прошлом году (до 30 июня года события), POST - в следующем (с 1 июля года события)
    if is_pre:
        from_date = datetime(event_year - 1, 1, 1)
        to_date = datetime(event_year, 6, 30)
    else:
        from_date = datetime(event_year, 7, 1)
        to_date = datetime(event_year + 1, 12, 31)

    downloads = list(db.scalars(select(SentinelDownload).where(SentinelDownload.sample_id == sample_id)))
    candidates = []

    for d in downloads:
        dt = scene_datetime(d)
        if not dt or not (from_date <= dt <= to_date): continue
        # Сортируем по близости к середине года события
        event_center = datetime(event_year, 7, 1)
        candidates.append((abs((dt - event_center).days), dt, d))

    if not candidates: return None, None, None, []
    candidates.sort(key=lambda x: x[0])
    selected = candidates[:5]

    nbr_stack, mask_stack, meta, used = [], [], None, []
    for dist, dt, d in selected:
        tif_path = resolve_storage_path(d.local_path)
        if not tif_path.exists(): continue
        try:
            bands, m = read_bands(tif_path)
            b08, b12 = bands["B08"], bands["B12"]
            denom = b08 + b12
            valid_d = denom != 0
            nbr = np.where(valid_d, (b08 - b12) / np.where(valid_d, denom, 1), np.nan)
            scl = bands["SCL"].astype("int32")
            mask = (bands["dataMask"] > 0) & ~np.isin(scl, list(SCL_BAD)) & valid_d
            if mask.mean() < 0.3: continue
            nbr_stack.append(nbr)
            mask_stack.append(mask)
            meta = m
            used.append({"download_id": d.download_id, "datetime": dt.strftime("%Y-%m-%d")})
        except Exception:
            continue

    if not nbr_stack: return None, None, None, []

    nbr_arr = np.stack(nbr_stack)
    mask_arr = np.stack(mask_stack)
    nbr_arr_masked = np.where(mask_arr, nbr_arr, np.nan)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        nbr_median = np.nanmedian(nbr_arr_masked, axis=0)
    return nbr_median, mask_arr.any(axis=0), meta, used


def analyze_event(db, sample_id: str, event_year: int) -> dict | None:
    nbr_pre, mask_pre, meta, used_pre = aggregate_period(db, sample_id, event_year, is_pre=True)
    nbr_post, mask_post, meta_post, used_post = aggregate_period(db, sample_id, event_year, is_pre=False)

    if nbr_pre is None:
        print(f"  [skip] {sample_id[:8]} ({event_year}): нет PRE снимков")
        return None
    if nbr_post is None:
        print(f"  [skip] {sample_id[:8]} ({event_year}): нет POST снимков")
        return None

    if nbr_pre.shape != nbr_post.shape:
        h, w = min(nbr_pre.shape[0], nbr_post.shape[0]), min(nbr_pre.shape[1], nbr_post.shape[1])
        nbr_pre, nbr_post = nbr_pre[:h, :w], nbr_post[:h, :w]
        mask_pre, mask_post = mask_pre[:h, :w], mask_post[:h, :w]

    both_valid = mask_pre & mask_post
    dnbr = np.where(both_valid, nbr_post - nbr_pre, np.nan)

    # Исправление: берем медиану по валидным пикселям, а не по NaN
    valid_dnbr = dnbr[both_valid]
    background = float(np.nanmedian(valid_dnbr)) if valid_dnbr.size > 0 else 0.0
    dnbr_norm = dnbr - background

    mask_row = db.scalar(
        select(HansenMask)
        .where(HansenMask.sample_id == sample_id)
        .where(HansenMask.mask_type.in_(["lossyear", "dominant_year"]))
        .order_by(HansenMask.mask_type.desc())
    )

    if not mask_row:
        print(f"  [warn] {sample_id[:8]} ({event_year}): нет маски Hansen, считаем на всей площади")
        hansen_resampled = np.ones(dnbr.shape, dtype="uint8")
    else:
        with rasterio.open(resolve_storage_path(mask_row.local_path)) as src:
            hansen_resampled = resample_hansen(src.read(1), {"transform": src.transform, "crs": src.crs}, meta_post,
                                               dnbr.shape)

    hansen_buffered = binary_dilation(hansen_resampled > 0, iterations=2)
    dnbr_smooth = gaussian_filter(dnbr_norm, sigma=1.5)
    change_mask = (dnbr_smooth < CHANGE_THRESHOLD) & np.isfinite(dnbr_smooth)

    labeled = label(change_mask, connectivity=2)
    props = regionprops(labeled)

    components = []
    n_matched = 0
    for p in props:
        if p.area < MIN_COMPONENT_PX: continue
        comp_mask = (labeled == p.label)
        overlap_frac = (comp_mask & hansen_buffered).sum() / p.area
        is_matched = overlap_frac >= HANSEN_OVERLAP_GOOD
        if is_matched: n_matched += 1

        components.append({
            "area_ha": float(p.area * 100 / 10_000),
            "median_dnbr": float(np.median(dnbr[comp_mask])),
            "hansen_overlap_frac": round(float(overlap_frac), 3),
            "matched": bool(is_matched),
            "compactness": round(float(4 * np.pi * p.area / max(p.perimeter, 1e-6) ** 2), 3),
            "rectangularity": round(float(p.area / max((p.bbox[2] - p.bbox[0]) * (p.bbox[3] - p.bbox[1]), 1)), 3),
            "solidity": round(float(p.solidity), 3),
        })

    return {
        "sample_id": sample_id, "event_year": event_year,
        "n_components": len(components), "n_matched": n_matched,
        "matched_area_ha": sum(c["area_ha"] for c in components if c["matched"]),
        "components": components,
    }


def main():
    CHANGE_MAP_DIR.mkdir(parents=True, exist_ok=True)
    with SessionLocal() as db:
        rows = []
        for a in db.scalars(select(HansenAnalysis)):
            hist = json.loads(a.histogram_json or "[]")
            for h in hist:
                year = int(h["year"])
                if h.get("loss_area_ha", 0) > 0 and year >= 2016:  # Фильтр >= 2016
                    rows.append((a.sample_id, year))

        events = list(set(rows))
        if LIMIT_EVENTS: events = events[:LIMIT_EVENTS]

        print(f"Обрабатываю {len(events)} событий...")
        for i, (sid, year) in enumerate(events, 1):
            try:
                res = analyze_event(db, sid, year)
                if res:
                    out_dir = CHANGE_MAP_DIR / sid
                    out_dir.mkdir(parents=True, exist_ok=True)
                    (out_dir / f"changes_localized_{year}.json").write_text(
                        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
                    print(
                        f"  [ok] {sid[:8]} ({year}): matched={res['n_matched']}, area={res['matched_area_ha']:.1f} га")
            except Exception as e:
                print(f"  [fail] {sid[:8]} ({year}): {e}")
            if i % 20 == 0: print(f"  обработано {i}/{len(events)}")


if __name__ == "__main__":
    main()