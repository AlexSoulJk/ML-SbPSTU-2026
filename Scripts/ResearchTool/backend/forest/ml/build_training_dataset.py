from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

_here = Path(__file__).resolve()
for _p in _here.parents:
    if (_p / "backend").exists():
        sys.path.insert(0, str(_p))
        break

import numpy as np
import pandas as pd
from sqlalchemy import select, text

from backend.config import FOREST_FEATURES_DIR, FOREST_CHANGE_CACHE_DIR
from backend.forest.database import SessionLocal, init_forest_database
from backend.forest.models import HansenAnalysis, Sample, SentinelDownload, HansenMask
from backend.forest.storage_paths import resolve_storage_path
from backend.forest.ml.hansen_shape_features import loss_shape_features
from backend.forest.ml.spectral_features import (
    stats_for_tif, median_feature_rows, pre_post_features_from_stats
)

VALID_LABEL = "Valid"
OUT_PARQUET = FOREST_FEATURES_DIR / "training_features_events.parquet"


def load_valid_ids(db) -> set[str]:
    rows = db.execute(text("SELECT DISTINCT sample_id FROM forest_manual_validations WHERE validation = :v"),
                      {"v": VALID_LABEL}).all()
    return {r[0] for r in rows}


def extract_events(db, valid_ids: set[str]) -> pd.DataFrame:
    rows = []
    for a in db.scalars(select(HansenAnalysis)):
        if a.sample_id not in valid_ids: continue
        hist = json.loads(a.histogram_json or "[]")
        for h in hist:
            year = int(h["year"])
            # Фильтр >= 2016
            if h.get("loss_area_ha", 0) > 0 and year >= 2016:
                rows.append({"sample_id": a.sample_id, "event_year": year})
    df = pd.DataFrame(rows).drop_duplicates()
    print(f"Всего уникальных событий (>=2016): {len(df)}")
    return df


def collect_hansen(db, events_df: pd.DataFrame) -> pd.DataFrame:
    samples = {s.sample_id: s for s in db.scalars(select(Sample))}
    latest: dict[str, HansenAnalysis] = {}
    for a in db.scalars(select(HansenAnalysis).order_by(HansenAnalysis.created_at)):
        latest[a.sample_id] = a

    rows = []
    for _, ev in events_df.iterrows():
        sid, year = ev["sample_id"], ev["event_year"]
        s, a = samples.get(sid), latest.get(sid)
        if not s or not a: continue

        hist = json.loads(a.histogram_json or "[]")
        plot_area_ha = (a.plot_size_m ** 2) / 10_000.0 if a.plot_size_m else 0.0

        total_loss = sum(h.get("loss_area_ha", 0) for h in hist)
        event_loss = next((h.get("loss_area_ha", 0) for h in hist if h["year"] == year), 0.0)

        loss_fraction = event_loss / plot_area_ha if plot_area_ha > 0 else 0.0
        dominant_share = event_loss / total_loss if total_loss > 0 else 0.0
        recent_ha = sum(h.get("loss_area_ha", 0) for h in hist if year - 5 <= h["year"] <= year)
        recent_fraction = recent_ha / plot_area_ha if plot_area_ha > 0 else 0.0

        rows.append({
            "sample_id": sid, "event_year": year,
            "lat": s.lat, "lon": s.lon, "driver_primary": s.driver_primary,
            "region": s.region, "source_file": s.source_file,
            "hansen_loss_fraction": round(loss_fraction, 4),
            "hansen_recent_loss_5y": round(recent_fraction, 4),
            "hansen_dominant_share": round(dominant_share, 4),
            "hansen_status": a.status,
        })
    return pd.DataFrame(rows)


def collect_spectral(db, events_df: pd.DataFrame) -> pd.DataFrame:
    downloads_by_sample = defaultdict(list)
    for d in db.scalars(select(SentinelDownload)):
        try:
            md = json.loads(d.metadata_json or "{}")
            dt_str = md.get("item", {}).get("datetime", "")
            if not dt_str: continue
            dt = datetime.fromisoformat(dt_str.replace("Z", "+00:00")).replace(tzinfo=None)
            downloads_by_sample[d.sample_id].append({"date": dt, "path": resolve_storage_path(d.local_path)})
        except Exception:
            continue

    rows = []
    for _, ev in events_df.iterrows():
        sid, year = ev["sample_id"], ev["event_year"]

        # Календарные окна PRE/POST
        if True:
            pre_start = datetime(year - 1, 1, 1)
            pre_end = datetime(year, 6, 30)
            post_start = datetime(year, 7, 1)
            post_end = datetime(year + 1, 12, 31)

        pre_stats, post_stats = [], []
        for dl in downloads_by_sample.get(sid, []):
            if pre_start <= dl["date"] <= pre_end:
                stats = stats_for_tif(dl["path"])
                if stats: pre_stats.append(stats)
            elif post_start <= dl["date"] <= post_end:
                stats = stats_for_tif(dl["path"])
                if stats: post_stats.append(stats)

        if not pre_stats or not post_stats: continue

        pre_med = median_feature_rows(pre_stats)
        post_med = median_feature_rows(post_stats)
        feats = pre_post_features_from_stats(pre_med, post_med)

        row = {"sample_id": sid, "event_year": year}
        row.update(feats)
        rows.append(row)

    return pd.DataFrame(rows)


def collect_hansen_shape(db, events_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, ev in events_df.iterrows():
        sid, year = ev["sample_id"], ev["event_year"]

        mask_row = db.scalar(
            select(HansenMask).where(HansenMask.sample_id == sid)
            .where(HansenMask.mask_type.in_(["lossyear", "dominant_year"]))
            .order_by(HansenMask.mask_type.desc())
        )
        if mask_row is None: continue

        path = resolve_storage_path(mask_row.local_path)
        feats = loss_shape_features(path, event_year=year, pixel_size_m=30.0)
        if feats:
            feats["sample_id"] = sid
            feats["event_year"] = year
            rows.append(feats)
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def collect_change_features(events_df: pd.DataFrame) -> pd.DataFrame:
    change_dir = FOREST_CHANGE_CACHE_DIR / "dnbr"
    rows = []
    default_row = {
        "chg_matched_area_ha": 0.0, "chg_max_matched_area_ha": 0.0,
        "chg_matched_dnbr_mean": np.nan, "chg_n_matched": 0,
        "chg_matched_overlap_mean": np.nan, "chg_matched_compactness_mean": np.nan,
        "chg_max_matched_compactness": np.nan, "chg_matched_rectangularity_mean": np.nan,
        "chg_max_matched_rectangularity": np.nan, "chg_matched_solidity_mean": np.nan
    }

    for _, ev in events_df.iterrows():
        sid, year = ev["sample_id"], ev["event_year"]
        json_path = change_dir / sid / f"changes_localized_{year}.json"

        if not json_path.exists():
            rows.append({"sample_id": sid, "event_year": year, **default_row})
            continue

        data = json.loads(json_path.read_text(encoding="utf-8"))
        matched = [c for c in data.get("components", []) if c["matched"]]

        if matched:
            comp_vals = [c.get("compactness", 0) for c in matched]
            rect_vals = [c.get("rectangularity", 0) for c in matched]
            sol_vals = [c.get("solidity", 0) for c in matched]
            max_area_idx = np.argmax([c["area_ha"] for c in matched])

            rows.append({
                "sample_id": sid, "event_year": year,
                "chg_matched_area_ha": data.get("matched_area_ha", 0.0),
                "chg_max_matched_area_ha": matched[max_area_idx]["area_ha"],
                "chg_matched_dnbr_mean": float(np.mean([c["median_dnbr"] for c in matched])),
                "chg_n_matched": len(matched),
                "chg_matched_overlap_mean": float(np.mean([c["hansen_overlap_frac"] for c in matched])),
                "chg_matched_compactness_mean": float(np.mean(comp_vals)),
                "chg_max_matched_compactness": comp_vals[max_area_idx],
                "chg_matched_rectangularity_mean": float(np.mean(rect_vals)),
                "chg_max_matched_rectangularity": rect_vals[max_area_idx],
                "chg_matched_solidity_mean": float(np.mean(sol_vals)),
            })
        else:
            rows.append({"sample_id": sid, "event_year": year, **default_row})

    return pd.DataFrame(rows)


def main() -> None:
    init_forest_database()
    FOREST_FEATURES_DIR.mkdir(parents=True, exist_ok=True)

    with SessionLocal() as db:
        valid_ids = load_valid_ids(db)
        if not valid_ids: return

        events = extract_events(db, valid_ids)
        if events.empty: return

        hansen = collect_hansen(db, events)
        spectral = collect_spectral(db, events)
        shape = collect_hansen_shape(db, events)
        change = collect_change_features(events)

        print(f"Hansen rows:   {len(hansen)}")
        print(f"Spectral rows: {len(spectral)}")
        print(f"Shape rows:    {len(shape)}")
        print(f"Change rows:   {len(change)}")

    # МЕРЖ ПО ДВУМ КЛЮЧАМ
    df = hansen.merge(spectral, on=["sample_id", "event_year"], how="inner")
    if not shape.empty: df = df.merge(shape, on=["sample_id", "event_year"], how="left")
    df = df.merge(change, on=["sample_id", "event_year"], how="left")

    print(f"Merged: {len(df)} rows, {len(df.columns)} cols")
    df.to_parquet(OUT_PARQUET, index=False)
    print(f"\n[ok] {OUT_PARQUET}")


if __name__ == "__main__":
    main()