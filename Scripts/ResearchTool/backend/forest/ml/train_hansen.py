from __future__ import annotations

import json
import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path

_here = Path(__file__).resolve()
for _p in _here.parents:
    if (_p / "backend").exists():
        sys.path.insert(0, str(_p))
        break

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from backend.config import FOREST_FEATURES_DIR, FOREST_MODELS_DIR
from backend.forest.storage_paths import to_storage_path

# === Конфиг ===
DATASET = FOREST_FEATURES_DIR / "training_features_events.parquet"

FEATURE_COLS = [
    "ndvi_median_rel", "nbr_median_rel", "ndmi_median_rel",
    "hansen_loss_fraction", "hansen_recent_loss_5y", "hansen_dominant_share",
]

MIN_CLASS_SIZE = 20
N_SPLITS = 5
ONLY_DRIVERS = ("Wildfire", "Logging")

# NEW: группировка CV по sample_id, а не по event_year.
# При event_year один и тот же участок попадал в train (2015) и test (2019),
# что давало утечку через повторные события на одной точке и завышало F1.
GROUP_COL = "sample_id"

# NEW: поднимаем версию, чтобы сохранить старый oof.csv (v1_event) для сравнения «до/после».
MODEL_VERSION = "v2_event_sampleid"
FEATURE_SCHEMA_VERSION = "xgboost_event_spectral_hansen_v2"

RANDOM_STATE = 42
BOOTSTRAP_RUNS = 2000  # NEW: для 95% CI по группам


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["hansen_dominant_share"])
    df = df[df["hansen_dominant_share"] > 0]
    if ONLY_DRIVERS:
        df = df[df["driver_primary"].isin(ONLY_DRIVERS)].copy()
    counts = df["driver_primary"].value_counts()
    rare = counts[counts < MIN_CLASS_SIZE].index.tolist()
    if rare:
        df = df.copy()
        df["driver_primary"] = df["driver_primary"].where(
            ~df["driver_primary"].isin(rare), other="Other"
        )
    return df.reset_index(drop=True)


def make_classifier(
    n_classes: int,
    variant: str = "default",
    **overrides,
) -> xgb.XGBClassifier:
    """NEW: `variant` позволяет быстро пробовать shallow/regularized конфиги.

    При N=221 строке `max_depth=4` может быть переобучен; `shallow` (depth=3, lr=0.03)
    обычно даёт меньший variance и почти тот же F1.
    """
    params = {
        "n_estimators": 400,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 3,
        "reg_lambda": 1.0,
        "tree_method": "hist",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    }
    if variant == "shallow":
        params.update({"max_depth": 3, "n_estimators": 600, "learning_rate": 0.03})
    elif variant == "regularized":
        params.update({"reg_lambda": 5.0, "min_child_weight": 5, "subsample": 0.7})
    params.update(overrides)

    if n_classes == 2:
        params.update({"objective": "binary:logistic", "eval_metric": "logloss"})
    else:
        params.update(
            {"objective": "multi:softprob", "num_class": n_classes, "eval_metric": "mlogloss"}
        )
    return xgb.XGBClassifier(**params)


def build_cv(df: pd.DataFrame, y: np.ndarray):
    """GroupKFold по GROUP_COL (по умолчанию sample_id).

    Оставляем GroupKFold (не StratifiedGroupKFold), чтобы числа были сравнимы
    с ablation-скриптами, которые уже посчитаны именно так.
    """
    groups = df[GROUP_COL].fillna("unknown").astype(str).values
    n_groups = pd.Series(groups).nunique()

    if n_groups < 2:
        cv = StratifiedKFold(
            n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
        )
        return cv, None, f"StratifiedKFold n_splits={N_SPLITS} (fallback: нет групп в {GROUP_COL})"

    n_splits = min(N_SPLITS, n_groups)
    return (
        GroupKFold(n_splits=n_splits),
        groups,
        f"GroupKFold по {GROUP_COL}, n_splits={n_splits}",
    )


def bootstrap_f1_ci(
    y: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    n_iter: int = BOOTSTRAP_RUNS,
    seed: int = RANDOM_STATE,
) -> tuple[float, float] | None:
    """NEW: кластерный bootstrap 95% CI F1-macro по группам (sample_id).

    Без этого нельзя отличить, например, +0.009 (BASE+CHG vs BASE)
    от шума на 221 строке.
    """
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    if len(unique_groups) < 2:
        return None

    # Предвычисляем индексы строк по группам, чтобы не делать np.where на каждой итерации.
    group_to_idx = {g: np.where(groups == g)[0] for g in unique_groups}

    scores: list[float] = []
    for _ in range(n_iter):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([group_to_idx[g] for g in sampled])
        if len(np.unique(y[idx])) < 2:
            continue
        scores.append(f1_score(y[idx], y_pred[idx], average="macro", zero_division=0))

    if not scores:
        return None
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def main() -> None:
    df = pd.read_parquet(DATASET)
    df = prepare(df)

    feats = [c for c in FEATURE_COLS if c in df.columns]
    X = df[feats].copy()
    medians = X.median(numeric_only=True)
    X = X.fillna(medians).fillna(0.0).reset_index(drop=True)

    le = LabelEncoder()
    y = le.fit_transform(df["driver_primary"])
    class_names = list(le.classes_)
    n_classes = len(class_names)

    # NEW: sanity-check групп. При sample_id ожидаем ~140 групп и ~81 мульти-ивентной точки
    # (должно совпадать с multi_event_hansen_research.ipynb).
    group_series = df[GROUP_COL].fillna("unknown").astype(str)
    group_sizes = group_series.value_counts()
    n_multi = int((group_sizes > 1).sum())
    print(
        f"Строк: {len(df)}, классов: {n_classes}, "
        f"групп ({GROUP_COL}): {len(group_sizes)}, мульти-ивентных: {n_multi}"
    )

    cv, groups, cv_desc = build_cv(df, y)
    print(f"CV: {cv_desc}")

    oof = np.empty(len(df), dtype=int)
    oof_proba = np.zeros((len(df), n_classes))
    fold_f1: list[float] = []  # NEW: per-fold F1 для оценки дисперсии

    split_iter = cv.split(X, y, groups) if groups is not None else cv.split(X, y)
    for fold, (tr, va) in enumerate(split_iter):
        model = make_classifier(n_classes)
        model.fit(X.iloc[tr], y[tr])
        proba = model.predict_proba(X.iloc[va])
        oof[va] = np.argmax(proba, axis=1)
        oof_proba[va] = proba
        fold_f1.append(f1_score(y[va], oof[va], average="macro", zero_division=0))
        print(f"  fold {fold}: F1-macro = {fold_f1[-1]:.3f}")

    print(classification_report(y, oof, target_names=class_names, digits=3, zero_division=0))

    f1m = float(f1_score(y, oof, average="macro", zero_division=0))
    f1_mean = float(np.mean(fold_f1))
    f1_std = float(np.std(fold_f1))
    print(f"F1-macro (OOF):    {f1m:.3f}")
    print(f"F1-macro per fold: {[round(v, 3) for v in fold_f1]}")
    print(f"F1-macro mean±std: {f1_mean:.3f} ± {f1_std:.3f}")

    # NEW: bootstrap 95% CI по группам
    ci = (
        bootstrap_f1_ci(y, oof, group_series.values)
        if groups is not None
        else None
    )
    if ci is not None:
        print(
            f"F1-macro 95% CI (bootstrap {BOOTSTRAP_RUNS}×, cluster={GROUP_COL}): "
            f"[{ci[0]:.3f}, {ci[1]:.3f}]"
        )
    else:
        print("Bootstrap CI: пропущено (слишком мало групп или один класс в ресемплах)")

    # Обучение финальной модели на всех данных
    final = make_classifier(n_classes)
    final.fit(X, y)

    model_dir = FOREST_MODELS_DIR / "xgboost" / MODEL_VERSION
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.json"
    final.save_model(model_path)

    metrics = {
        "model_version": MODEL_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "group_col": GROUP_COL,  # NEW: прозрачность для воспроизводимости
        "dataset": str(to_storage_path(DATASET)),
        "dataset_sha256": file_sha256(DATASET),
        "n_samples": int(len(df)),
        "n_features": int(len(feats)),
        "n_classes": int(n_classes),
        "class_names": class_names,
        "n_groups": int(len(group_sizes)),
        "n_multi_event_groups": n_multi,
        "features": feats,
        "cv_description": cv_desc,
        "f1_macro_oof": f1m,
        "f1_macro_per_fold": [float(v) for v in fold_f1],
        "f1_macro_mean": f1_mean,
        "f1_macro_std": f1_std,
    }
    if ci is not None:
        metrics["f1_macro_ci95"] = [float(ci[0]), float(ci[1])]
    (model_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # NEW: OOF с вероятностями — нужно для ансамбля с RemoteCLIP, ROC/PR и калибровки.
    oof_df = pd.DataFrame(
        {
            "sample_id": df["sample_id"].values,
            "event_year": df["event_year"].values,
            "y_true": [class_names[i] for i in y],
            "y_pred": [class_names[i] for i in oof],
        }
    )
    for i, cls in enumerate(class_names):
        oof_df[f"proba_{cls}"] = oof_proba[:, i]
    oof_df.to_csv(model_dir / "oof.csv", index=False, encoding="utf-8-sig")

    cm = confusion_matrix(y, oof)
    print("\nConfusion matrix (rows=true, cols=pred):")
    print(pd.DataFrame(cm, index=class_names, columns=class_names).to_string())

    print(f"\n[ok] Модель, метрики и OOF сохранены в {model_dir}")


if __name__ == "__main__":
    main()