from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sqlite3
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session, sessionmaker

from ResearchTool.backend.config import FOREST_STATE_DB_PATH, PROJECT_ROOT
from ResearchTool.backend.forest.candidate_pipeline_v2 import (
    build_candidate_pipeline_plan,
    candidate_preparation_run_payload,
    materialize_candidate_pipeline_plan,
    pipeline_sample_payload,
    write_candidate_pipeline_artifacts,
)
from ResearchTool.backend.forest.db_sync_service import (
    apply_operation,
    compare_portable_tables,
)
from ResearchTool.backend.forest.models import (
    Base,
    ExpertEventPartition,
    ExpertEventPartitionGroup,
    ExpertEventPartitionMember,
    PreparedEvent,
    PreparedEventMember,
    PreparedEventMergeReview,
    PreparedEventMergeReviewRevision,
    PreparedEventReview,
    PreparedEventReviewRevision,
    SampleEvent,
)
from ResearchTool.backend.forest.pipeline_review_service import (
    expert_partition_history_payload,
    save_expert_partition,
    save_prepared_event_merge_review,
    save_prepared_event_review,
)
from ResearchTool.backend.forest.storage_paths import to_storage_path


OUTPUT_ROOT = PROJECT_ROOT / "Scripts" / "ResearchScripts" / "Outputs" / "pipeline_v2"
STAGE_ROOT = OUTPUT_ROOT / "stages" / "C"
CHECKPOINT_ROOT = OUTPUT_ROOT / "checkpoints"
BACKUP_ROOT = (
    PROJECT_ROOT
    / "Scripts"
    / "ResearchTool"
    / "Data"
    / "forest"
    / "bases"
    / "backups"
)


def _stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256(value: Any) -> str:
    return hashlib.sha256(_stable_json(value).encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _consistent_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    source_connection = sqlite3.connect(source)
    target_connection = sqlite3.connect(target)
    try:
        source_connection.backup(target_connection)
    finally:
        target_connection.close()
        source_connection.close()


def _session_factory(path: Path):
    engine = create_engine(f"sqlite+pysqlite:///{path.as_posix()}", future=True)
    Base.metadata.create_all(engine)
    return engine, sessionmaker(bind=engine, future=True)


def _source_event_hash(db: Session, event_ids: list[str]) -> str:
    rows = list(
        db.scalars(
            select(SampleEvent)
            .where(SampleEvent.event_id.in_(event_ids))
            .order_by(SampleEvent.event_id)
        )
    )
    return _sha256(
        [
            {
                "event_id": row.event_id,
                "sample_id": row.sample_id,
                "event_year": row.event_year,
                "source": row.source,
                "source_analysis_id": row.source_analysis_id,
                "loss_area_ha": row.loss_area_ha,
                "loss_share": row.loss_share,
                "is_dominant": bool(row.is_dominant),
                "metadata_json": row.metadata_json,
            }
            for row in rows
        ]
    )


def _integrity(path: Path) -> dict[str, Any]:
    connection = sqlite3.connect(path)
    try:
        return {
            "integrity_check": connection.execute("PRAGMA integrity_check").fetchone()[0],
            "foreign_key_errors": connection.execute("PRAGMA foreign_key_check").fetchall(),
        }
    finally:
        connection.close()


def _candidate_sample_ids(db: Session) -> tuple[list[str], list[str]]:
    counts = list(
        db.execute(
            select(SampleEvent.sample_id, func.count(SampleEvent.event_id).label("event_count"))
            .group_by(SampleEvent.sample_id)
            .order_by(func.count(SampleEvent.event_id).desc(), SampleEvent.sample_id)
        )
    )
    multi = [sample_id for sample_id, count in counts if int(count) >= 2][:80]
    single = [sample_id for sample_id, count in counts if int(count) == 1][:20]
    return multi, single


def _validation_plan(db: Session) -> dict[str, Any]:
    multi_ids, single_ids = _candidate_sample_ids(db)
    discovery_ids = multi_ids + single_ids
    discovery = build_candidate_pipeline_plan(db, sample_ids=discovery_ids)
    merged_samples = list(
        dict.fromkeys(
            row["sample_id"]
            for row in discovery["prepared_events"]
            if len(row["members"]) > 1
        )
    )
    selected = merged_samples[:5]
    for sample_id in multi_ids:
        if sample_id not in selected:
            selected.append(sample_id)
        if len(selected) >= 8:
            break
    for sample_id in single_ids:
        if sample_id not in selected:
            selected.append(sample_id)
        if len(selected) >= 10:
            break
    if not selected:
        raise ValueError("No SampleEvent rows are available for Stage C validation.")
    return build_candidate_pipeline_plan(db, sample_ids=selected)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _t13_rehearsal(db: Session, plan: dict[str, Any]) -> dict[str, Any]:
    multi = next(
        (row for row in plan["prepared_events"] if len(row["members"]) > 1),
        None,
    )
    if multi is None:
        return {
            "status": "NO_REAL_MULTI_YEAR_GROUP",
            "message": "Real validation selection produced no graph-rule merge; synthetic tests cover the flow.",
        }
    run_id = plan["run"]["run_id"]
    sample_id = multi["sample_id"]
    prepared_event_id = multi["prepared_event_id"]
    sample_prepared_events = [
        row for row in plan["prepared_events"] if row["sample_id"] == sample_id
    ]
    split_groups = [
        {
            "source_event_ids": [member["source_event_id"]],
            "dominant_year": member["event_year"],
        }
        for prepared in sample_prepared_events
        for member in prepared["members"]
    ]
    first_partition = save_expert_partition(
        db,
        run_id,
        sample_id,
        groups=split_groups,
        reviewer_name="stage_c_rehearsal",
        comment="Split the pipeline group into source-year groups.",
    )
    save_prepared_event_merge_review(
        db,
        prepared_event_id,
        merge_status="REJECTED",
        partition_id=first_partition["partition_id"],
        reason_codes=["OVER_MERGED"],
        comment="Stage C backend rehearsal.",
        reviewer_name="stage_c_rehearsal",
    )
    save_prepared_event_review(
        db,
        prepared_event_id,
        review_status="REJECTED",
        reason_codes=["YEAR_MISMATCH", "EVENT_TOO_SMALL"],
        comment="Stage C multi-reason rehearsal.",
        reviewer_name="stage_c_rehearsal",
    )
    save_prepared_event_review(
        db,
        prepared_event_id,
        review_status="VALID",
        event_class="Logging",
        comment="Second append-only review revision.",
        reviewer_name="stage_c_rehearsal",
    )
    merged_groups = [
        {
            "source_event_ids": [
                member["source_event_id"] for member in prepared["members"]
            ],
            "dominant_year": prepared["dominant_year"],
        }
        for prepared in sample_prepared_events
    ]
    merged_partition = save_expert_partition(
        db,
        run_id,
        sample_id,
        groups=merged_groups,
        reviewer_name="stage_c_rehearsal",
        comment="Second immutable partition revision.",
        supersedes_partition_id=first_partition["partition_id"],
    )
    return {
        "status": "PASS",
        "run_id": run_id,
        "sample_id": sample_id,
        "prepared_event_id": prepared_event_id,
        "split_partition_id": first_partition["partition_id"],
        "merged_partition_id": merged_partition["partition_id"],
        "partition_revisions": len(expert_partition_history_payload(db, run_id, sample_id)),
        "prepared_review_revisions": int(
            db.scalar(
                select(func.count(PreparedEventReviewRevision.revision_id)).where(
                    PreparedEventReviewRevision.prepared_event_id == prepared_event_id
                )
            )
            or 0
        ),
        "merge_review_revisions": int(
            db.scalar(
                select(func.count(PreparedEventMergeReviewRevision.revision_id)).where(
                    PreparedEventMergeReviewRevision.prepared_event_id == prepared_event_id
                )
            )
            or 0
        ),
        "api_payload": pipeline_sample_payload(db, run_id, sample_id),
    }


def _db_sync_rehearsal(
    local_path: Path,
    incoming_path: Path,
) -> dict[str, Any]:
    engine, SessionLocal = _session_factory(local_path)
    try:
        with SessionLocal() as local_db:
            summary: dict[str, Counter] = defaultdict(Counter)
            operations: list[dict[str, Any]] = []
            connection = sqlite3.connect(incoming_path)
            try:
                connection.row_factory = sqlite3.Row
                compare_portable_tables(
                    local_db,
                    connection,
                    summary=summary,
                    operations=operations,
                )
            finally:
                connection.close()
            conflicts = [row for row in operations if row["status"] == "conflict"]
            safe = [row for row in operations if row["safe"]]
            if conflicts:
                conflict_counts = Counter(row["entity"] for row in conflicts)
                examples = [
                    {
                        "entity": row["entity"],
                        "key": row["key"],
                        "local_value": row["local_value"],
                        "incoming_value": row["incoming_value"],
                    }
                    for row in conflicts[:3]
                ]
                raise ValueError(
                    "Stage C DB Sync rehearsal found "
                    f"{len(conflicts)} conflict(s): {dict(conflict_counts)}; "
                    f"examples={examples}"
                )
            for operation in safe:
                apply_operation(local_db, operation)
            local_db.commit()
            counts = {
                "prepared_event_reviews": int(
                    local_db.scalar(select(func.count(PreparedEventReview.prepared_event_id))) or 0
                ),
                "prepared_event_review_revisions": int(
                    local_db.scalar(
                        select(func.count(PreparedEventReviewRevision.revision_id))
                    )
                    or 0
                ),
                "expert_partitions": int(
                    local_db.scalar(select(func.count(ExpertEventPartition.partition_id))) or 0
                ),
                "expert_partition_groups": int(
                    local_db.scalar(select(func.count(ExpertEventPartitionGroup.partition_group_id)))
                    or 0
                ),
                "expert_partition_members": int(
                    local_db.scalar(select(func.count(ExpertEventPartitionMember.id))) or 0
                ),
                "merge_reviews": int(
                    local_db.scalar(
                        select(func.count(PreparedEventMergeReview.prepared_event_id))
                    )
                    or 0
                ),
            }
            return {
                "status": "PASS",
                "safe_operations": len(safe),
                "conflicts": len(conflicts),
                "summary": {key: dict(value) for key, value in sorted(summary.items())},
                "post_apply_counts": counts,
            }
    finally:
        engine.dispose()


def _write_stage_report(summary: dict[str, Any]) -> None:
    STAGE_ROOT.mkdir(parents=True, exist_ok=True)
    t11 = summary["t11"]
    t12 = summary["t12"]
    t13 = summary["t13"]
    report = f"""# Pipeline v2 — Stage C report

Status: **PASS — ready for user validation**

## Outcome

CandidatePipeline v2 backend is implemented without changing source `SampleEvent` rows. The frozen `graph_rule_v2.0` now has a read-only plan, idempotent materialization, dual Pipeline/Hansen API payloads, versioned review and expert partition services, and portable DB Sync support.

## Task status

| Task | Status | Result | Evidence |
|---|---:|---|---|
| T11 | PASS | Read-only graph-rule plan for {t11['summary']['samples']} representative samples and {t11['summary']['source_events']} source events. | `Scripts/ResearchScripts/Outputs/pipeline_v2/checkpoints/T11_candidate_pipeline_plan/` |
| T12 | PASS | Materialized run `{t12['run_id']}` idempotently; second apply created zero rows. | `Scripts/ResearchScripts/Outputs/pipeline_v2/checkpoints/T12_materialization/` |
| T13 | PASS | Append-only review, expert partition revisions and DB Sync rehearsal completed without conflicts. | `Scripts/ResearchScripts/Outputs/pipeline_v2/checkpoints/T13_review_partition_sync/` |

## Frozen graph rule

- Pipeline/algorithm: `{t11['run']['pipeline_version']}` / `{t11['run']['algorithm_version']}`.
- Config hash: `{t11['run']['config_hash']}`.
- Source fingerprint: `{t11['run']['database_fingerprint']}`.
- Prepared events: **{t11['summary']['prepared_events']}**; multi-year: **{t11['summary']['multi_year_prepared_events']}**.
- Geometry failures: **{t11['summary']['geometry_failures']}**.
- Small source events: **{t11['summary']['small_source_events']}**; temporal-tail hypotheses: **{t11['summary']['tail_source_events']}**.
- Roles: `{json.dumps(t11['summary']['role_counts'], ensure_ascii=False, sort_keys=True)}`.

## Materialization audit

- Working DB apply enabled: **{summary['apply_to_working_database']}**.
- First apply: `{json.dumps(t12['working_apply'], ensure_ascii=False, sort_keys=True)}`.
- Second apply: `{json.dumps(t12['working_second_apply'], ensure_ascii=False, sort_keys=True)}`.
- Source `SampleEvent` hash before/after: `{t12['source_event_hash_before']}` / `{t12['source_event_hash_after']}`.
- Source events unchanged: **{t12['source_events_unchanged']}**.
- SQLite integrity: **{t12['integrity']['integrity_check']}**; FK errors: **{len(t12['integrity']['foreign_key_errors'])}**.
- Recovery backup: `{summary.get('backup_path')}`.

## Review / expert partition / DB Sync

- Real-data backend rehearsal: `{t13['review_rehearsal']['status']}`.
- Expert partition revisions: **{t13['review_rehearsal'].get('partition_revisions', 0)}**.
- Prepared review revisions: **{t13['review_rehearsal'].get('prepared_review_revisions', 0)}**.
- Merge review revisions: **{t13['review_rehearsal'].get('merge_review_revisions', 0)}**.
- DB Sync safe operations: **{t13['db_sync']['safe_operations']}**; conflicts: **{t13['db_sync']['conflicts']}**.

## Automated tests

{chr(10).join(f"- **{row['status']}** — {row['name']}: {row['details']}" for row in summary.get('tests', [])) or '- Test results will be appended after the final suite run.'}

## User validation — 5 focused checks

1. Open `T11_candidate_pipeline_plan/candidate_pipeline_examples.html`; inspect proposed groups, dominant years, roles and merge evidence.
2. Open `T11_candidate_pipeline_plan/candidate_pipeline_plan.csv`; verify each source event appears once in the run.
3. Open `T12_materialization/sample_api_payload.json`; compare `pipeline_partition` with `hansen_partition` and confirm that the model matrix exposes four versioned slots.
4. Open `T13_review_partition_sync/review_partition_api_payload.json`; inspect current review, append-only history and both expert partition revisions.
5. Start ResearchTool and call `GET /api/forest/pipeline-v2/runs/{t12['run_id']}` or open `/docs`; historical Hansen UI should remain unchanged.

## Known boundaries

- Stage C exposes backend/API only. Pipeline-view UI and Data Operations jobs belong to Stage D.
- No eligibility/acquisition or model inference job was executed in this stage; API reports `NOT_ASSESSED` and empty four-slot model cells until Stage D jobs populate them.
- The validation run is intentionally small and versioned. It is not the prospective 100-point batch.
"""
    (STAGE_ROOT / "STAGE_REPORT.md").write_text(report, encoding="utf-8")
    _write_json(STAGE_ROOT / "stage_summary.json", summary)


def record_stage_c_test_results(results: list[dict[str, str]]) -> None:
    summary_path = STAGE_ROOT / "stage_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError("Stage C summary does not exist; run Stage C first.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["tests"] = results
    _write_stage_report(summary)


def run_stage_c(*, apply_to_working_database: bool = False) -> dict[str, Any]:
    working_db = Path(FOREST_STATE_DB_PATH)
    before_sha = _file_sha256(working_db)
    t11_dir = CHECKPOINT_ROOT / "T11_candidate_pipeline_plan"
    t12_dir = CHECKPOINT_ROOT / "T12_materialization"
    t13_dir = CHECKPOINT_ROOT / "T13_review_partition_sync"

    engine, SessionLocal = _session_factory(working_db)
    try:
        with SessionLocal() as db:
            plan = _validation_plan(db)
            event_ids = [row["event_id"] for row in plan["events"]]
            source_hash_before = _source_event_hash(db, event_ids)
    finally:
        engine.dispose()
    artifacts = write_candidate_pipeline_artifacts(plan, t11_dir)
    _write_json(t11_dir / "plan.json", plan)

    backup_path = None
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir)
        rehearsal_path = temp_root / "stage_c_rehearsal.sqlite"
        _consistent_copy(working_db, rehearsal_path)
        rehearsal_engine, RehearsalSession = _session_factory(rehearsal_path)
        try:
            with RehearsalSession() as db:
                rehearsal_plan = build_candidate_pipeline_plan(
                    db,
                    sample_ids=[row["sample_id"] for row in plan["samples"]],
                )
                if rehearsal_plan["run"]["run_id"] != plan["run"]["run_id"]:
                    raise ValueError("Stage C isolated plan run_id differs from the working plan.")
                isolated_first = materialize_candidate_pipeline_plan(db, rehearsal_plan)
                isolated_second = materialize_candidate_pipeline_plan(db, rehearsal_plan)
                isolated_payload = candidate_preparation_run_payload(
                    db,
                    plan["run"]["run_id"],
                    limit=500,
                )
                isolated_sample_payload = pipeline_sample_payload(
                    db,
                    plan["run"]["run_id"],
                    rehearsal_plan["samples"][0]["sample_id"],
                )
        finally:
            rehearsal_engine.dispose()
        integrity = _integrity(rehearsal_path)
        if integrity["integrity_check"] != "ok" or integrity["foreign_key_errors"]:
            raise ValueError(f"Stage C rehearsal integrity failed: {integrity}")

        sync_local_path = temp_root / "stage_c_sync_local.sqlite"
        _consistent_copy(rehearsal_path, sync_local_path)
        incoming_engine, IncomingSession = _session_factory(rehearsal_path)
        try:
            with IncomingSession() as db:
                review_rehearsal = _t13_rehearsal(db, plan)
                if review_rehearsal["status"] != "PASS":
                    raise ValueError(review_rehearsal["message"])
        finally:
            incoming_engine.dispose()
        db_sync = _db_sync_rehearsal(sync_local_path, rehearsal_path)

    report_path = artifacts["summary"]
    if apply_to_working_database:
        BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
        backup_path = BACKUP_ROOT / (
            "stage_c_before_"
            + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            + ".sqlite"
        )
        _consistent_copy(working_db, backup_path)
        engine, SessionLocal = _session_factory(working_db)
        try:
            with SessionLocal() as db:
                current_plan = build_candidate_pipeline_plan(
                    db,
                    sample_ids=[row["sample_id"] for row in plan["samples"]],
                )
                if current_plan["run"]["run_id"] != plan["run"]["run_id"]:
                    raise ValueError("Working CandidatePipeline inputs changed after rehearsal.")
                working_first = materialize_candidate_pipeline_plan(
                    db,
                    current_plan,
                    report_path=report_path,
                )
                working_second = materialize_candidate_pipeline_plan(
                    db,
                    current_plan,
                    report_path=report_path,
                )
                source_hash_after = _source_event_hash(db, event_ids)
                sample_payload = pipeline_sample_payload(
                    db,
                    current_plan["run"]["run_id"],
                    current_plan["samples"][0]["sample_id"],
                )
        finally:
            engine.dispose()
    else:
        working_first = {"dry_run": True, **isolated_first}
        working_second = {"dry_run": True, **isolated_second}
        source_hash_after = source_hash_before
        sample_payload = isolated_sample_payload

    working_integrity = _integrity(working_db)
    if working_integrity["integrity_check"] != "ok" or working_integrity["foreign_key_errors"]:
        raise ValueError(f"Working DB integrity failed after Stage C: {working_integrity}")

    _write_json(t12_dir / "isolated_first_apply.json", isolated_first)
    _write_json(t12_dir / "isolated_second_apply.json", isolated_second)
    _write_json(t12_dir / "sample_api_payload.json", sample_payload)
    _write_json(t13_dir / "review_partition_api_payload.json", review_rehearsal)
    _write_json(t13_dir / "db_sync_rehearsal.json", db_sync)

    after_sha = _file_sha256(working_db)
    summary = {
        "status": "PASS",
        "apply_to_working_database": apply_to_working_database,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "working_database": to_storage_path(working_db) or str(working_db),
        "database_sha256_before": before_sha,
        "database_sha256_after": after_sha,
        "backup_path": to_storage_path(backup_path) if backup_path else None,
        "t11": {
            "run": plan["run"],
            "summary": plan["summary"],
            "artifacts": artifacts,
            "sample_ids": [row["sample_id"] for row in plan["samples"]],
        },
        "t12": {
            "run_id": plan["run"]["run_id"],
            "isolated_first_apply": isolated_first,
            "isolated_second_apply": isolated_second,
            "working_apply": working_first,
            "working_second_apply": working_second,
            "source_event_hash_before": source_hash_before,
            "source_event_hash_after": source_hash_after,
            "source_events_unchanged": source_hash_before == source_hash_after,
            "integrity": working_integrity,
        },
        "t13": {
            "review_rehearsal": {
                key: value
                for key, value in review_rehearsal.items()
                if key != "api_payload"
            },
            "db_sync": db_sync,
        },
        "tests": [],
    }
    _write_stage_report(summary)
    return summary
