from __future__ import annotations

import json
import re
import uuid
from collections import Counter
from typing import Any, Iterable

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from .models import (
    ExpertEventPartition,
    ExpertEventPartitionGroup,
    ExpertEventPartitionMember,
    PreparedEvent,
    PreparedEventLabel,
    PreparedEventMember,
    PreparedEventMergeReview,
    PreparedEventMergeReviewReason,
    PreparedEventMergeReviewRevision,
    PreparedEventReview,
    PreparedEventReviewReason,
    PreparedEventReviewRevision,
    SampleEvent,
    utc_now,
)
from .review_reason_service import EVENT_REVIEW_REASON_CODE_SET


PREPARED_REVIEW_STATUSES = {"DRAFT", "VALID", "UNCLEAR", "REJECTED"}
PREPARED_EVENT_CLASSES = {"Logging", "Wildfire", "Other"}
MERGE_REVIEW_STATUSES = {"ACCEPTED", "REJECTED", "UNCLEAR"}
MERGE_REASON_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")


def _stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _iso(value: Any) -> str | None:
    return value.isoformat() if value is not None else None


def _normalize_reasons(
    reason_codes: Iterable[str] | None,
    *,
    allowed: set[str] | None,
) -> list[str]:
    values = sorted(
        {
            str(value).strip().upper()
            for value in (reason_codes or [])
            if str(value).strip()
        }
    )
    if allowed is not None:
        unknown = sorted(set(values) - allowed)
        if unknown:
            raise ValueError(f"Unsupported review reason codes: {', '.join(unknown)}")
    else:
        invalid = [value for value in values if not MERGE_REASON_PATTERN.fullmatch(value)]
        if invalid:
            raise ValueError(f"Invalid merge reason codes: {', '.join(invalid)}")
    return values


def _replace_prepared_reasons(
    db: Session,
    prepared_event_id: str,
    reason_codes: list[str],
    reason_text: str | None,
) -> None:
    db.execute(
        delete(PreparedEventReviewReason).where(
            PreparedEventReviewReason.prepared_event_id == prepared_event_id
        )
    )
    for code in reason_codes:
        db.add(
            PreparedEventReviewReason(
                prepared_event_id=prepared_event_id,
                reason_code=code,
                reason_text=reason_text if code == "OTHER_INVALID" else None,
            )
        )


def _replace_merge_reasons(
    db: Session,
    prepared_event_id: str,
    reason_codes: list[str],
    reason_text: str | None,
) -> None:
    db.execute(
        delete(PreparedEventMergeReviewReason).where(
            PreparedEventMergeReviewReason.prepared_event_id == prepared_event_id
        )
    )
    for code in reason_codes:
        db.add(
            PreparedEventMergeReviewReason(
                prepared_event_id=prepared_event_id,
                reason_code=code,
                reason_text=reason_text if code in {"OTHER", "OTHER_INVALID"} else None,
            )
        )


def save_prepared_event_review(
    db: Session,
    prepared_event_id: str,
    *,
    review_status: str,
    event_class: str | None = None,
    accepted_label_id: str | None = None,
    reason_codes: Iterable[str] | None = None,
    reason_text: str | None = None,
    comment: str | None = None,
    reviewer_name: str | None = None,
) -> dict[str, Any]:
    prepared = db.get(PreparedEvent, prepared_event_id)
    if prepared is None:
        raise ValueError(f"PreparedEvent not found: {prepared_event_id}")
    status = review_status.strip().upper()
    if status not in PREPARED_REVIEW_STATUSES:
        raise ValueError(f"Unsupported PreparedEvent review status: {review_status}")
    if event_class is not None and event_class not in PREPARED_EVENT_CLASSES:
        raise ValueError(f"Unsupported PreparedEvent class: {event_class}")
    if status == "VALID" and event_class is None:
        raise ValueError("VALID PreparedEvent review requires event_class.")
    normalized_reasons = _normalize_reasons(
        reason_codes,
        allowed=set(EVENT_REVIEW_REASON_CODE_SET),
    )
    if status != "REJECTED" and normalized_reasons:
        raise ValueError("Structured rejection reasons are allowed only for REJECTED reviews.")
    if accepted_label_id:
        label = db.get(PreparedEventLabel, accepted_label_id)
        if label is None or label.prepared_event_id != prepared_event_id:
            raise ValueError("accepted_label_id does not belong to this PreparedEvent.")
        if event_class and label.label != event_class:
            raise ValueError("accepted label class differs from event_class.")

    current = db.get(PreparedEventReview, prepared_event_id)
    now = utc_now()
    if current is None:
        current = PreparedEventReview(
            prepared_event_id=prepared_event_id,
            review_status=status,
            created_at=now,
        )
        db.add(current)
    current.review_status = status
    current.event_class = event_class if status == "VALID" else None
    current.accepted_label_id = accepted_label_id if status == "VALID" else None
    current.comment = comment
    current.reviewer_name = reviewer_name
    current.updated_at = now
    _replace_prepared_reasons(
        db,
        prepared_event_id,
        normalized_reasons if status == "REJECTED" else [],
        reason_text,
    )
    db.add(
        PreparedEventReviewRevision(
            revision_id=uuid.uuid4().hex,
            prepared_event_id=prepared_event_id,
            reviewer_name=reviewer_name,
            review_status=status,
            event_class=current.event_class,
            reason_codes_json=_stable_json(normalized_reasons),
            review_comment=comment,
            accepted_label_id=current.accepted_label_id,
            created_at=now,
        )
    )
    db.commit()
    from .candidate_pipeline_v2 import pipeline_sample_payload

    return pipeline_sample_payload(db, prepared.run_id, prepared.sample_id)


def _expected_partition_events(
    db: Session,
    run_id: str,
    sample_id: str,
) -> dict[str, SampleEvent]:
    events = list(
        db.scalars(
            select(SampleEvent)
            .join(
                PreparedEventMember,
                PreparedEventMember.source_event_id == SampleEvent.event_id,
            )
            .join(
                PreparedEvent,
                PreparedEvent.prepared_event_id == PreparedEventMember.prepared_event_id,
            )
            .where(
                PreparedEvent.run_id == run_id,
                PreparedEvent.sample_id == sample_id,
            )
            .order_by(SampleEvent.event_year, SampleEvent.event_id)
        )
    )
    return {event.event_id: event for event in events}


def _partition_payload(db: Session, partition: ExpertEventPartition) -> dict[str, Any]:
    groups = list(
        db.scalars(
            select(ExpertEventPartitionGroup)
            .where(ExpertEventPartitionGroup.partition_id == partition.partition_id)
            .order_by(ExpertEventPartitionGroup.group_index)
        )
    )
    members = list(
        db.scalars(
            select(ExpertEventPartitionMember)
            .where(ExpertEventPartitionMember.partition_id == partition.partition_id)
            .order_by(
                ExpertEventPartitionMember.partition_group_id,
                ExpertEventPartitionMember.source_event_id,
            )
        )
    )
    members_by_group: dict[str, list[str]] = {}
    for member in members:
        members_by_group.setdefault(member.partition_group_id, []).append(
            member.source_event_id
        )
    return {
        "partition_id": partition.partition_id,
        "candidate_preparation_run_id": partition.candidate_preparation_run_id,
        "sample_id": partition.sample_id,
        "reviewer_name": partition.reviewer_name,
        "revision": partition.revision,
        "supersedes_partition_id": partition.supersedes_partition_id,
        "comment": partition.comment,
        "groups": [
            {
                "partition_group_id": group.partition_group_id,
                "group_index": group.group_index,
                "dominant_year": group.dominant_year,
                "source_event_ids": members_by_group.get(group.partition_group_id, []),
            }
            for group in groups
        ],
        "created_at": _iso(partition.created_at),
    }


def latest_expert_partition(
    db: Session,
    run_id: str,
    sample_id: str,
) -> ExpertEventPartition | None:
    return db.scalar(
        select(ExpertEventPartition)
        .where(
            ExpertEventPartition.candidate_preparation_run_id == run_id,
            ExpertEventPartition.sample_id == sample_id,
        )
        .order_by(
            ExpertEventPartition.revision.desc(),
            ExpertEventPartition.created_at.desc(),
        )
        .limit(1)
    )


def latest_expert_partition_payload(
    db: Session,
    run_id: str,
    sample_id: str,
) -> dict[str, Any] | None:
    partition = latest_expert_partition(db, run_id, sample_id)
    return _partition_payload(db, partition) if partition is not None else None


def expert_partition_history_payload(
    db: Session,
    run_id: str,
    sample_id: str,
) -> list[dict[str, Any]]:
    rows = list(
        db.scalars(
            select(ExpertEventPartition)
            .where(
                ExpertEventPartition.candidate_preparation_run_id == run_id,
                ExpertEventPartition.sample_id == sample_id,
            )
            .order_by(ExpertEventPartition.revision)
        )
    )
    return [_partition_payload(db, row) for row in rows]


def save_expert_partition(
    db: Session,
    run_id: str,
    sample_id: str,
    *,
    groups: list[dict[str, Any]],
    reviewer_name: str,
    comment: str | None = None,
    supersedes_partition_id: str | None = None,
) -> dict[str, Any]:
    expected = _expected_partition_events(db, run_id, sample_id)
    if not expected:
        raise ValueError("Preparation run does not contain source events for this sample.")
    if not groups:
        raise ValueError("Expert partition must contain at least one group.")
    all_ids: list[str] = []
    normalized_groups: list[dict[str, Any]] = []
    for index, group in enumerate(groups):
        source_ids = list(
            dict.fromkeys(
                str(value).strip()
                for value in group.get("source_event_ids", [])
                if str(value).strip()
            )
        )
        if not source_ids:
            raise ValueError(f"Expert partition group {index} is empty.")
        if len(source_ids) != len(group.get("source_event_ids", [])):
            raise ValueError(f"Expert partition group {index} contains duplicate events.")
        dominant_year = group.get("dominant_year")
        years = {expected[event_id].event_year for event_id in source_ids if event_id in expected}
        if dominant_year is not None and int(dominant_year) not in years:
            raise ValueError(
                f"Group {index} dominant_year must be one of its source event years."
            )
        normalized_groups.append(
            {
                "group_index": index,
                "dominant_year": int(dominant_year) if dominant_year is not None else None,
                "source_event_ids": source_ids,
            }
        )
        all_ids.extend(source_ids)
    duplicates = sorted(
        event_id for event_id, count in Counter(all_ids).items() if count > 1
    )
    if duplicates:
        raise ValueError(f"Source events occur in more than one expert group: {duplicates}")
    actual = set(all_ids)
    missing = sorted(set(expected) - actual)
    extra = sorted(actual - set(expected))
    if missing or extra:
        raise ValueError(
            f"Expert partition must cover source events exactly; missing={missing}, extra={extra}"
        )

    latest = latest_expert_partition(db, run_id, sample_id)
    if supersedes_partition_id and (
        latest is None or latest.partition_id != supersedes_partition_id
    ):
        raise ValueError("Expert partition revision conflict: latest partition changed.")
    revision = (latest.revision + 1) if latest is not None else 1
    partition = ExpertEventPartition(
        partition_id=uuid.uuid4().hex,
        candidate_preparation_run_id=run_id,
        sample_id=sample_id,
        reviewer_name=reviewer_name,
        revision=revision,
        supersedes_partition_id=latest.partition_id if latest is not None else None,
        comment=comment,
    )
    db.add(partition)
    db.flush()
    for group in normalized_groups:
        group_row = ExpertEventPartitionGroup(
            partition_group_id=uuid.uuid4().hex,
            partition_id=partition.partition_id,
            group_index=group["group_index"],
            dominant_year=group["dominant_year"],
        )
        db.add(group_row)
        db.flush()
        for source_event_id in group["source_event_ids"]:
            db.add(
                ExpertEventPartitionMember(
                    id=uuid.uuid4().hex,
                    partition_id=partition.partition_id,
                    partition_group_id=group_row.partition_group_id,
                    source_event_id=source_event_id,
                )
            )
    db.commit()
    return _partition_payload(db, partition)


def save_prepared_event_merge_review(
    db: Session,
    prepared_event_id: str,
    *,
    merge_status: str,
    partition_id: str | None = None,
    reason_codes: Iterable[str] | None = None,
    reason_text: str | None = None,
    comment: str | None = None,
    reviewer_name: str | None = None,
) -> dict[str, Any]:
    prepared = db.get(PreparedEvent, prepared_event_id)
    if prepared is None:
        raise ValueError(f"PreparedEvent not found: {prepared_event_id}")
    member_count = int(
        db.scalar(
            select(func.count(PreparedEventMember.member_id)).where(
                PreparedEventMember.prepared_event_id == prepared_event_id
            )
        )
        or 0
    )
    if member_count < 2:
        raise ValueError("Merge review is available only for multi-member PreparedEvent.")
    status = merge_status.strip().upper()
    if status not in MERGE_REVIEW_STATUSES:
        raise ValueError(f"Unsupported merge review status: {merge_status}")
    normalized_reasons = _normalize_reasons(reason_codes, allowed=None)
    partition = db.get(ExpertEventPartition, partition_id) if partition_id else None
    if status == "REJECTED":
        if partition is None:
            raise ValueError("REJECTED merge review requires an expert partition.")
        if (
            partition.candidate_preparation_run_id != prepared.run_id
            or partition.sample_id != prepared.sample_id
        ):
            raise ValueError("Expert partition does not belong to this run/sample.")
    elif partition_id is not None:
        raise ValueError("partition_id is allowed only for REJECTED merge reviews.")

    current = db.get(PreparedEventMergeReview, prepared_event_id)
    now = utc_now()
    if current is None:
        current = PreparedEventMergeReview(
            prepared_event_id=prepared_event_id,
            merge_status=status,
            created_at=now,
        )
        db.add(current)
    current.merge_status = status
    current.partition_id = partition.partition_id if partition is not None else None
    current.comment = comment
    current.reviewer_name = reviewer_name
    current.updated_at = now
    _replace_merge_reasons(
        db,
        prepared_event_id,
        normalized_reasons,
        reason_text,
    )
    db.add(
        PreparedEventMergeReviewRevision(
            revision_id=uuid.uuid4().hex,
            prepared_event_id=prepared_event_id,
            reviewer_name=reviewer_name,
            merge_status=status,
            reason_codes_json=_stable_json(normalized_reasons),
            review_comment=comment,
            partition_id=current.partition_id,
            created_at=now,
        )
    )
    db.commit()
    from .candidate_pipeline_v2 import pipeline_sample_payload

    return pipeline_sample_payload(db, prepared.run_id, prepared.sample_id)
