from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from ResearchTool.backend.forest.candidate_pipeline_v2 import (
    build_candidate_pipeline_plan,
    materialize_candidate_pipeline_plan,
    pipeline_sample_payload,
)
from ResearchTool.backend.forest.db_sync_service import apply_operation, compare_portable_tables
from ResearchTool.backend.forest.models import (
    Base,
    CandidatePreparationRun,
    ExpertEventPartition,
    PreparedEvent,
    PreparedEventLabel,
    PreparedEventMember,
    PreparedEventMergeReview,
    PreparedEventReview,
    PreparedEventReviewRevision,
    Sample,
    SampleEvent,
    HansenAnalysis,
    HansenMask,
)
from ResearchTool.backend.forest.pipeline_review_service import (
    save_expert_partition,
    save_prepared_event_merge_review,
    save_prepared_event_review,
)


def seed_two_year_sample(db: Session, raster_path: Path) -> None:
    sample = Sample(
        sample_id="sample-c",
        source_file="test",
        source_format="HANSEN_MINING",
        source_id="sample-c",
        lat=55.0,
        lon=37.0,
        driver_primary="Logging",
        raw_properties_json="{}",
    )
    analysis = HansenAnalysis(
        analysis_id="analysis-c",
        sample_id=sample.sample_id,
        analysis_area_type="candidate_aoi",
        plot_size_m=200.0,
        event_year=2020,
        total_loss_area_ha=1.16,
        dominant_loss_area_ha=1.0,
        dominant_year_share=1.0 / 1.16,
        status="READY",
        histogram_json=json.dumps(
            [
                {"year": 2020, "pixels": 100, "loss_area_ha": 1.0},
                {"year": 2021, "pixels": 16, "loss_area_ha": 0.16},
            ]
        ),
    )
    db.add(sample)
    db.add(analysis)
    db.add_all(
        [
            SampleEvent(
                event_id="event-2020",
                sample_id=sample.sample_id,
                event_year=2020,
                source="HANSEN",
                source_analysis_id=analysis.analysis_id,
                loss_area_ha=1.0,
                loss_share=1.0 / 1.16,
                is_dominant=True,
                metadata_json=json.dumps({"pixels": 100}),
            ),
            SampleEvent(
                event_id="event-2021",
                sample_id=sample.sample_id,
                event_year=2021,
                source="HANSEN",
                source_analysis_id=analysis.analysis_id,
                loss_area_ha=0.16,
                loss_share=0.16 / 1.16,
                is_dominant=False,
                metadata_json=json.dumps({"pixels": 16}),
            ),
        ]
    )
    db.add(
        HansenMask(
            mask_id="mask-c",
            sample_id=sample.sample_id,
            analysis_id=analysis.analysis_id,
            mask_type="aoi_all_loss",
            local_path=str(raster_path),
            bbox_json="[0, 0, 200, 200]",
        )
    )
    db.commit()


def write_touching_raster(path: Path) -> None:
    data = np.zeros((20, 20), dtype=np.uint8)
    data[5:15, 5:15] = 20
    data[15:19, 8:12] = 21
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=20,
        height=20,
        count=1,
        dtype="uint8",
        crs="EPSG:3857",
        transform=from_origin(0.0, 200.0, 10.0, 10.0),
        nodata=0,
    ) as dataset:
        dataset.write(data, 1)


class StageCTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.db_path = self.root / "stage_c.sqlite"
        self.raster_path = self.root / "aoi_all_loss.tif"
        write_touching_raster(self.raster_path)
        self.engine = create_engine(f"sqlite:///{self.db_path.as_posix()}", future=True)
        Base.metadata.create_all(self.engine)
        self.SessionLocal = sessionmaker(bind=self.engine, future=True)

    def tearDown(self) -> None:
        self.engine.dispose()
        self.temp_dir.cleanup()

    def test_graph_rule_materialization_and_model_matrix(self) -> None:
        with self.SessionLocal() as db:
            seed_two_year_sample(db, self.raster_path)
            before = [
                (row.event_id, row.event_year, row.loss_area_ha, row.metadata_json)
                for row in db.scalars(select(SampleEvent).order_by(SampleEvent.event_id))
            ]
            plan = build_candidate_pipeline_plan(db, sample_ids=["sample-c"])
            self.assertEqual(plan["summary"]["source_events"], 2)
            self.assertEqual(plan["summary"]["prepared_events"], 1)
            self.assertEqual(plan["summary"]["multi_year_prepared_events"], 1)
            proposed = plan["prepared_events"][0]
            self.assertEqual(proposed["dominant_year"], 2020)
            self.assertEqual(proposed["hansen_years"], [2020, 2021])
            roles = {row["event_year"]: row["candidate_role"] for row in proposed["members"]}
            self.assertEqual(roles[2020], "DOMINANT")
            self.assertEqual(roles[2021], "LIKELY_TEMPORAL_TAIL")
            self.assertTrue(
                proposed["aggregate_features"]["merge_edges"][0]["touch_after_1px_dilation"]
            )

            first = materialize_candidate_pipeline_plan(db, plan)
            second = materialize_candidate_pipeline_plan(db, plan)
            self.assertEqual(first["created_preparation_runs"], 1)
            self.assertEqual(first["created_prepared_events"], 1)
            self.assertEqual(first["created_prepared_event_members"], 2)
            self.assertEqual(second["created_preparation_runs"], 0)
            self.assertEqual(second["created_prepared_events"], 0)
            self.assertEqual(second["created_prepared_event_members"], 0)

            prepared_id = proposed["prepared_event_id"]
            for model in ("REMOTECLIP_LOGREG", "XGBOOST"):
                for version in ("legacy_v1", "v2"):
                    db.add(
                        PreparedEventLabel(
                            label_id=f"{model}-{version}",
                            prepared_event_id=prepared_id,
                            sample_id="sample-c",
                            source_type="MODEL",
                            source_name=model,
                            source_version=version,
                            artifact_hash=("a" if model == "XGBOOST" else "b") * 64,
                            label="Logging",
                            confidence=0.8,
                            probabilities_json='{"Logging":0.8,"Wildfire":0.2}',
                            input_fingerprint=f"input-{model}-{version}",
                        )
                    )
            db.commit()
            payload = pipeline_sample_payload(db, plan["run"]["run_id"], "sample-c")
            matrix = payload["pipeline_partition"][0]["model_matrix"]
            self.assertIsNotNone(matrix["REMOTECLIP_LOGREG"]["legacy_v1"])
            self.assertIsNotNone(matrix["REMOTECLIP_LOGREG"]["v2"])
            self.assertIsNotNone(matrix["XGBOOST"]["legacy_v1"])
            self.assertIsNotNone(matrix["XGBOOST"]["v2"])
            after = [
                (row.event_id, row.event_year, row.loss_area_ha, row.metadata_json)
                for row in db.scalars(select(SampleEvent).order_by(SampleEvent.event_id))
            ]
            self.assertEqual(before, after)

    def test_plan_uses_canonical_hansen_mask_when_database_path_is_stale(self) -> None:
        cache_root = self.root / "hansen-cache"
        canonical_path = (
            cache_root
            / "masks"
            / "sample-c"
            / "analysis-c"
            / "aoi_all_loss.tif"
        )
        canonical_path.parent.mkdir(parents=True)
        write_touching_raster(canonical_path)
        stale_path = self.root / "removed-analysis" / "aoi_all_loss.tif"

        with self.SessionLocal() as db:
            seed_two_year_sample(db, stale_path)
            with patch(
                "ResearchTool.backend.forest.hansen_service.FOREST_HANSEN_CACHE_DIR",
                cache_root,
            ):
                plan = build_candidate_pipeline_plan(db, sample_ids=["sample-c"])

            self.assertEqual(plan["summary"]["geometry_failures"], 0)
            self.assertEqual(plan["samples"][0]["geometry_status"], "READY")
            self.assertIsNone(plan["samples"][0]["geometry_error"])
            self.assertIsNotNone(plan["samples"][0]["mask"]["fingerprint"])

    def test_reviews_expert_partition_and_append_only_history(self) -> None:
        with self.SessionLocal() as db:
            seed_two_year_sample(db, self.raster_path)
            plan = build_candidate_pipeline_plan(db, sample_ids=["sample-c"])
            materialize_candidate_pipeline_plan(db, plan)
            prepared_id = plan["prepared_events"][0]["prepared_event_id"]

            partition = save_expert_partition(
                db,
                plan["run"]["run_id"],
                "sample-c",
                groups=[
                    {"source_event_ids": ["event-2020"], "dominant_year": 2020},
                    {"source_event_ids": ["event-2021"], "dominant_year": 2021},
                ],
                reviewer_name="tester",
                comment="split pipeline merge",
            )
            self.assertEqual(partition["revision"], 1)
            self.assertEqual(len(partition["groups"]), 2)
            with self.assertRaisesRegex(ValueError, "exactly"):
                save_expert_partition(
                    db,
                    plan["run"]["run_id"],
                    "sample-c",
                    groups=[
                        {"source_event_ids": ["event-2020"], "dominant_year": 2020}
                    ],
                    reviewer_name="tester",
                )

            save_prepared_event_merge_review(
                db,
                prepared_id,
                merge_status="REJECTED",
                partition_id=partition["partition_id"],
                reason_codes=["OVER_MERGED"],
                comment="two physical events",
                reviewer_name="tester",
            )
            save_prepared_event_review(
                db,
                prepared_id,
                review_status="REJECTED",
                reason_codes=["YEAR_MISMATCH", "EVENT_TOO_SMALL"],
                comment="invalid combined hypothesis",
                reviewer_name="tester",
            )
            save_prepared_event_review(
                db,
                prepared_id,
                review_status="VALID",
                event_class="Logging",
                comment="corrected after inspection",
                reviewer_name="tester",
            )
            self.assertEqual(db.get(PreparedEventReview, prepared_id).review_status, "VALID")
            self.assertEqual(
                len(
                    list(
                        db.scalars(
                            select(PreparedEventReviewRevision).where(
                                PreparedEventReviewRevision.prepared_event_id == prepared_id
                            )
                        )
                    )
                ),
                2,
            )
            self.assertEqual(
                db.get(PreparedEventMergeReview, prepared_id).partition_id,
                partition["partition_id"],
            )

    def test_db_sync_transfers_pipeline_rows_without_overwrite(self) -> None:
        incoming_path = self.root / "incoming.sqlite"
        incoming_engine = create_engine(
            f"sqlite:///{incoming_path.as_posix()}",
            future=True,
        )
        Base.metadata.create_all(incoming_engine)
        with Session(incoming_engine) as incoming_db:
            seed_two_year_sample(incoming_db, self.raster_path)
            plan = build_candidate_pipeline_plan(incoming_db, sample_ids=["sample-c"])
            materialize_candidate_pipeline_plan(incoming_db, plan)
            prepared_id = plan["prepared_events"][0]["prepared_event_id"]
            partition = save_expert_partition(
                incoming_db,
                plan["run"]["run_id"],
                "sample-c",
                groups=[
                    {"source_event_ids": ["event-2020"], "dominant_year": 2020},
                    {"source_event_ids": ["event-2021"], "dominant_year": 2021},
                ],
                reviewer_name="incoming",
            )
            save_prepared_event_review(
                incoming_db,
                prepared_id,
                review_status="VALID",
                event_class="Logging",
                reviewer_name="incoming",
            )
            save_prepared_event_merge_review(
                incoming_db,
                prepared_id,
                merge_status="REJECTED",
                partition_id=partition["partition_id"],
                reason_codes=["OVER_MERGED"],
                reviewer_name="incoming",
            )

        with self.SessionLocal() as local_db:
            seed_two_year_sample(local_db, self.raster_path)
            summary: dict[str, Counter] = defaultdict(Counter)
            operations: list[dict] = []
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
            safe = [row for row in operations if row["safe"]]
            entities = {row["entity"] for row in safe}
            self.assertIn("candidate_preparation_runs", entities)
            self.assertIn("prepared_events", entities)
            self.assertIn("prepared_event_reviews", entities)
            self.assertIn("expert_event_partitions", entities)
            self.assertIn("prepared_event_merge_reviews", entities)
            for operation in safe:
                apply_operation(local_db, operation)
            local_db.commit()

            self.assertEqual(
                len(list(local_db.scalars(select(CandidatePreparationRun)))),
                1,
            )
            self.assertEqual(len(list(local_db.scalars(select(PreparedEvent)))), 1)
            self.assertEqual(len(list(local_db.scalars(select(PreparedEventMember)))), 2)
            self.assertEqual(len(list(local_db.scalars(select(ExpertEventPartition)))), 1)
            self.assertEqual(len(list(local_db.scalars(select(PreparedEventReview)))), 1)
            self.assertEqual(len(list(local_db.scalars(select(PreparedEventMergeReview)))), 1)
        incoming_engine.dispose()


if __name__ == "__main__":
    unittest.main()
