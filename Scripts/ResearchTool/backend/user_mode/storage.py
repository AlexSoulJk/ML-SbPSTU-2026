from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import Column, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Session


class UserBase(DeclarativeBase):
    pass


class UserAnalysis(UserBase):
    __tablename__ = "user_analyses"
    analysis_id = Column(String(32), primary_key=True)
    status = Column(String(32), nullable=False)
    created_at = Column(String(40), nullable=False)
    context_json = Column(Text, nullable=False)


class UserStore:
    def __init__(self, database_path: Path):
        self.database_path = database_path
        self.engine = create_engine(
            f"sqlite:///{database_path.as_posix()}",
            connect_args={"check_same_thread": False},
        )

    def initialize(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        UserBase.metadata.create_all(self.engine)

    def save_selection(self, context: dict) -> dict:
        context = {
            **context,
            "context_id": uuid.uuid4().hex,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "SELECTED",
        }
        with Session(self.engine) as db:
            db.add(UserAnalysis(
                analysis_id=context["context_id"], status=context["status"],
                created_at=context["created_at"],
                context_json=json.dumps(context, ensure_ascii=False),
            ))
            db.commit()
        return context

    def get(self, analysis_id: str) -> dict | None:
        with Session(self.engine) as db:
            row = db.get(UserAnalysis, analysis_id)
            return json.loads(row.context_json) if row else None

    def history(self, limit: int = 30) -> list[dict]:
        with Session(self.engine) as db:
            rows = db.scalars(select(UserAnalysis).order_by(
                UserAnalysis.created_at.desc(), UserAnalysis.analysis_id.desc(),
            ).limit(limit))
            return [json.loads(row.context_json) for row in rows]
