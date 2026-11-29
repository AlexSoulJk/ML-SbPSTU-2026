from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ..config import FOREST_HANSEN_CACHE_DIR, FOREST_MODELS_DIR, FOREST_STATE_DB_PATH, PROJECT_ROOT, load_dotenv


def configured_path(name: str, default: Path) -> Path:
    path = Path(os.environ.get(name) or default)
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


@dataclass(frozen=True)
class RuntimeSettings:
    profile: str
    data_dir: Path
    cache_dir: Path
    models_dir: Path
    hansen_dir: Path
    checkpoint: Path

    @property
    def research_enabled(self) -> bool:
        return self.profile == "local"

    @property
    def database_path(self) -> Path:
        return self.data_dir / "user.sqlite"

    @classmethod
    def from_environment(cls) -> "RuntimeSettings":
        load_dotenv()
        profile = os.environ.get("RESEARCH_TOOL_PROFILE", "local").strip().lower()
        if profile not in {"local", "user"}:
            raise ValueError("RESEARCH_TOOL_PROFILE must be local or user")
        data_dir = configured_path("FOREST_USER_DATA_DIR", PROJECT_ROOT / "Scripts/ResearchTool/Data/user")
        settings = cls(
            profile=profile,
            data_dir=data_dir,
            cache_dir=configured_path("FOREST_USER_CACHE_DIR", data_dir / "cache"),
            models_dir=configured_path("FOREST_USER_MODELS_DIR", FOREST_MODELS_DIR),
            hansen_dir=configured_path("FOREST_USER_HANSEN_DIR", FOREST_HANSEN_CACHE_DIR / "GFC-2025-v1.13/lossyear"),
            checkpoint=configured_path(
                "REMOTECLIP_CHECKPOINT",
                PROJECT_ROOT / "checkpoints/models--chendelong--RemoteCLIP/snapshots/bf1d8a3ccf2ddbf7c875705e46373bfe542bce38/RemoteCLIP-ViT-B-32.pt",
            ),
        )
        # An invalid override must never point the user store at the research DB.
        if settings.database_path.resolve() == FOREST_STATE_DB_PATH.resolve():
            raise ValueError("User and research databases must be separate")
        return settings
