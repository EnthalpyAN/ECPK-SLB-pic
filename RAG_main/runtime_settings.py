from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from rag_config import BASE_DIR


@dataclass
class ChunkingSettings:
    """
    Runtime-configurable chunking settings.

    Notes:
    - chunk_size_tokens: target chunk length measured in tokens (approx or tokenizer-based)
    - chunk_overlap_ratio: overlap ratio between consecutive chunks (0.0 ~ 0.9)
    """

    chunk_size_tokens: int = 400
    chunk_overlap_ratio: float = 0.25

    def normalized(self) -> "ChunkingSettings":
        # Basic validation + clamping (server-side safety)
        size = int(self.chunk_size_tokens)
        if size < 50:
            size = 50
        if size > 4000:
            size = 4000

        ratio = float(self.chunk_overlap_ratio)
        if ratio < 0.0:
            ratio = 0.0
        if ratio > 0.9:
            ratio = 0.9

        return ChunkingSettings(chunk_size_tokens=size, chunk_overlap_ratio=ratio)

    @property
    def chunk_overlap_tokens(self) -> int:
        return max(0, int(round(self.chunk_size_tokens * self.chunk_overlap_ratio)))


_SETTINGS_PATH = Path(BASE_DIR) / "runtime_settings.json"


def load_runtime_settings() -> Dict[str, Any]:
    """
    Load runtime settings JSON.
    Returns a dict with at least {"chunking": {...}}.
    """
    if not _SETTINGS_PATH.exists():
        return {
            "chunking": asdict(ChunkingSettings()),
            "updated_at": None,
        }

    try:
        data = json.loads(_SETTINGS_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("runtime settings JSON is not an object")
    except Exception:
        # Fall back safely if the file is corrupted
        return {
            "chunking": asdict(ChunkingSettings()),
            "updated_at": None,
        }

    if "chunking" not in data or not isinstance(data.get("chunking"), dict):
        data["chunking"] = asdict(ChunkingSettings())

    return data


def get_chunking_settings() -> ChunkingSettings:
    data = load_runtime_settings()
    chunking = data.get("chunking", {}) or {}
    settings = ChunkingSettings(
        chunk_size_tokens=int(chunking.get("chunk_size_tokens", 400)),
        chunk_overlap_ratio=float(chunking.get("chunk_overlap_ratio", 0.25)),
    ).normalized()
    return settings


def save_chunking_settings(settings: ChunkingSettings) -> ChunkingSettings:
    settings = settings.normalized()
    data = load_runtime_settings()
    data["chunking"] = asdict(settings)
    data["updated_at"] = datetime.utcnow().isoformat() + "Z"
    _SETTINGS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return settings


