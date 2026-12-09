"""Result cache on disk: hash(sequence + parameters + version) -> annotation.json."""
from __future__ import annotations

import os
from pathlib import Path

from .pipeline import Annotation, Params, annotate

DATA_DIR = Path(os.environ.get("ANNOT_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
CACHE_DIR = DATA_DIR / "cache"


def cached_annotate(seq_id: str, seq: str, params: Params, use_cache: bool = True) -> tuple[Annotation, bool]:
    """Returns (annotation, came_from_cache)."""
    cdir = CACHE_DIR / params.cache_key(seq)
    if use_cache and (cdir / "annotation.json").exists():
        ann = Annotation.from_json((cdir / "annotation.json").read_text())
        ann.seq_id = seq_id
        return ann, True
    ann = annotate(seq_id, seq, params)
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "annotation.json").write_text(ann.to_json())
    return ann, False
