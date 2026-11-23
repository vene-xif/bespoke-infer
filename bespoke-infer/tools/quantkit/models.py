"""Pick the checkpoint reader for a model directory by its `model_type` (Sage or Ling-3.2)."""
from __future__ import annotations

import json
from pathlib import Path


def open_checkpoint(path: str, kda_gate: str = "softplus"):
    mt = json.load(open(Path(path) / "config.json")).get("model_type", "")
    if mt.startswith("bailing_moe_v3"):
        from .ling32 import Checkpoint
        return Checkpoint(path, kda_gate=kda_gate)
    from .sage import Checkpoint
    return Checkpoint(path)


def harness(ck, batch: int):
    """The checkpoint's layer-streamed harness (Ling-3.2 has its own; Sage uses quantkit.harness)."""
    if hasattr(ck, "harness"):
        return ck.harness(batch)
    from .harness import Harness
    return Harness(ck, batch=batch)
