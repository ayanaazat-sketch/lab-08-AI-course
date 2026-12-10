"""Saving and loading a ``Trainer`` as a JSON checkpoint.

File layout (format version 1)::

    {"format": "shoplearn-checkpoint", "version": 1,
     "sha256": "<hash of the data block>",
     "data": {"settings": {...}, "days_trained": n, "state": s,
              "q": [[...]], "visits": [[...]], "agent_rng": {...}, "env": {...}}}

Floats are written by ``json`` with ``repr``, which reads back to the same bits. ``-inf`` in Q
(orders that do not fit) is written as ``null``; an infinite half-life as the string ``"inf"``.
The hash catches a file that was edited or damaged but is still valid JSON.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .training import Settings, Trainer

FORMAT = "shoplearn-checkpoint"
VERSION = 1


class CheckpointError(Exception):
    """A checkpoint that cannot be read: missing, damaged, or of an unknown version."""


def _digest(data: dict[str, Any]) -> str:
    """Hash of the data block, independent of key order and spacing."""
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _encode_float(x: float) -> float | str:
    return "inf" if math.isinf(x) else x


def _decode_float(x: Any) -> float:
    if x == "inf":
        return math.inf
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError(f"expected a number, got {x!r}")
    return float(x)


def to_dict(trainer: Trainer) -> dict[str, Any]:
    """Everything needed to continue the run, as plain JSON values."""
    s = trainer.settings
    q = [[None if math.isinf(v) else float(v) for v in row] for row in trainer.q]
    data = {
        "settings": {"fee": s.fee, "seed": s.seed, "alpha": s.alpha,
                     "half_life": _encode_float(s.half_life), "epsilon": s.epsilon},
        "days_trained": trainer.days_trained,
        "state": int(trainer.state),
        "q": q,
        "visits": [[int(v) for v in row] for row in trainer.visits],
        "agent_rng": trainer.agent_rng.bit_generator.state,
        "env": trainer.env.get_state(),
    }
    return {"format": FORMAT, "version": VERSION, "sha256": _digest(data), "data": data}


def from_dict(doc: Any) -> Trainer:
    """Rebuild a ``Trainer`` from ``to_dict`` output. Raises ``CheckpointError`` if invalid."""
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise CheckpointError("not a shoplearn checkpoint")
    if doc.get("version") != VERSION:
        raise CheckpointError(f"checkpoint format version {doc.get('version')!r} is not "
                              f"supported (this program reads version {VERSION})")
    data = doc.get("data")
    if not isinstance(data, dict) or doc.get("sha256") != _digest(data):
        raise CheckpointError("checkpoint is damaged (its contents do not match its hash)")
    try:
        st = data["settings"]
        settings = Settings(fee=int(st["fee"]), seed=int(st["seed"]),
                            alpha=_decode_float(st["alpha"]),
                            half_life=_decode_float(st["half_life"]),
                            epsilon=_decode_float(st["epsilon"]))
        trainer = Trainer(settings)
        mask = trainer.mask
        q = np.array([[-np.inf if v is None else _decode_float(v) for v in row]
                      for row in data["q"]], dtype=float)
        visits = np.array(data["visits"], dtype=float)
        if q.shape != mask.shape or visits.shape != mask.shape:
            raise ValueError("table has the wrong shape")
        if not np.isfinite(q[mask]).all() or not np.isneginf(q[~mask]).all():
            raise ValueError("table holds -inf on a legal order or a number on an illegal one")
        if (visits < 0).any() or (visits[~mask] != 0).any():
            raise ValueError("visit counts are invalid")
        days, state = int(data["days_trained"]), int(data["state"])
        if days < 0 or not 0 <= state < mask.shape[0]:
            raise ValueError("days_trained or state out of range")
        trainer.env.set_state(data["env"])
        if trainer.env.get_state()["stock"] != state:
            raise ValueError("saved state does not match the shop's stock")
        trainer.agent_rng.bit_generator.state = data["agent_rng"]
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise CheckpointError(f"checkpoint is damaged: {exc}") from exc
    trainer.q, trainer.visits = q, visits
    trainer.state, trainer.days_trained = state, days
    return trainer


def save(trainer: Trainer, path: str | Path) -> None:
    """Write the checkpoint atomically: a crash never leaves a half-written file at ``path``."""
    path = Path(path)
    text = json.dumps(to_dict(trainer), allow_nan=False)
    fd, tmp = tempfile.mkstemp(dir=path.parent or Path("."), prefix=".shoplearn-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.chmod(tmp, 0o644)  # mkstemp creates 0600; a checkpoint is an ordinary file
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def load(path: str | Path) -> Trainer:
    """Read a checkpoint. Raises ``CheckpointError`` with a short reason on any problem."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise CheckpointError(f"checkpoint not found: {path}") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise CheckpointError(f"cannot read checkpoint {path}: {exc}") from None
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        raise CheckpointError(f"checkpoint is damaged (not valid JSON): {path}") from None
    return from_dict(doc)
