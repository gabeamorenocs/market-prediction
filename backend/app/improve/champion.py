"""The champion: the model configuration currently served by the API.

A configuration = multi-factor LSTM settings + which factor groups it uses +
error-corrector settings. The improvement loop replaces the champion only
when a challenger beats it out-of-sample; the live API always builds its
multi-factor model from whatever is saved here.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from typing import Optional

from ..models import MODEL_REGISTRY
from .corrector import CorrectedForecaster, CorrectorSettings, ErrorCorrector
from .paths import improve_dir

MODEL_DEFAULTS = {
    "window": 30,
    "hidden": 32,
    "dropout": 0.2,
    "lr": 1e-3,
    "patience": 8,
    "weight_decay": 1e-4,
    "val_fraction": 0.15,
    "signal_z": 2.0,
    "drift": True,
}

# Values the loop may try for each setting (neighbours of the current value first).
SEARCH_SPACE = {
    "window": [20, 30, 45, 60],
    "hidden": [16, 32, 64],
    "dropout": [0.0, 0.1, 0.2, 0.3],
    "lr": [3e-4, 1e-3, 3e-3],
    "patience": [4, 8, 15],
    "weight_decay": [0.0, 1e-4, 1e-3],
    "val_fraction": [0.15, 0.25],
    "signal_z": [1.0, 1.5, 2.0, 3.0],
    "drift": [False, True],
}
ALL_GROUPS = ["price", "volume", "market", "rates", "earnings", "fundamentals"]


@dataclass
class Config:
    model: dict = field(default_factory=lambda: dict(MODEL_DEFAULTS))
    groups: Optional[list] = None  # None = every available group
    corrector: CorrectorSettings = field(default_factory=CorrectorSettings)

    def to_dict(self) -> dict:
        return {"model": dict(self.model), "groups": self.groups, "corrector": asdict(self.corrector)}

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        return cls(
            model={**MODEL_DEFAULTS, **d.get("model", {})},
            groups=d.get("groups"),
            corrector=CorrectorSettings(**d.get("corrector", {})),
        )

    def model_key(self) -> dict:
        """What determines the raw model forecasts (the corrector is post-processing)."""
        return {"model": dict(sorted(self.model.items())), "groups": sorted(self.groups) if self.groups else None}

    def hash(self) -> str:
        return hashlib.sha1(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:12]

    def with_(self, **kw) -> "Config":
        return Config(model=dict(kw.pop("model", self.model)), groups=kw.pop("groups", self.groups), corrector=kw.pop("corrector", replace(self.corrector)))

    def diff(self, other: "Config") -> list[str]:
        """Human-readable list of what changed from ``other`` to self."""
        out = []
        for k, v in self.model.items():
            if other.model.get(k) != v:
                out.append(f"{k}: {other.model.get(k)} → {v}")
        if (self.groups or ALL_GROUPS) != (other.groups or ALL_GROUPS):
            a, b = set(other.groups or ALL_GROUPS), set(self.groups or ALL_GROUPS)
            out += [f"drop {g} factors" for g in sorted(a - b)] + [f"add {g} factors" for g in sorted(b - a)]
        ca, cb = asdict(other.corrector), asdict(self.corrector)
        names = {
            "enabled": "error corrector",
            "bias": "bias correction",
            "scale": "band-width correction",
            "regimes": "condition-specific corrections (VIX, earnings, ...)",
        }
        for k in ca:
            if ca[k] == cb[k]:
                continue
            if isinstance(cb[k], bool):
                out.append(f"turn {'on' if cb[k] else 'off'} {names.get(k, k)}")
            else:
                out.append(f"corrector {k}: {ca[k]} → {cb[k]}")
        return out


@dataclass
class Champion:
    version: int = 0
    revision: int = 0  # bumped whenever the corrector is refit on newer errors
    config: Config = field(default_factory=Config)
    corrector: Optional[dict] = None  # fitted ErrorCorrector
    horizon: int = 30
    promoted_at: Optional[str] = None
    updated_at: Optional[str] = None
    change: str = "Initial configuration (hand-tuned defaults)"
    scores: dict = field(default_factory=dict)

    @property
    def tag(self) -> str:
        return f"v{self.version}.{self.revision}"

    def build(self, horizon: int):
        """The live multi-factor model for ``horizon`` days, built from this champion."""
        cls = MODEL_REGISTRY["factor_lstm"]
        if self.version == 0 and not self.corrector:
            return cls(horizon=horizon)  # untouched defaults
        base = cls(horizon=horizon, **self.config.model)
        return CorrectedForecaster(base, self.config.groups, ErrorCorrector.from_dict(self.corrector), self.version)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["config"] = self.config.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Champion":
        d = dict(d)
        d["config"] = Config.from_dict(d.get("config", {}))
        return cls(**d)


def _path():
    return improve_dir() / "champion.json"


def load_champion() -> Champion:
    p = _path()
    if not p.exists():
        return Champion()
    try:
        return Champion.from_dict(json.loads(p.read_text()))
    except (ValueError, TypeError):
        return Champion()


def save_champion(ch: Champion) -> None:
    ch.updated_at = datetime.now(timezone.utc).isoformat()
    p = _path()
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(ch.to_dict(), indent=1))
    os.replace(tmp, p)
