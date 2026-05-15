"""Load small declarative experiment cases from JSON."""

from dataclasses import dataclass
import json
from pathlib import Path
import re

from .scene import Scene, Target
from .transmit import Transmit


@dataclass(frozen=True)
class Case:
    name: str
    scene: Scene
    transmit: Transmit
    assumed_sound_speed_m_s: float | None = None
    snr_db: float | None = None
    seed: int = 0


@dataclass(frozen=True)
class Experiment:
    title: str
    cases: tuple[Case, ...]
    compare_grid_spacing: bool = False


def load_experiment(path: Path) -> Experiment:
    raw = json.loads(path.read_text(encoding="utf-8"))
    cases = []
    names = set()
    for raw_case in raw["cases"]:
        options = dict(raw_case)
        name = options.pop("name")
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) or name in names:
            raise ValueError(f"Case names must be distinct lowercase slugs: {name!r}")
        names.add(name)
        scene_options = options.pop("scene", {})
        if "targets" in scene_options:
            scene_options["targets"] = tuple(Target(**target) for target in scene_options["targets"])
            if not scene_options["targets"]:
                raise ValueError(f"Case {name!r} has no targets.")
        angles = tuple(options.pop("angles_deg", [0.0]))
        cases.append(Case(name, Scene(**scene_options), Transmit(angles), **options))
    if not cases:
        raise ValueError("An experiment requires at least one case.")
    compare = raw.get("compare_grid_spacing", False)
    if compare:
        if len(cases) < 2 or any(len(case.scene.targets) != 1 for case in cases):
            raise ValueError("Grid comparison requires two or more single-target cases.")
        if len({case.scene.spacing_m for case in cases}) != len(cases):
            raise ValueError("Grid spacing must be distinct across refinement cases.")
    return Experiment(raw["title"], tuple(cases), compare_grid_spacing=compare)
