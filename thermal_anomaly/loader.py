"""Frame discovery and the thermal source abstraction (design §1 `load`).

Recursive thermal autodiscovery from an images directory; paired RGB picked up
when present. Frames are carried behind a `ThermalFrame` abstraction that records
`units` and `is_radiometric` so the radiometric branch (`[FUTURE-DATA]`) can slot
in without changing callers. This stage is advisory-and-continuing: it discovers
and pairs only — decoding and per-frame skip-on-error land in later stages.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any


class Units(str, Enum):
    """Measurement units a frame's pixels represent."""

    RELATIVE_INTENSITY = "relative_intensity"  # [NOW] 8-bit / non-radiometric
    CELSIUS = "celsius"  # [FUTURE-DATA] radiometric branch


@dataclass(frozen=True)
class ThermalFrame:
    """One thermal frame and its optional paired RGB visible image.

    `frame_id` is a stable, human-readable id derived from the frame's path
    relative to the input root (design §5 stable IDs).
    """

    frame_id: str
    thermal_path: Path
    rgb_path: Path | None
    units: Units = Units.RELATIVE_INTENSITY
    is_radiometric: bool = False

    @property
    def has_rgb(self) -> bool:
        return self.rgb_path is not None

    def to_record(self, root: Path) -> dict[str, Any]:
        """Serializable manifest record with paths relative to the input root."""
        return {
            "frame_id": self.frame_id,
            "thermal_path": self.thermal_path.relative_to(root).as_posix(),
            "rgb_path": (
                self.rgb_path.relative_to(root).as_posix() if self.rgb_path else None
            ),
            "units": self.units.value,
            "is_radiometric": self.is_radiometric,
        }


def _frame_id(thermal_path: Path, root: Path) -> str:
    """Stable id from the thermal path relative to root, suffix dropped."""
    rel = thermal_path.relative_to(root)
    return rel.with_suffix("").as_posix()


def _closest_rgb(thermal: Path, candidates: list[Path]) -> Path:
    """Pick the RGB candidate that shares the most ancestor path components with
    the thermal file, breaking ties that arise when stems collide across unrelated
    subdirectories (e.g. site1/rgb/f01.png vs site2/rgb/f01.png)."""
    def _common(a: Path, b: Path) -> int:
        return sum(p == q for p, q in zip(a.parts, b.parts))
    return max(candidates, key=lambda c: _common(thermal, c))


def _index_rgb_candidates(
    root: Path, rgb_extensions: set[str], rgb_dir_names: set[str]
) -> dict[str, list[Path]]:
    """Map stem → candidate RGB paths, preferring files under an RGB directory."""
    candidates: dict[str, list[Path]] = {}
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in rgb_extensions:
            continue
        in_rgb_dir = any(part.lower() in rgb_dir_names for part in path.parts)
        bucket = candidates.setdefault(path.stem, [])
        # Files inside a recognised RGB directory take precedence.
        bucket.insert(0, path) if in_rgb_dir else bucket.append(path)
    return candidates


class ThermalSource:
    """Discovers thermal frames under an input directory and pairs RGB."""

    def __init__(self, input_dir: Path, loader_config: dict[str, Any]) -> None:
        self.root = Path(input_dir).resolve()
        if not self.root.is_dir():
            raise NotADirectoryError(f"Input directory not found: {self.root}")
        self._thermal_exts = {e.lower() for e in loader_config["thermal_extensions"]}
        self._rgb_exts = {e.lower() for e in loader_config["rgb_extensions"]}
        self._rgb_dir_names = {d.lower() for d in loader_config["rgb_dir_names"]}

    def frames(self) -> list[ThermalFrame]:
        """Return discovered frames sorted by stable id (deterministic order)."""
        rgb_index = _index_rgb_candidates(self.root, self._rgb_exts, self._rgb_dir_names)
        frames: list[ThermalFrame] = []
        for thermal_path in sorted(self.root.rglob("*")):
            if (
                not thermal_path.is_file()
                or thermal_path.suffix.lower() not in self._thermal_exts
            ):
                continue
            rgb_matches = rgb_index.get(thermal_path.stem, [])
            rgb_path = _closest_rgb(thermal_path, rgb_matches) if rgb_matches else None
            frames.append(
                ThermalFrame(
                    frame_id=_frame_id(thermal_path, self.root),
                    thermal_path=thermal_path,
                    rgb_path=rgb_path,
                )
            )
        frames.sort(key=lambda f: f.frame_id)
        return frames
