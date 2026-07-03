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


class AmbiguousRgbPairingError(RuntimeError):
    """Raised when a thermal frame's stem matches more than one RGB candidate
    within the same track, so pairing cannot be resolved safely. RGB is the
    primary segmentation source (ADR-0009), so a silent mis-pair would corrupt
    every downstream stage — fail loud instead of guessing."""

    def __init__(self, thermal: Path, candidates: list[Path]) -> None:
        listed = "\n  ".join(str(c) for c in candidates)
        super().__init__(
            f"Ambiguous RGB pairing for thermal frame {thermal}: "
            f"{len(candidates)} candidates share stem '{thermal.stem}':\n  {listed}"
        )
        self.thermal = thermal
        self.candidates = candidates


def _rgb_track_dir(rgb_path: Path, root: Path, rgb_dir_names: set[str]) -> Path | None:
    """Track dir owning an RGB file = the directory that contains the recognised
    RGB-named directory in the file's path (e.g. `.../92/rgb/x.jpg` → `.../92`).
    None when the file is not under a recognised RGB directory."""
    for parent in rgb_path.parents:
        if parent.name.lower() in rgb_dir_names:
            return parent.parent
        if parent == root:
            break
    return None


def _thermal_track_dir(
    thermal_path: Path, root: Path, rgb_dir_names: set[str]
) -> Path | None:
    """Track dir owning a thermal file = the nearest ancestor (up to root) that
    holds a sibling RGB-named directory (e.g. `.../92/thermal/x.png` → `.../92`,
    and `.../92/thermal/tt/x.png` → `.../92` too). None when none is found."""
    for parent in thermal_path.parents:
        try:
            has_rgb_sibling = any(
                child.is_dir() and child.name.lower() in rgb_dir_names
                for child in parent.iterdir()
            )
        except OSError:
            has_rgb_sibling = False
        if has_rgb_sibling:
            return parent
        if parent == root:
            break
    return None


def _index_rgb_candidates(
    root: Path, rgb_extensions: set[str], rgb_dir_names: set[str]
) -> dict[tuple[Path | None, str], list[Path]]:
    """Map `(track_dir, stem) → RGB paths`. `track_dir` is `None` for files not
    under a recognised RGB directory (the loose whole-tree fallback bucket)."""
    candidates: dict[tuple[Path | None, str], list[Path]] = {}
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in rgb_extensions:
            continue
        track = _rgb_track_dir(path, root, rgb_dir_names)
        candidates.setdefault((track, path.stem), []).append(path)
    return candidates


def _pair_rgb(
    thermal_path: Path,
    root: Path,
    rgb_index: dict[tuple[Path | None, str], list[Path]],
    rgb_dir_names: set[str],
) -> Path | None:
    """Resolve one thermal frame's RGB by matching stem *within its track dir*,
    falling back to loose (non-RGB-dir) files only when the track has none.
    Fails loud when more than one candidate remains (ADR-0009)."""
    track = _thermal_track_dir(thermal_path, root, rgb_dir_names)
    matches = rgb_index.get((track, thermal_path.stem), [])
    if not matches and track is not None:
        # Track has no scoped RGB; try loose files, but never pair across tracks.
        matches = rgb_index.get((None, thermal_path.stem), [])
    if not matches:
        return None
    if len(matches) > 1:
        raise AmbiguousRgbPairingError(thermal_path, sorted(matches))
    return matches[0]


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
            rgb_path = _pair_rgb(
                thermal_path, self.root, rgb_index, self._rgb_dir_names
            )
            frames.append(
                ThermalFrame(
                    frame_id=_frame_id(thermal_path, self.root),
                    thermal_path=thermal_path,
                    rgb_path=rgb_path,
                )
            )
        frames.sort(key=lambda f: f.frame_id)
        return frames

    def pair_one(self, thermal_path: Path) -> ThermalFrame:
        """Discover-and-pair a single known thermal frame under this root without
        iterating the rest of the tree. Used by the single-frame CLI path so an
        unrelated frame's ambiguity never aborts one frame's resolution; ambiguity
        for *this* frame still fails loud (`AmbiguousRgbPairingError`)."""
        thermal_path = Path(thermal_path).resolve()
        rgb_index = _index_rgb_candidates(self.root, self._rgb_exts, self._rgb_dir_names)
        rgb_path = _pair_rgb(thermal_path, self.root, rgb_index, self._rgb_dir_names)
        return ThermalFrame(
            frame_id=_frame_id(thermal_path, self.root),
            thermal_path=thermal_path,
            rgb_path=rgb_path,
        )
