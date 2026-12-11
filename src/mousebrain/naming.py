"""Single source of truth for file names.

<output_root>/<subject>/<stage>/<subject>[_ch-<channel>]_desc-<desc>_space-<space>[_roi-<roi>]<ext>
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

STAGES = ("seg", "reg", "quant", "vis", "cache")
SPACES = ("native", "atlas")
_PATTERN = re.compile(
    r"^(?P<subject>[^_]+)(?:_ch-(?P<channel>[^_]+))?_desc-(?P<desc>[^_]+)"
    r"(?:_space-(?P<space>[^_.]+))?(?:_roi-(?P<roi>[^_.]+))?(?P<ext>\..+)?$"
)


@dataclass(frozen=True)
class Entity:
    subject: str
    desc: str
    channel: str | None = None
    space: str | None = None
    roi: str | None = None
    ext: str = ""

    @property
    def name(self) -> str:
        parts = [self.subject]
        if self.channel:
            parts.append(f"ch-{self.channel}")
        parts.append(f"desc-{self.desc}")
        if self.space:
            parts.append(f"space-{self.space}")
        if self.roi:
            parts.append(f"roi-{self.roi}")
        return "_".join(parts) + self.ext


def _check(value: str | None, what: str) -> None:
    if value is not None and (not value or re.search(r"[_\s/\\]", value)):
        raise ValueError(f"{what} '{value}' must be non-empty and contain no '_', spaces or slashes")


def build_path(output_root: str | Path, stage: str, subject: str, desc: str, *, channel: str | None = None,
               space: str | None = None, roi: str | None = None, ext: str = "") -> Path:
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage}")
    if space is not None and space not in SPACES:
        raise ValueError(f"unknown space {space}")
    for value, what in ((subject, "subject"), (channel, "channel"), (desc, "desc"), (roi, "roi")):
        _check(value, what)
    entity = Entity(subject, desc, channel, space, roi, ext)
    return Path(output_root) / subject / stage / entity.name


def parse_path(path: str | Path) -> Entity:
    match = _PATTERN.match(Path(path).name)
    if not match:
        raise ValueError(f"not a mousebrain file name: {path}")
    d = match.groupdict()
    return Entity(d["subject"], d["desc"], d["channel"], d["space"], d["roi"], d["ext"] or "")


def raw_path(cfg: dict, subject: str, channel: str) -> Path:
    """Raw input of a channel. ``channels.<ch>.raw`` is either a folder name under
    ``<data_root>/<folder>/`` or a pattern using {data_root}, {folder}, {subject}, {channel}."""
    from .config import subject_folder
    folder = subject_folder(cfg, subject)
    raw = str(cfg["channels"][channel]["raw"])
    if "{" in raw:
        return Path(raw.format(data_root=cfg["data_root"], subject=subject, folder=folder, channel=channel))
    return Path(cfg["data_root"]) / folder / raw


class Paths:
    """All file locations of one subject, derived from the config."""

    def __init__(self, cfg: dict, subject: str):
        self.cfg, self.subject, self.root = cfg, subject, cfg["output_root"]

    def _p(self, stage, desc, **kw):
        return build_path(self.root, stage, self.subject, desc, **kw)

    def raw(self, ch):                 return raw_path(self.cfg, self.subject, ch)
    def mask(self, ch):                return self._p("seg", "mask", channel=ch, space="native")           # series-tiff folder
    def atlas_input(self):             return self._p("cache", "raw", channel=self.cfg["registration"]["channel"], space="atlas", ext=".tif")  # [5]
    def atlas_manifest(self):          return self._p("cache", "geometry", space="atlas", ext=".json")
    def annotation(self):              return self._p("reg", "annot", space="atlas", ext=".tif")              # [6] from BIRDS
    def annotation_check(self):        return self._p("reg", "annotcheck", space="atlas", ext=".json")
    def quant_dir(self):               return Path(self.root) / self.subject / "quant"
    def maxima(self, ch):              return self._p("quant", "maxima", channel=ch, space="native", ext=".zarr")
    def report(self):                  return self._p("quant", "report", ext=".xlsx")
    def vis_layer(self, ch, desc):     return self._p("vis", desc, channel=ch, space="atlas", ext=".tif")
    def vis_region(self, roi):         return self._p("vis", "annot", space="atlas", roi=roi, ext=".tif")
    def vis_done(self):                return self._p("vis", "done", ext=".json")
