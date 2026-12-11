"""Atlas ontology (Allen-style structures.csv: id, acronym, structure_id_path, ...)."""
from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

BUNDLED = Path(__file__).resolve().parent.parent / "data" / "structures.csv"


def structures_csv(path: str | Path | None) -> Path:
    return Path(path) if path else BUNDLED


@lru_cache(maxsize=4)
def _load(path: str) -> dict[int, tuple[str, tuple[int, ...]]]:
    rows = {}
    with open(path, encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            rid = int(row["id"])
            lineage = tuple(int(v) for v in row["structure_id_path"].strip("/").split("/"))
            if lineage[-1] != rid or rid in rows:
                raise ValueError(f"invalid or duplicate ontology id {rid}")
            rows[rid] = (row["acronym"], lineage)
    return rows


def region_id(acronym: str, path: str | Path | None = None) -> int:
    rows = _load(str(structures_csv(path)))
    matches = [rid for rid, (acr, _) in rows.items() if acr == acronym]
    if len(matches) != 1:
        raise ValueError(f"acronym '{acronym}' matches {len(matches)} structures")
    return matches[0]


def descendant_ids(acronym: str, path: str | Path | None = None) -> list[int]:
    """The region itself plus every descendant id."""
    rows = _load(str(structures_csv(path)))
    parent = region_id(acronym, path)
    return sorted(rid for rid, (_, lineage) in rows.items() if parent in lineage)


def region_spec(item, path: str | Path | None = None) -> tuple[str, list[int]]:
    """Resolve one ``visualize.regions`` entry to (output name, label ids).

    "SCm"                                              -> SCm and all its subregions
    {acronym: SCm, descendants: false}                 -> only the SCm label itself (file roi-SCm-only)
    {name: RSPvd, acronyms: [RSPv, RSPd]}              -> several regions merged in one mask
    {name: X, acronyms: [...], descendants: false}     -> merged, exact labels only
    """
    if isinstance(item, str):
        item = {"acronym": item}
    acronyms = list(item.get("acronyms") or [item["acronym"]])
    with_children = bool(item.get("descendants", True))
    name = str(item.get("name") or "-".join(acronyms) + ("" if with_children else "-only"))
    if "_" in name or " " in name:
        raise ValueError(f"region name '{name}' must not contain '_' or spaces")
    ids = set()
    for acronym in acronyms:
        ids.update(descendant_ids(acronym, path) if with_children else [region_id(acronym, path)])
    return name, sorted(ids)
