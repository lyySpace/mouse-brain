#!/usr/bin/env python3
"""Block commits that contain machine paths or private words.

Checks staged/given files for absolute paths (/mnt/, /home/, /Users/, C:\\Users\\)
and for every word listed in a private keyword file that is NOT in the repo
(default: ~/.config/mousebrain/private_words.txt, one word per line, e.g. person,
machine and project names).

    python scripts/check_private.py $(git ls-files)
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

PATTERNS = [re.compile(p) for p in (r"/mnt/[A-Za-z0-9]", r"/home/[A-Za-z0-9]", r"/Users/[A-Za-z0-9]",
                                    r"[A-Za-z]:\\\\?Users\\\\?")]
ALLOW = re.compile(r"/path/to/|\$\{[A-Z_]+\}|check_private")
SKIP_SUFFIX = {".png", ".jpg", ".tif", ".tiff", ".zarr", ".npy", ".gz", ".pth", ".pt", ".csv"}


def private_words() -> list[str]:
    path = Path(os.environ.get("MOUSEBRAIN_PRIVATE_WORDS", Path.home() / ".config/mousebrain/private_words.txt"))
    if not path.exists():
        return []
    return [w.strip() for w in path.read_text(encoding="utf-8").splitlines() if w.strip() and not w.startswith("#")]


def main(files: list[str]) -> int:
    words = private_words()
    # whole-word match for ASCII words (so "Ian" does not hit "Gaussian"), substring for others
    parts = [rf"(?<![A-Za-z0-9]){re.escape(w)}(?![A-Za-z0-9])" if w.isascii() else re.escape(w) for w in words]
    word_re = re.compile("|".join(parts), re.I) if parts else None
    bad = 0
    for name in files:
        path = Path(name)
        if not path.is_file() or path.suffix.lower() in SKIP_SUFFIX or path.name == "check_private.py":
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for number, line in enumerate(text.splitlines(), 1):
            if ALLOW.search(line):
                continue
            hits = [p.pattern for p in PATTERNS if p.search(line)]
            if word_re and word_re.search(line):
                hits.append("private word")
            if hits:
                bad += 1
                print(f"{name}:{number}: {', '.join(hits)}")
    if bad:
        print(f"\n{bad} line(s) look private. Move real paths/names to configs/local/ or environment variables.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
