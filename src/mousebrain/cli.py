"""Command line entry point: ``mousebrain <command> --config CONFIG [--subject S]``."""
from __future__ import annotations

import argparse
import json
import sys

from .config import load_config, subjects
from .naming import Paths


def _subjects(cfg, args):
    return [args.subject] if args.subject else subjects(cfg)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="mousebrain", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, help_, subject=True):
        s = sub.add_parser(name, help=help_)
        s.add_argument("--config", required=True, help="project YAML config")
        if subject:
            s.add_argument("--subject", help="one subject (default: all in config)")
        return s

    add("validate", "check the config and print every input/output path")
    s = add("segment", "segment one channel -> seg/..._desc-mask_space-native/")
    s.add_argument("--channel", required=True)
    add("birds-prepare", "registration raw -> atlas-space ImageJ TIFF for BIRDS [5]")
    add("birds-check", "verify the BIRDS annotation [6] saved by hand")
    add("quantify", "local maxima + double positive report")
    add("visualize", "atlas-space TIFF layers and region masks for Imaris")
    s = add("nnunet-check", "compare the nnU-Net NumPy path with an old .nii.gz prediction", subject=False)
    s.add_argument("--segmenter", required=True)
    s.add_argument("--raw-slice", required=True)
    s.add_argument("--reference", required=True)
    args = p.parse_args(argv)
    cfg = load_config(args.config)

    if args.command == "validate":
        for subject in _subjects(cfg, args):
            paths = Paths(cfg, subject)
            print(f"== {subject}")
            for ch in cfg["channels"]:
                raw = paths.raw(ch)
                print(f"  raw {ch:8s} {'OK ' if raw.exists() else 'MISSING'} {raw}")
                if cfg["channels"][ch].get("segmenter"):
                    print(f"  mask {ch:7s} {paths.mask(ch)}")
            print(f"  BIRDS input  {paths.atlas_input()}")
            print(f"  BIRDS output {paths.annotation()}  ({'present' if paths.annotation().exists() else 'not yet'})")
            print(f"  report       {paths.report()}")
        return 0
    if args.command == "nnunet-check":
        from .segment.nnunet2d import check
        print(json.dumps(check(cfg["segmenters"][args.segmenter], args.raw_slice, args.reference), indent=2))
        return 0
    for subject in _subjects(cfg, args):
        if args.command == "segment":
            from .segment import run
            print(run(cfg, subject, args.channel))
        elif args.command == "birds-prepare":
            from .register.birds import instructions, prepare
            print(prepare(cfg, subject))
            print(instructions(cfg, subject))
        elif args.command == "birds-check":
            from .register.birds import check
            check(cfg, subject)
        elif args.command == "quantify":
            from .quantify.run import run
            print(run(cfg, subject))
        elif args.command == "visualize":
            from .visualize.export import run
            print(run(cfg, subject))
    return 0


if __name__ == "__main__":
    sys.exit(main())
