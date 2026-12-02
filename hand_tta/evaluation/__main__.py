"""Compare baseline and adapted predictions against reference hand annotations."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np

from .metrics import evaluate_pair


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Baseline prediction NPZ")
    parser.add_argument("--adapted", type=Path, required=True, help="Adapted prediction NPZ")
    parser.add_argument("--ground-truth", type=Path, required=True, help="Reference annotation NPZ")
    parser.add_argument("--output", type=Path, help="Write the report to a new JSON file")
    parser.add_argument("--input-units", choices=("m", "mm"), default="m")
    parser.add_argument("--coordinate-mode", choices=("wrist-relative", "camera"), default="wrist-relative")
    parser.add_argument("--wrist-index", type=int, default=0)
    args = parser.parse_args()
    try:
        with ExitStack() as opened:
            baseline, adapted, ground_truth = (
                opened.enter_context(np.load(path, allow_pickle=False))
                for path in (args.baseline, args.adapted, args.ground_truth)
            )
            report = evaluate_pair(
                baseline, adapted, ground_truth, input_units=args.input_units,
                coordinate_mode=args.coordinate_mode, wrist_index=args.wrist_index,
            )
        output = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output is None:
            print(output, end="")
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(output)
    except (KeyError, ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
