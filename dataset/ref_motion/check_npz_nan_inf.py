#!/usr/bin/env python3
import argparse
import sys
from typing import Iterable, Tuple

import numpy as np


def _iter_numeric_arrays(obj, path: str) -> Iterable[Tuple[str, np.ndarray]]:
    """Yield (path, array) pairs for numeric ndarrays found in obj."""
    if isinstance(obj, np.ndarray):
        if obj.dtype == object:
            for idx, item in np.ndenumerate(obj):
                sub_path = f"{path}[{','.join(map(str, idx))}]"
                yield from _iter_numeric_arrays(item, sub_path)
        elif np.issubdtype(obj.dtype, np.number):
            yield path, obj
        return

    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _iter_numeric_arrays(v, f"{path}.{k}")
        return

    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _iter_numeric_arrays(v, f"{path}[{i}]")
        return


def _check_array(arr: np.ndarray):
    mask_nan = np.isnan(arr)
    mask_inf = np.isinf(arr)
    has_nan = bool(mask_nan.any())
    has_inf = bool(mask_inf.any())
    if not (has_nan or has_inf):
        return None
    return {
        "nan": int(mask_nan.sum()),
        "inf": int(mask_inf.sum()),
        "shape": tuple(arr.shape),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check a .npz file for NaN/Inf values in numeric arrays."
    )
    parser.add_argument("npz_path", help="Path to the .npz file")
    parser.add_argument(
        "--max-report",
        type=int,
        default=20,
        help="Max number of entries to report (default: 20)",
    )
    args = parser.parse_args()

    try:
        npz = np.load(args.npz_path, allow_pickle=True)
    except Exception as exc:
        print(f"Failed to load npz: {exc}", file=sys.stderr)
        return 2

    issues = []
    for key in npz.files:
        obj = npz[key]
        for path, arr in _iter_numeric_arrays(obj, key):
            info = _check_array(arr)
            if info is not None:
                issues.append((path, info))

    if not issues:
        print("OK: no NaN/Inf found.")
        return 0

    print(f"Found NaN/Inf in {len(issues)} array(s):")
    for i, (path, info) in enumerate(issues[: args.max_report], start=1):
        print(
            f"{i}. {path} | shape={info['shape']} | "
            f"nan={info['nan']} inf={info['inf']}"
        )

    if len(issues) > args.max_report:
        print(f"... {len(issues) - args.max_report} more not shown")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
