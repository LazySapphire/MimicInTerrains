import os

import numpy as np


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    files = [
        name
        for name in os.listdir(base_dir)
        if name.endswith(".npz") and os.path.isfile(os.path.join(base_dir, name))
    ]

    for name in sorted(files):
        print()
        path = os.path.join(base_dir, name)
        with np.load(path) as data:
            if not data.files:
                print(f"{name}: <empty>")
                continue
            for key in data.files:
                arr = data[key]
                print(f"{name}::{key}: {arr.shape}")


if __name__ == "__main__":
    main()
