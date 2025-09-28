import argparse
from pathlib import Path

import h5py


def walk(name, obj):
    if isinstance(obj, h5py.Dataset):
        shape = obj.shape
        dtype = obj.dtype
        print(f"DATASET {name} shape={shape} dtype={dtype}")
    elif isinstance(obj, h5py.Group):
        print(f"GROUP   {name}")


def main(path: str):
    p = Path(path)
    assert p.exists(), f"File not found: {p}"
    with h5py.File(p, 'r') as f:
        print(f"Root keys: {list(f.keys())}")
        f.visititems(walk)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("hdf5", type=str, help="Path to HDF5 file (e.g., data_test.hdf5)")
    args = ap.parse_args()
    main(args.hdf5)

