"""Prepare a bounded subset of RadioML 2018.01A HDF5 for the RFML workflow."""

import argparse
import gzip
import json
import os
import shutil
import tarfile
import tempfile
import zlib
from pathlib import Path

import h5py
import numpy as np

from radioml_data import DATASET_PAGE, file_hash, load_data, save_data


def cache_matches(target, marker, source_hash):
    try:
        cached = json.loads(marker.read_text(encoding="utf-8"))
        return (isinstance(cached, dict) and cached.get("gzip_verified") is True
                and cached.get("source_sha256") == source_hash
                and target.stat().st_size == cached.get("bytes"))
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def unpack_hdf5(source, cache_directory, source_hash):
    cache_directory.mkdir(parents=True, exist_ok=True)
    target = cache_directory / f"{source_hash}.h5"
    marker = target.with_suffix(".json")
    if cache_matches(target, marker, source_hash):
        return target
    with tempfile.TemporaryDirectory(dir=cache_directory) as scratch:
        temporary = Path(scratch) / "dataset.h5"
        record_path = Path(scratch) / "completion.json"
        record = None
        with gzip.open(source, "rb") as compressed, tarfile.open(fileobj=compressed, mode="r|") as archive:
            for member in archive:
                if not member.isfile() or not member.name.lower().endswith((".h5", ".hdf5")):
                    continue
                if record is not None:
                    raise ValueError("archive must contain exactly one regular .h5 or .hdf5 file")
                with archive.extractfile(member) as stream, temporary.open("xb") as output:
                    shutil.copyfileobj(stream, output, length=1024 * 1024)
                if temporary.stat().st_size != member.size:
                    raise ValueError("extracted HDF5 length does not match archive metadata")
                record = {
                    "source_sha256": source_hash, "archive_member": member.name,
                    "bytes": member.size, "gzip_verified": True,
                }
            # Reading the gzip trailer verifies the checksum and detects a truncated download.
            while compressed.read(1024 * 1024):
                pass
        if record is None:
            raise ValueError("archive must contain exactly one regular .h5 or .hdf5 file")
        record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        if cache_matches(target, marker, source_hash):
            return target
        os.replace(temporary, target)
        os.replace(record_path, marker)
    return target


def local_dataset(archive, key):
    if isinstance(archive.get(key, getlink=True), h5py.HardLink):
        dataset = archive[key]
        if isinstance(dataset, h5py.Dataset) and not (dataset.is_virtual or dataset.external):
            return dataset
    raise ValueError(f"expected a local HDF5 dataset {key}")


def prepare(args):
    if args.source.name.endswith(".crdownload"):
        raise ValueError("wait for Chrome to finish the download before preparing data")
    if args.out.suffix != ".npz":
        raise ValueError("prepared data output must end in .npz")
    if args.out.exists():
        raise ValueError("prepared output already exists; choose a new name")
    source_hash = file_hash(args.source)
    if args.source.name.lower().endswith((".tar.gz", ".tgz")):
        hdf5_path = unpack_hdf5(args.source, args.cache_directory, source_hash)
    else:
        hdf5_path = args.source
    rng = np.random.default_rng(args.seed)
    cells = {(index, snr): [] for index in args.class_indices for snr in args.snrs}
    with h5py.File(hdf5_path, "r") as archive:
        x, y, z = (local_dataset(archive, key) for key in "XYZ")
        count = x.shape[0] if x.ndim else 0
        if (x.shape[1:] != (1024, 2) or x.dtype.kind != "f"
                or y.ndim != 2 or y.shape[0] != count or y.shape[1] < 2
                or y.dtype.kind not in "biuf" or z.shape not in ((count,), (count, 1))
                or z.dtype.kind not in "iuf"):
            raise ValueError("expected X=(N,1024,2), Y=(N,classes), Z=(N,) or (N,1)")
        if max(args.class_indices) >= y.shape[1]:
            raise ValueError("selected class index is outside the Y label columns")
        print(f"Inspecting {count} labels in blocks; IQ rows are loaded only after selection.")
        for start in range(0, count, 65536):
            stop = min(start + 65536, count)
            labels = y[start:stop]
            snrs = np.asarray(z[start:stop]).reshape(-1)
            if (not np.isfinite(labels).all() or not np.all((labels == 0) | (labels == 1))
                    or not np.all(labels.sum(axis=1) == 1)
                    or not np.isfinite(snrs).all() or not np.all(snrs == np.round(snrs))):
                raise ValueError("class labels must be one-hot and SNR labels must be finite integers")
            classes = labels.argmax(axis=1)
            for (index, snr), rows in cells.items():
                rows.extend((np.flatnonzero((classes == index) & (snrs == snr)) + start).tolist())
        batches, ids, names, snr_values, counts = [], [], [], [], {}
        for (index, snr), rows in cells.items():
            if len(rows) < 20:
                raise ValueError(f"class {index}, SNR {snr} has fewer than 20 examples")
            selected = np.sort(rng.choice(rows, size=min(len(rows), args.limit_per_cell), replace=False))
            values = x.astype(np.float32)[selected]
            if not np.isfinite(values).all():
                raise ValueError("selected IQ contains non-finite samples")
            batches.append(values[:, :, 0] + 1j * values[:, :, 1])
            ids.extend(f"radioml2018|row-{row}" for row in selected)
            names.extend([f"class_{index:02}"] * len(selected))
            snr_values.extend([snr] * len(selected))
            counts[f"class_{index:02}|{snr}"] = len(selected)
    provenance = {
        "source_kind": "RadioML 2018.01A",
        "dataset_page": DATASET_PAGE, "source_file": args.source.name,
        "source_sha256": source_hash, "hdf5_file": hdf5_path.name,
        "license": "CC BY-NC-SA 4.0, per DeepSig dataset page",
        "sample_rate": "unspecified; frequencies expressed in cycles per sample",
        "class_labels": "Y column indices retained; modulation names require provider class metadata",
        "selected_class_indices": args.class_indices, "selected_cells": counts,
        "subset_seed": args.seed,
    }
    save_data(args.out, np.concatenate(batches), ids, names, snr_values, provenance)
    return load_data(args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="completed .h5/.hdf5 or .tar.gz archive")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--class-indices", type=int, nargs="+", required=True,
                        help="zero-based Y columns; verify modulation names using provider metadata")
    parser.add_argument("--snrs", type=int, nargs="+", default=[10, 12, 14, 16, 18])
    parser.add_argument("--limit-per-cell", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cache-directory", type=Path, default=Path("datasets/radioml2018-cache"))
    args = parser.parse_args()
    if (args.limit_per_cell < 20 or args.seed < 0 or min(args.class_indices) < 0
            or len(set(args.class_indices)) != len(args.class_indices)
            or len(set(args.snrs)) != len(args.snrs)):
        parser.error("use distinct nonnegative classes, distinct SNRs, at least 20 examples per cell, and a nonnegative seed")
    try:
        data = prepare(args)
    except (ValueError, OSError, tarfile.TarError, EOFError, zlib.error) as exc:
        parser.error(str(exc))
    print(f"Prepared {len(data['iq'])} examples of 1024 samples: {args.out}")
    print("Class names remain numeric until the provider mapping is verified.")


if __name__ == "__main__":
    main()
