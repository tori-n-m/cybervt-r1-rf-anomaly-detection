"""Prepare RadioML 2016.10A or clearly labeled generated IQ for the ML workflow."""

import argparse
import hashlib
import json
import pickle
import tarfile
from pathlib import Path

import numpy as np

from rfml_features import validate_iq

DATASET_PAGE = "https://www.deepsig.ai/datasets/"
DOWNLOAD_URL = "https://opendata.deepsig.io/datasets/2016.10/RML2016.10a.tar.bz2"


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class ArrayUnpickler(pickle.Unpickler):
    """Allow only the NumPy constructors needed by the legacy numeric dataset."""

    def find_class(self, module, name):
        if module in ("numpy.core.multiarray", "numpy._core.multiarray"):
            if name == "_reconstruct":
                return np.empty(0).__reduce__()[0]
            if name == "scalar":
                # Legacy keys may use NumPy numeric scalar SNR labels.
                return np.float64(0).__reduce__()[0]
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        if module == "_codecs" and name == "encode":
            import codecs
            return codecs.encode
        raise pickle.UnpicklingError(f"unsupported pickle global: {module}.{name}")


def read_legacy(path):
    if path.name.endswith(".tar.bz2"):
        with tarfile.open(path, "r:bz2") as archive:
            members = [member for member in archive.getmembers()
                       if member.isfile() and member.name.endswith(".dat")]
            if len(members) != 1:
                raise ValueError("expected exactly one .dat file inside the RadioML archive")
            with archive.extractfile(members[0]) as stream:
                return ArrayUnpickler(stream, encoding="latin1").load()
    with path.open("rb") as stream:
        return ArrayUnpickler(stream, encoding="latin1").load()


def save_data(path, iq, ids, modulation, snr, provenance, parent_ids=None):
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("prepared data output must end in .npz")
    iq = validate_iq(iq)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(
            stream, iq=iq, ids=np.asarray(ids, dtype=str),
            parent_ids=np.asarray(ids if parent_ids is None else parent_ids, dtype=str),
            modulation=np.asarray(modulation, dtype=str), snr_db=np.asarray(snr, dtype=int),
            provenance=np.asarray(json.dumps(provenance)),
        )


def load_data(path):
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    for key in ("iq", "ids", "parent_ids", "modulation", "snr_db", "provenance"):
        if key not in data:
            raise ValueError(f"prepared dataset is missing {key}")
    data["iq"] = validate_iq(data["iq"])
    count = len(data["iq"])
    for key in ("ids", "parent_ids", "modulation", "snr_db"):
        if data[key].shape != (count,):
            raise ValueError(f"{key} must contain one value per example")
    if len(set(data["ids"].tolist())) != count:
        raise ValueError("example IDs must be unique")
    if any(data[key].dtype.kind not in "US" for key in ("ids", "parent_ids", "modulation")):
        raise ValueError("example IDs and modulation labels must be strings")
    if not np.issubdtype(data["snr_db"].dtype, np.integer):
        raise ValueError("SNR labels must be integers")
    data["provenance"] = json.loads(data["provenance"].item())
    if (not isinstance(data["provenance"], dict)
            or not isinstance(data["provenance"].get("source_kind"), str)):
        raise ValueError("provenance must identify the source_kind")
    return data


def prepare_radioml(args):
    legacy = read_legacy(args.source)
    if not isinstance(legacy, dict):
        raise ValueError("RadioML 2016.10A must contain a dictionary")
    batches, ids, modulations, snrs = [], [], [], []
    available = set()
    for key, values in legacy.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError("expected (modulation, SNR) dictionary keys")
        modulation, snr = key
        modulation = modulation.decode("ascii") if isinstance(modulation, bytes) else modulation
        if modulation not in args.modulations or snr not in args.snrs:
            continue
        available.add((modulation, snr))
        values = np.asarray(values)
        if (values.ndim != 3 or values.shape[1:] != (2, 128)
                or not np.issubdtype(values.dtype, np.floating)
                or not np.isfinite(values).all()):
            raise ValueError("selected RadioML data must be finite float arrays of shape (N, 2, 128)")
        values = values[:args.limit_per_cell]
        batches.append(values[:, 0, :] + 1j * values[:, 1, :])
        ids.extend(f"{modulation}|{snr}|{index}" for index in range(len(values)))
        modulations.extend([modulation] * len(values))
        snrs.extend([snr] * len(values))
    expected = {(modulation, snr) for modulation in args.modulations for snr in args.snrs}
    if available != expected:
        raise ValueError(f"requested modulation/SNR cells missing: {sorted(expected - available)}")
    provenance = {
        "source_kind": "RadioML 2016.10A",
        "dataset_page": DATASET_PAGE, "download_url": DOWNLOAD_URL,
        "source_file": args.source.name, "source_sha256": file_hash(args.source),
        "license": "CC BY-NC-SA 4.0, per DeepSig dataset page",
        "sample_rate": "unspecified; frequencies expressed in cycles per sample",
    }
    save_data(args.out, np.concatenate(batches), ids, modulations, snrs, provenance)


def generate_demo(args):
    rng = np.random.default_rng(args.seed)
    batches, ids, modulations, snrs = [], [], [], []
    for modulation in args.modulations:
        if modulation not in ("BPSK", "QPSK"):
            raise ValueError("generated demo supports BPSK and QPSK")
        order = 2 if modulation == "BPSK" else 4
        for snr in args.snrs:
            symbols = np.exp(2j * np.pi * rng.integers(order, size=(args.limit_per_cell, 32)) / order)
            iq = np.repeat(symbols, 4, axis=1)
            time = np.arange(128)
            phase = rng.uniform(0, 2 * np.pi, size=(len(iq), 1))
            offset = rng.uniform(-0.02, 0.02, size=(len(iq), 1))
            iq *= np.exp(1j * (phase + 2 * np.pi * offset * time))
            iq *= rng.uniform(0.8, 1.2, size=(len(iq), 1))
            noise_scale = np.sqrt(np.mean(np.abs(iq) ** 2, axis=1) / (2 * 10 ** (snr / 10)))
            iq += noise_scale[:, None] * (rng.normal(size=iq.shape) + 1j * rng.normal(size=iq.shape))
            batches.append(iq)
            ids.extend(f"generated-{args.seed}|{modulation}|{snr}|{index}" for index in range(len(iq)))
            modulations.extend([modulation] * len(iq))
            snrs.extend([snr] * len(iq))
    save_data(args.out, np.concatenate(batches), ids, modulations, snrs, {
        "source_kind": "generated workflow demonstration",
        "generator": "rectangular BPSK/QPSK, four samples per symbol, AWGN, phase and frequency variation",
        "seed": args.seed, "sample_rate": "unspecified; frequencies expressed in cycles per sample",
        "limitation": "Simplified generated examples; RadioML results must be measured separately.",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--source", type=Path, help="official RadioML 2016.10A .dat or .tar.bz2")
    group.add_argument("--generated-demo", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--modulations", nargs="+", default=["BPSK", "QPSK"])
    parser.add_argument("--snrs", nargs="+", type=int, default=[10, 12, 14, 16, 18])
    parser.add_argument("--limit-per-cell", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.limit_per_cell < 20 or args.seed < 0:
        parser.error("use at least 20 examples per cell and a nonnegative seed")
    if len(set(args.modulations)) != len(args.modulations) or len(set(args.snrs)) != len(args.snrs):
        parser.error("modulation and SNR lists must not contain duplicates")
    try:
        if args.generated_demo:
            generate_demo(args)
        else:
            prepare_radioml(args)
        data = load_data(args.out)
    except (ValueError, OSError, pickle.UnpicklingError, tarfile.TarError, EOFError) as exc:
        parser.error(str(exc))
    print(f"Prepared {len(data['iq'])} examples of {data['iq'].shape[1]} samples: {args.out}")
    print(f"Source: {data['provenance']['source_kind']}")


if __name__ == "__main__":
    main()
