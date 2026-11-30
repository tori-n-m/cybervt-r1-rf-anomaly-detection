"""Receive a short FM-band IQ recording and prepare it for analyze_iq.py."""

import argparse
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frequency", type=int, default=100_000_000, help="center frequency in Hz")
    parser.add_argument("--seconds", type=int, default=2, choices=range(1, 6))
    parser.add_argument("--lna-gain", type=int, default=16, choices=range(0, 41, 8))
    parser.add_argument("--vga-gain", type=int, default=16, choices=range(0, 63, 2))
    parser.add_argument("--out", type=Path, required=True, help="new output .iq path")
    args = parser.parse_args()
    if not 88_000_000 <= args.frequency <= 108_000_000:
        parser.error("this starter workflow uses the 88–108 MHz FM broadcast band")
    if args.out.suffix != ".iq":
        parser.error("--out must end in .iq")
    raw_path = args.out.with_suffix(".cs8")
    metadata_path = args.out.with_suffix(".json")
    log_path = args.out.with_suffix(".log")
    if any(path.exists() for path in (args.out, raw_path, metadata_path, log_path)):
        parser.error("choose a new output name to preserve existing recordings")
    executable = shutil.which("hackrf_transfer")
    if executable is None:
        parser.error("hackrf_transfer is missing. Run from an activated radioconda prompt")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    # -r receives. Keep RF amplifier and antenna power off, with modest RX gains.
    command = [
        executable, "-r", str(raw_path), "-f", str(args.frequency),
        "-s", "8000000", "-n", str(8_000_000 * args.seconds),
        "-a", "0", "-p", "0", "-l", str(args.lna_gain), "-g", str(args.vga_gain),
    ]
    with log_path.open("w", encoding="utf-8") as log:
        try:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=30)
        except subprocess.TimeoutExpired:
            parser.error(f"capture timed out. Read {log_path} and check the USB connection")
    if result.returncode != 0:
        parser.error(f"capture failed. Read {log_path} before retrying with a new name")
    raw = np.fromfile(raw_path, dtype=np.int8)
    if len(raw) != 2 * 8_000_000 * args.seconds:
        parser.error(f"unexpected capture length. Preserve {raw_path} and inspect {log_path}")
    # HackRF files alternate signed 8-bit I and Q. Convert and filter before decimation.
    samples = raw[0::2].astype(np.float32) / 128 + 1j * raw[1::2].astype(np.float32) / 128
    iq = resample_poly(samples, 1, 32).astype("<c8")
    iq.tofile(args.out)
    metadata = {
        "format": "cf32_le", "sample_rate_hz": 250_000, "sample_count": len(iq),
        "source": "HackRF One receive-only", "center_frequency_hz": args.frequency,
        "capture_started_utc": started, "antenna": "ANT500",
        "original_sample_rate_hz": 8_000_000, "original_format": "interleaved signed int8",
        "processing": "scale by 1/128, scipy.signal.resample_poly up=1 down=32",
        "rx_lna_gain_db": args.lna_gain, "rx_vga_gain_db": args.vga_gain,
        "rf_amplifier": False, "antenna_power": False,
        "raw_file": raw_path.name, "capture_log": log_path.name,
        "rail_fraction": float(np.mean((raw == -128) | (raw == 127))),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out} and metadata. Original samples retained in {raw_path}")
    print(f"Replay: python analyze_iq.py {args.out} --out results/{args.out.stem}")


if __name__ == "__main__":
    main()
