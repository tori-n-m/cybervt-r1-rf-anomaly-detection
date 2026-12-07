# HackRF receive and replay

Radioconda 2025.03.14 was installed for the current Windows user on November 24, 2026. It includes HackRF Tools 2024.02.1, GNU Radio 3.10.12.0, NumPy 2.2.3, SciPy 1.15.2, and Matplotlib 3.10.1. Installation used the official Windows installer and its published SHA256 checksum. The HackRF reported firmware 2024.02.1 and hardware revision r10. The existing WinUSB driver worked.

Double-click `start_r1.cmd` in this repository to open an activated command prompt. The launcher expects Radioconda at `%LOCALAPPDATA%\radioconda`. You can also open a Radioconda Prompt and change to the repository directory.

```bat
hackrf_info
python capture_hackrf.py --frequency 98700000 --seconds 2 --out captures/my-fm-run.iq
python analyze_iq.py captures/my-fm-run.iq --out results/my-fm-run
python replay_gnuradio.py captures/my-fm-run.iq
```

Use a new capture name for each run. Close the replay window to stop playback. Replay repeats the saved file, so the waterfall cycles through the same two seconds. The viewer is a Python GNU Radio flowgraph. Its path is File Source → Throttle → time, frequency, and waterfall sinks.

The capture script uses the FM broadcast band for the first receiver check with the ANT500. It captures signed 8-bit IQ at 8 MS/s, scales it to floating point, filters and downsamples to 250 kS/s, and saves the complex float32 format accepted by the existing analyzer. The center 250 kHz is retained. The original 8 MHz capture stays alongside it as a `.cs8` file. RF amplifier and antenna power stay off, with LNA and VGA gains each at 16 dB.

For a gain comparison, set `--lna-gain` in steps of 8 from 0 to 40 and `--vga-gain` in steps of 2 from 0 to 62. Defaults remain 16 and 16. Both settings are written to the capture metadata, and models trained with different gain settings must be trained again.

```bat
python capture_hackrf.py --frequency 90700000 --seconds 3 --lna-gain 24 --vga-gain 24 --out captures/fm-907-run.iq
```

## First hardware experiment

Two two-second captures succeeded on November 24, 2026. The initial capture was centered at 100 MHz. Analysis of that recording's wider spectrum showed a stronger candidate around 98.7 MHz, which was used for the second capture. This is an observed frequency, with station identity unverified.

Local capture files are under `captures/hackrf-first.*` and `captures/hackrf-fm-987.*`. Each recording has raw IQ, converted IQ, a JSON sidecar, and a tool log. Reports are under `results/hackrf-first/` and `results/hackrf-fm-987/`. Both converted files contained 500,000 IQ samples. No raw I or Q values reached the signed 8-bit limits. GNU Radio replay was started and stopped successfully using the saved second capture.

The existing detector flagged 0 of 20 windows in each recording using the demonstration band and cutoff. Those settings were designed for synthetic tones. This result verifies file compatibility, while a detector for industrial radio traffic still needs a defined use case, normal recordings, and evaluation labels.

## Next team experiment

See the [November 30 hardware baseline](hardware-baseline-2026-11-30.md) for the ten-recording dataset and measured alert rates.

Repeat a short capture at the same frequency and settings. Ask a teammate to replay it using only this page. Record the capture name, time, receiver settings, and what changed between runs. Then agree with the mentor on the industrial radio link or generated waveform to study, and define which measurable change should trigger an alert.

The December 7 [recording archive](../captures/README.md) contains the collected capture snapshot through Git LFS. New captures are ignored until explicitly staged for publication.

## Software references

- [HackRF Windows software installation](https://hackrf.readthedocs.io/en/latest/installing_hackrf_software.html)
- [HackRF sampling rates and filters](https://hackrf.readthedocs.io/en/latest/sampling_rate.html)
- [Radioconda releases](https://github.com/radioconda/radioconda-installer/releases)
