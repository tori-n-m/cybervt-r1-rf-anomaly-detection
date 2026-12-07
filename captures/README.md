# RF recording archive

This snapshot contains every IQ recording, raw sample file, metadata sidecar, and capture log in the local capture directory on December 7, 2026. The inventory has 122 data files totaling 1,287,249,533 bytes. IQ and raw sample files are stored through Git LFS.

## Download the recordings

Install Git LFS, then clone or update the repository:

```sh
git lfs install
git clone https://github.com/tori-n-m/cybervt-r1-rf-anomaly-detection.git
cd cybervt-r1-rf-anomaly-detection
git lfs pull
```

For an existing checkout, run `git pull` followed by `git lfs pull`. GitHub's file viewer displays a small LFS pointer for each large recording. Git LFS materializes the original sample data in the working directory.

## Contents

| Location | Contents |
| --- | --- |
| `hackrf-first.*` | Initial receive capture around 100 MHz |
| `hackrf-fm-987.*` | Earlier receive capture around 98.7 MHz |
| `fm-baseline-20261130T192150Z/` | Weaker 98.7 MHz training and test receiver recordings |
| `fm-baseline-20261130T192642Z/` | Selected ten-recording 90.7 MHz baseline, five training and five test recordings |
| `placement-check-20261130/` | Antenna-placement, tuning, and gain troubleshooting captures |
| Root `normal.*`, `interference.*`, `11/`, `42/`, `hardware-setup-regression/` | Generated signals and processing checks |
| `11/empty.iq` and `11/empty.json` | Deliberately invalid empty-input fixture with a mismatched sidecar |

The archive includes 26 raw hardware `.cs8` files, 35 converted or generated `.iq` files, 35 JSON sidecars, and 26 logs. Hardware `.cs8` samples alternate signed int8 I and Q. The `.iq` files use little-endian complex float32, or eight bytes per sample. Read the accompanying JSON before processing.

## Integrity and interpretation

`catalog.json` records byte sizes and SHA256 hashes for the 122 data files. Metadata and logs retain their original line endings for byte-for-byte checks across operating systems. The empty fixture is marked explicitly in the catalog. Exclude it from baseline training.

The recordings have receiver and processing metadata. Ambient broadcast captures do not have independently verified anomaly labels. The hardware baseline report describes the observed alert rates and limitations.

To publish a new capture intentionally, run `git add -f captures/path-to-file` for the IQ, raw samples, metadata, and log, then commit and push. New recordings remain ignored until staged explicitly.
