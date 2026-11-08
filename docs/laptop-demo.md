# Laptop IQ demo

This demo generates a normal recording and a second recording with a one-second interference event. It reads both from disk, checks their metadata, and looks for the extra energy in 0.1-second windows. Run these commands from the repository root with Python 3.10 or newer in your chosen environment:

```sh
python -m pip install -r requirements.txt
python generate_iq.py
python analyze_iq.py captures/normal.iq --out results/normal
python analyze_iq.py captures/interference.iq --out results/interference
```

Open `analysis.png` in each report directory. Look for the +3 kHz peak in both spectra and the extra +9 kHz peak in the interference recording. The default demo should flag 0 of 30 normal windows and 10 of 30 interference windows. In `windows.csv`, the flagged windows should start at 1.0 through 1.9 seconds.

The IQ files contain interleaved little-endian float32 I and Q values. Keep the JSON sidecar with each file. The detector uses the sample rate and format from the sidecar. It gets the band to inspect from the command line and uses no labels to generate alerts. The sidecar's injection interval gives you known timing to compare with the alerts. If there is a partial window at the end of a recording, the detector scores only the complete windows.

The 2% cutoff is an illustrative setting for this simulation. Try changing `--threshold` and compare false alerts and misses. Then try moving or weakening the extra tone in the generator. A good next commit would use separate normal recordings to choose a threshold and separate runs with varied interference to evaluate it. Use different output directories and seeds to keep those runs separate.

The generated files can also be opened in GNU Radio Companion with a Complex File Source at 48 kS/s. The Python plots use [NumPy's FFT](https://numpy.org/doc/stable/reference/routines.fft.html) to display energy by frequency. The demo is a starting point for the file pipeline. Filtering, resampling, GNU Radio flowgraphs, and validation with live captures remain on the testbed checklist.
