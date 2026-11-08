# Two-week testbed checklist

## Week 1: Generate, visualize, and replay

- [ ] Install GNU Radio Companion and record the OS and GNU Radio version. See the [GNU Radio Windows setup guide](https://wiki.gnuradio.org/index.php?title=WindowsInstall) if applicable.
- [ ] Create a flowgraph with a complex [Signal Source](https://wiki.gnuradio.org/index.php/Signal_Source), a Throttle, and QT GUI Time and Frequency Sinks. Set a shared sample rate of 48 kS/s and start with a 3 kHz complex tone. Check for a spectral peak near +3 kHz.
- [ ] Connect a complex File Sink after the throttle. Save a short normal run. For a separate run, add a second complex tone at +9 kHz in software to simulate narrowband interference. Save both the flowgraph and the start and stop times for the experiment. No radio is required.
- [ ] Replay each run using a complex [File Source](https://wiki.gnuradio.org/index.php/File_Source) with Repeat off, and the same throttle and displays. Check that the normal run shows one peak and the interference run shows two. A tone is a pipeline check, not a SCADA waveform.
- [ ] For each IQ file, log sample rate, sample encoding and byte order, center frequency if applicable, duration, label, and how it was generated or captured. For captures, also record UTC time, device, gain and antenna/setup. Keep raw captures local until the team agrees they can be shared.

## Week 2: Add a first detector

- [ ] Write a Python reader that verifies the format and sample count against the metadata. Save a time plot, spectrum, and per-window power and spectral features. Track filtering and resampling as follow-up work and document any changes to the sample rate.
- [ ] Fit a simple threshold using normal runs only. Test on new normal and interference runs with varied interference strength and frequency. Keep windows from the same run in the same split. Record true and false alerts, misses, and the feature that triggered each alert.
- [ ] Ask a teammate to rerun the workflow from a clean checkout. Save the steps, versions, results, and any fixes.

## When the hardware arrives

- [ ] Follow the [HackRF One documentation](https://greatscottgadgets.com/hackrf/one/) to confirm the device and supported settings. Verify tuning, gain, sample rate, and time and frequency displays with a receive-only source.
- [ ] Record a short capture of an authorized signal and replay it through the file path. Convert the capture to the agreed complex sample format if needed, and verify the metadata matches. Reuse the same analysis while adjusting sample rate and other settings from metadata.
- [ ] Save setup instructions, flowgraphs, configs, scripts, a shareable IQ sample or reproducible generator, and an experiment log for the demo. If the SDR is delayed, record the capture step as blocked and demo the file pipeline.

Experiment log fields: run ID, date, operator, Git commit, source and settings, expected result, observed result, and next step.
