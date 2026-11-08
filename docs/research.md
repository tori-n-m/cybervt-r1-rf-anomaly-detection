# Research and meeting plan

Start with simulated narrowband interference: look for new power outside the expected signal band. A second scenario can use an expected burst pattern and flag unusually long gaps or extra bursts. Keep these as controlled signal changes. Connect them to a representative industrial RF link once the team has chosen a protocol or waveform with the project mentor.

| Candidate | What it helps with | Limitation |
| --- | --- | --- |
| Generated normal and altered IQ | Known ground truth for the first detector; repeatable runs with different noise and interference settings | A simulation does not establish performance on industrial traffic |
| [DeepSig RadioML](https://www.deepsig.ai/datasets/) | Modulation recognition and examples across signal-to-noise levels | Modulation labels do not provide SCADA anomaly labels; check terms before sharing |
| Team receive-only captures | Measure how gain, environment, and hardware affect the features | Capture conditions must be logged and normal examples may vary between sessions |

Start with a threshold on relative band power or burst timing. Then compare an [Isolation Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html) on the same features and held-out runs. Track precision, recall, and false alerts on normal windows. Revisit neural networks only if the baseline exposes a specific problem and there is enough suitable data.

RF fingerprinting asks whether signals can be distinguished by hardware traits. Treat it as a research thread: a model can learn receiver, location, or capture conditions instead of transmitter identity. Look for datasets with device IDs and multiple sessions before choosing a model.

For each paper or dataset, record the question, inputs and labels, features, method, metrics, available code/data, limitations, and what R1 can reuse. For each proposed use case, also record the compute needed and the conditions under which it might fail.

| Meeting topic | Bring to the meeting |
| --- | --- |
| 1. RF and IQ basics | One time plot and spectrum; explain sample rate, tuning, and gain using [PySDR](https://pysdr.org/) |
| 2. Datasets and first anomaly | One dataset matrix entry and a proposed normal vs interference experiment |
| 3. Features and evaluation | Baseline results from a held-out run and one example of a false alert or miss |
| 4. Fingerprinting and live capture | One paper summary and a capture/replay demo or a hardware blocker update |

Use one topic per weekly or biweekly meeting. For help with antenna basics, receiver gain, and interpreting a spectrum, check the [Virginia Tech Amateur Radio Association listing in ARRL](https://www.arrl.org/Groups/view/virginia-tech-ara).

**Clarify with the mentor:** Which industrial RF link should we model? What did “cautious receiver” and “null inputs / Claude” refer to? If null inputs means missing, empty, or malformed IQ, test rejection and clear errors separately from RF anomalies. Confirm whether Claude is part of the project before building around it.
