# CyberVT R1: RF Anomaly Detection for SCADA

R1 studies whether a software-defined radio (SDR) and a signal analysis pipeline can flag unusual behavior on radio links used by industrial control systems. An alert should show what changed and when. A change in the signal alone does not establish why it happened.

**Status:** HackRF capture/replay and labeled recording alterations are completed. The RadioML 2018 OOK/4ASK experiment and saved-model replay have been independently reproduced from the published subset. Isolation Forest detected 794/800 controlled alterations with 20/400 clean false alarms; the statistical baseline detected 800/800 with 17/400 false alarms. FM-specific model evaluation and industrial validation remain future work. See the final demo runbook below.

**First milestone:** Within two weeks of starting, show a normal signal and a simulated interference event on the same time and frequency displays, save the IQ, and have a teammate replay it from the written setup. If the radio arrives, also demonstrate one receive-only capture and replay.

- [Run the laptop IQ demo](docs/laptop-demo.md)
- [Run the RadioML and Isolation Forest workflow](docs/rfml-workflow.md)
- [Prepare the RadioML 2018 HDF5 download](docs/radioml2018.md)
- [Prepare the five minute presentation and demo](docs/final-demo.md)
- [Review the initial research evidence matrix](docs/research-evidence.md)
- [Train and evaluate the threshold detector](docs/detector-experiment.md)
- [Compare detectors across frequency bands](docs/frequency-coverage.md)
- [Use the HackRF capture and replay workflow](docs/hardware-setup.md)
- [Create and replay controlled anomalies from HackRF recordings](docs/hackrf-alterations.md)
- [Download all archived RF recordings through Git LFS](captures/README.md)
- [Two-week testbed checklist](docs/testbed.md)
- [Research and meeting plan](docs/research.md)

At the first meeting, assign one owner each for the testbed, dataset review, and detector baseline. Each owner can open an issue with a next step, a success check, and any blocker. Use Issues for work in progress and pull requests for changes the team should review.
