# Initial research evidence matrix

This is an initial source assessment for the selected workflow. It records scope and relevance, with no paper performance values transcribed or claimed as our results.

| Source | Inputs and method | Evidence and availability | Limits and relevance to R1 |
| --- | --- | --- | --- |
| [O'Shea, Corgan, Clancy 2016](https://arxiv.org/abs/1602.04105) | Complex temporal radio data; convolutional modulation recognition compared with expert features | Primary paper and abstract available on arXiv | Modulation classification addresses signal identity. Anomaly labels and the intended industrial waveform need a separate experiment definition. |
| [Liu, Ting, Zhou 2008 Isolation Forest](https://cs.nju.edu.cn/zhouzh/zhouzh.files/publication/icdm08b.pdf) | Numeric feature vectors; randomized trees isolate unusual points | Primary author-hosted paper evaluates AUC and processing time; a maintained implementation is in scikit-learn | Generic anomaly detection. RF feature selection, normal variation, and signal-specific validation are our responsibilities. |
| [DeepSig public datasets](https://www.deepsig.ai/datasets/) | Historical modulation examples with signal-condition labels | Public descriptions and download registration; CC BY-NC-SA 4.0 notice | DeepSig identifies known issues. The anomaly experiment requires explicit normal classes and controlled alterations. Dataset access is pending confirmation. |
| [scikit-learn IsolationForest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html) | Feature matrix; anomaly scores based on tree isolation | API documentation and installed executable implementation | Threshold selection and evaluation prevalence affect alert counts. Our threshold is calibrated using only normal validation examples. |
| [NIST SP 800-82 Rev 3](https://www.nist.gov/publications/guide-operational-technology-ot-security) | OT systems, architectures, and security context | Public guidance from NIST | Provides industrial context rather than labeled RF training data. Use it when defining the intended industrial use case. |

For further review, add the exact dataset or waveform, labels, features, partition strategy, metrics, code/data access, failure cases, and proposed reuse. Consult the original R1 paper list for representation learning, physical-layer ML, and modulation classification extensions.
