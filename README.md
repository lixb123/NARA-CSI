# NARA-CSI

**Net-Gain-Aware Request and Arbitration for CSI**

Which Wi-Fi gesture windows benefit from a server reply when an embedded device can upload only one window in five? This repository contains the experiment records and code for checking the main and supplementary tables of *NARA-CSI: A Net-Gain-Aware Agent for Small–Large Model Collaboration in Wi-Fi Gesture Recognition*.

## Reproduce the tables

Run from a checkout with Python 3.10 or newer. The table calculation uses only the standard library. It runs offline on a CPU.

```sh
python reproduce.py
```

The script checks the input hashes, recomputes the results, compares the rounded values with the tables in `reference/`, and writes five CSVs to `results/`. A failed check terminates the run with a nonzero exit status.

| Output | Input | Calculation |
| --- | --- | --- |
| table_I.csv | simulation.csv | Average 21 trajectory summaries per dataset and policy under simulated network service |
| table_II.csv | replay.csv | Score each 543-window hardware pass, then average the per-pass metrics |
| S1.csv | selection.csv and replay.csv | Rebuild the three request masks and compare server and proxy predictions at the same positions |
| S2.csv | replay.csv | Pair each wait-for-reply decision with its deadline counterpart |
| rescoring.csv | selection.csv | Per-order macro-F1 and counts of corrections and harms relative to the proxy |

## Interpreting the results

In the five matched WiGesture orders the kernel server achieves 49.21% macro-F1 versus 47.90% for averaged logits. Both receive the same 107 requests per pass, or 260,224 application bytes. Switching from a local proxy to the kernel changes macro-F1 by +1.6149 percentage points on net-gain selections and −0.0592 on gate selections. The proxy and alternative selections use offline rescoring. Only the matched net-gain requests were sent to both servers in this experiment.

The deadline experiment uses a separate replay. With feedback, 16 of 543 decisions have late replies. Returning the local prediction at the deadline reduces P99 from 324.74 to 150.63 ms. The two timing rules agree on all 1,629 paired decisions across the three policies.

## Data and scope

The upstream datasets are Widar3.0 (Zhang et al., *Widar3.0: Zero-Effort Cross-Domain Gesture Recognition with Wi-Fi*, MobiSys 2019) and [WiGesture](https://huggingface.co/datasets/RS2002/WiGesture). Obtain recordings from the original providers under their terms. This repository ships derived results and numerical decision records. It excludes raw CSI, network configurations, board images and manuscript files.

The 20,634 replay rows represent 38 passes over the **same 543 windows**. The script verifies recorded measurements. Repeating the physical experiment requires the devices and trained models. Model fitting, the original simulation engine, hardware drivers and firmware are outside this package.

[Data dictionary and measurement protocol](DATA.md)

## Optional spectrum processing

For an already segmented WiGesture I/Q window, install NumPy and use the functions below. The original packet check used NumPy 2.5.1. No input file is needed to reproduce the tables.

```python
import numpy as np
from spectrum import packet, descriptors

window = np.load("window.npy", allow_pickle=False)  # real array (250, 52, 2)
payload = packet(window)                            # uint8 (2432,)
device, server = descriptors(payload[None, :])      # (1, 102), (1, 1272)
```

Each five-second window has 250 samples. The encoder drops the first two subcarriers, forms four time-frequency views and appends six frequency profiles. Its 2,432 bytes were checked against the stored packets for all 543 replay windows.
