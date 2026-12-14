# Data dictionary

All CSV files under `data/` use UTF-8, a header and comma separators. Class codes run from 0 to 5. Window numbers are zero-based experiment indices. The same number refers to the same WiGesture window across orders. No participant names, device identifiers or timestamps are needed.

## simulation.csv

Each of the 231 rows summarizes a complete service trajectory. W denotes 5,981 Widar3.0 actions and G denotes 543 WiGesture windows. The field `rep` ranges from 0 to 20. Each experiment uses a 20% cap and a 150 ms deadline with fixed margin arbitration. Local, random, quota, gate, greedy, correction and net correspond to the seven Widar3.0 rows of Table I. WiGesture has four rows.

`F` is macro-F1 in percent. Widar3.0 averages participant scores. WiGesture pools the four streams. `calls` counts attempts. `bytes` counts transmitted payload, so outages can contribute attempts without transmitted bytes. Table I uses decimal kB. `wait95` is the 95th percentile of simulated waiting time in milliseconds, with zero for skips. These summaries support recomputing the trajectory means.

## replay.csv

A unique row is identified by group, order, policy and window. The hardware path uses an ESP32-S3, a serial gateway and a LAN server with an RTX 3080 Ti. The 8-bit spectrum occupies 2,432 bytes per call. A classification reply uses one byte. Uplink totals exclude replies and transport headers.

| Group | Passes | Meaning |
| --- | ---: | --- |
| initial | 15 | Five orders each for gate, correction and net gain, with averaged logits |
| matched | 10 | Five new orders, two servers at the same net-gain request positions |
| normal | 7 | Local, all fused, gate, zero charge (free), fixed threshold (static), price (priced) and feedback |
| wait | 3 | Gate, price and feedback with a 300 ms injected delay at positions 21 through 50 in each block, waiting for late replies |
| deadline | 3 | Same schedule with local output at the 150 ms request deadline |

Orders are numbered within each group. `truth`, `local` and `decision` are the reference, device and final class. `call` is 0 or 1. `reply` is the server class or −1 for a skipped request. The device uses its local class if the reply is late. `rtt_us` is the request round trip in microseconds, zero for a skip. `elapsed_us` measures time from a loaded spectrum to the decision, excluding capture, spectrum construction, injection and readback. A deadline decision can finish before the observed round trip ends.

Each pass computes six-class macro-F1 from the pooled confusion matrix. P95 and P99 use linear interpolation across all 543 decisions. Multiple passes contribute equally to the reported mean, including for percentiles.

## selection.csv

The 2,715 rows give five new orders, each split across four streams. `position` is zero-based within a stream. The three ranks are available at decision time. Within each consecutive block of at most 100 windows, allocate floor(block size / 5) calls. At each step select if quota remains and the rank reaches one minus remaining quota divided by remaining windows. The code follows the experiment's numerical tolerance.

`proxy`, `average` and `kernel` are precomputed candidate classes. A skipped window retains the local class. S1 subtracts proxy macro-F1 from kernel macro-F1 before rounding. A fix changes an incorrect proxy to a correct kernel prediction. A harm changes a correct proxy to an incorrect kernel prediction. The shared count is the intersection of gate and net selections. Each policy selects 107 windows per order. Only the net selections are compared to actual matched server replays.
