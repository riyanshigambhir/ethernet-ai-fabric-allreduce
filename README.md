# From 800G to 1.6T Ethernet for AI Training Fabrics

A technical review of **IEEE Std 802.3df-2024** (800GbE) and **IEEE P802.3dj** (1.6TbE, draft), paired with an analytical α–β cost-model case study of ring AllReduce time and inner-FEC latency trade-offs across 400G, 800G and 1.6T NICs.

> **Course:** EEE F346 Data Communications and Networks, review-paper topic 10 — Department of Electrical & Electronics Engineering, BITS Pilani (Pilani Campus), November 2026.
>
> **Authors:** Anagha Sharma (#1), Hitesh P S (#2), Riyanshi Gambhir (#3)

![Analytical AllReduce results](outputs/fig_allreduce.png)

---

## Contents

1. **Physical-layer review** — [`paper/EEEF34610.pdf`](paper/EEEF34610.pdf)
   - 100G/lane (802.3df) vs 200G/lane (P802.3dj) PAM4 signalling: 53.125 GBd vs 106.25 GBd.
   - RS(544,514) "KP4" FEC, and the concatenated extended Hamming(128,120) inner code (FECi) used only on 2 km optics; 500 m DR PHYs use RS(544,514) alone (FECo).
   - PHY families, breakout, and rail-optimized AI back-end fabrics, drawing on Meta's and Alibaba's published deployments.
   - RoCEv2 + PFC limitations versus the Ultra Ethernet Transport (UEC Specification 1.0).

2. **Analytical AllReduce case study** — [`code/case_study.py`](code/case_study.py)
   - Ring AllReduce: `T_ring = 2(P−1)α + 2·(P−1)/P · n/B`, with crossover `n* = P·α·B`.
   - FEC break-even: a faster link that adds `Δα` per step beats a slower one only above `n_be = P·Δα / (1/B1 − 1/B2)`.
   - Idealised tree-type (double-binary-tree) comparison, realistic TP×PP sharding, and 25 MB gradient buckets.

## Key results

Baseline: α = 5 µs, bf16 gradients (2 B/parameter), decimal units (1 MB = 10⁶ B). Times in ms.

| Configuration | P | n | 400G | 800G | 1.6T | Speed-up 800G / 1.6T / 1.6T + 0.4 µs FECi |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| 7B, data-parallel only | 1024 | 14 GB | 570 | 290 | 150 | 1.96 / 3.80 / 3.77 |
| 70B, data-parallel only | 1024 | 140 GB | 5605 | 2807 | 1409 | 2.00 / 3.98 / 3.98 |
| 70B, TP8 × PP4 | 32 | 4.4 GB | 170 | 85.1 | 42.7 | 2.00 / 3.98 / 3.98 |
| 405B, TP8 × PP16 | 8 | 6.3 GB | 222 | 111 | 55.4 | 2.00 / 4.00 / 4.00 |
| 25 MB bucket | 1024 | 25 MB | 11.2 | 10.7 | 10.5 | 1.05 / 1.07 / 0.99 |
| 25 MB bucket | 32 | 25 MB | 1.28 | 0.79 | 0.55 | 1.61 / 2.32 / 2.22 |

- **Bandwidth-bound:** multi-GB gradients get ≈2× (800G) and ≈4× (1.6T), even with realistic sharding.
- **Latency-bound:** the ring crossover grows with link rate (256 MB → 512 MB → 1.02 GB), so small buckets on large rings barely benefit.
- **FEC penalty:** with 0.2–0.4 µs of extra FECi latency per step, 1.6T only beats 400G above 13.7–27.3 MB and is 4–7 % slower below.
- **Tree algorithms:** lower the latency floor from ≈10.2 ms to ≈0.1 ms and the crossover to ≈2.5–10 MB.

*All α, FEC-latency and overlap values are analytical assumptions, not hardware measurements. RoCEv2 header overhead (~1.5–2 %) and congestion are neglected.*

## Reproducing the figure and numbers

Requires Python 3.9+ with `numpy` and `matplotlib`.

```bash
git clone https://github.com/riyanshigambhir/ethernet-ai-fabric-allreduce.git
cd ethernet-ai-fabric-allreduce
python3 -m venv .venv && source .venv/bin/activate
pip install -r code/requirements.txt
python code/case_study.py        # writes outputs/fig_allreduce.{pdf,png} and outputs/results.txt
```

To rebuild the paper (needs a TeX distribution with `IEEEtran`):

```bash
cd paper && pdflatex main.tex && pdflatex main.tex
```

## Repository layout

```
ethernet-ai-fabric-allreduce/
├── README.md
├── LICENSE
├── CITATION.bib
├── .gitignore
├── paper/
│   ├── EEEF34610.pdf      # submitted IEEE-format paper
│   └── main.tex           # LaTeX source
├── code/
│   ├── case_study.py      # α–β AllReduce and FEC-latency model
│   └── requirements.txt
└── outputs/
    ├── fig_allreduce.pdf  # vector figure used in the paper
    ├── fig_allreduce.png  # preview for this README
    └── results.txt        # numerical summary
```

## Citation

See [`CITATION.bib`](CITATION.bib).

## License

Code is released under the MIT License. The paper text and figures are © 2026 the authors.
