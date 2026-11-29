"""Analytical AllReduce case study for the 800G/1.6T Ethernet review paper (EEE F346, topic 10).

alpha-beta model. Units are DECIMAL throughout: 1 MB = 1e6 B, 1 GB = 1e9 B, 400 Gb/s = 50e9 B/s.
Protocol header overhead (~1.5-2 % for RoCEv2 with 4 KB MTU) is neglected.
All alpha, FEC-latency and overlap values are ASSUMPTIONS for illustration.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MB, GB = 1e6, 1e9
P = 1024                                   # data-parallel GPUs (baseline)
ALPHA = 5e-6                               # per-step latency, s (assumed)
D_FEC = {"0.2": 0.2e-6, "0.4": 0.4e-6}     # extra per-step latency at 1.6T from FECi links (assumed)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs")
os.makedirs(OUT, exist_ok=True)
RATES = {"400G": 50 * GB, "800G": 100 * GB, "1.6T": 200 * GB}   # bytes/s


def t_ring(n, B, a=ALPHA, p=P):
    """Ring AllReduce: 2(P-1) steps of n/P bytes."""
    return 2 * (p - 1) * a + 2 * (p - 1) / p * n / B


def t_tree(n, B, a=ALPHA, p=P):
    """Idealised pipelined (double-binary) tree: log-depth latency, ring-like bandwidth term."""
    return 2 * np.ceil(np.log2(p)) * a + 2 * (p - 1) / p * n / B


def ring_crossover(B, a=ALPHA, p=P):       # latency term == bandwidth term
    return p * a * B


def tree_crossover(B, a=ALPHA, p=P):
    return np.ceil(np.log2(p)) * a * B * p / (p - 1)


def fec_break_even(d, B1, B2, p=P):
    """Size above which the faster-but-higher-latency link (B2, alpha+d) beats (B1, alpha)."""
    return 2 * (p - 1) * d / (2 * (p - 1) / p * (1 / B1 - 1 / B2))   # = p*d/(1/B1-1/B2)


out = []
out.append(f"P={P}, alpha={ALPHA*1e6:g} us; latency term ring={2*(P-1)*ALPHA*1e3:.2f} ms, "
           f"tree={2*np.ceil(np.log2(P))*ALPHA*1e3:.3f} ms")
for k, B in RATES.items():
    out.append(f"{k}: ring n*={ring_crossover(B)/MB:.0f} MB   tree n*={tree_crossover(B)/MB:.2f} MB")
for lab, d in D_FEC.items():
    be4 = fec_break_even(d, RATES["400G"], RATES["1.6T"])
    be8 = fec_break_even(d, RATES["800G"], RATES["1.6T"])
    small = t_ring(1 * MB, RATES["400G"]) / t_ring(1 * MB, RATES["1.6T"], ALPHA + d)
    out.append(f"+{lab} us FEC: break-even vs 400G = {be4/MB:.1f} MB, vs 800G = {be8/MB:.1f} MB; "
               f"1 MB speed-up vs 400G = {small:.3f}")

# Configurations for Table III: (label, P_DP, n bytes)
configs = [
    ("7B, DP only", 1024, 2 * 7e9),
    ("70B, DP only", 1024, 2 * 70e9),
    ("70B, TP8 x PP4", 32, 2 * 70e9 / 32),
    ("405B, TP8 x PP16", 8, 2 * 405e9 / 128),
    ("25 MB bucket", 1024, 25 * MB),
    ("25 MB bucket", 32, 25 * MB),
]
out.append("\nconfig | P | n(GB) | 400G 800G 1.6T (s) | S800 S1.6 S1.6+0.4us")
table = []
for lab, p, n in configs:
    t4, t8, t16 = (t_ring(n, RATES[k], p=p) for k in RATES)
    t16f = t_ring(n, RATES["1.6T"], ALPHA + D_FEC["0.4"], p=p)
    row = (lab, p, n / GB, t4, t8, t16, t4 / t8, t4 / t16, t4 / t16f)
    table.append(row)
    out.append("{} | {} | {:.3f} | {:.4g} {:.4g} {:.4g} | {:.2f} {:.2f} {:.2f}".format(*row))

out.append("\nstep-time speed-up (bandwidth-bound), r = T_comm(400G)/T_comp")
for r in (0.25, 1.0):
    for rho in (0.0, 0.5, 0.8):
        s16 = (1 + (1 - rho) * r) / (1 + (1 - rho) * r / 4)
        s8 = (1 + (1 - rho) * r) / (1 + (1 - rho) * r / 2)
        out.append(f"r={r} rho={rho}: 800G {s8:.2f}x  1.6T {s16:.2f}x")

# header overhead of RoCEv2 at 4096 B payload
hdr = 14 + 4 + 20 + 8 + 12 + 4          # Eth+FCS, IPv4, UDP, BTH, ICRC
wire = hdr + 20                          # + preamble/SFD and inter-frame gap
out.append(f"\nRoCEv2 header overhead @4 KB payload: {hdr/(4096+hdr)*100:.2f}% (frame), "
           f"{wire/(4096+wire)*100:.2f}% (incl. preamble+IFG)")

open(os.path.join(OUT, "results.txt"), "w").write("\n".join(out) + "\n")
print("\n".join(out))

# ---------------------------------------------------------------- Figure 3
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Termes", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7.5, "axes.linewidth": 0.6,
    "axes.edgecolor": "#555555", "xtick.color": "#333333", "ytick.color": "#333333",
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.minor.width": 0.3,
    "ytick.minor.width": 0.3, "legend.frameon": False, "pdf.fonttype": 42,
})
C = {"400G": "#257de0", "800G": "#f47230", "1.6T": "#00b894"}   # validated categorical slots 1-3
LS = {"400G": "-", "800G": "--", "1.6T": "-."}
FEC_INK = "#1a7f6b"                                             # darker step of the 1.6T hue
GREY = "#8a8a8a"

n = np.logspace(4, 12, 800)
fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.45, 3.45), sharex=True,
                             gridspec_kw={"height_ratios": [1.3, 1], "hspace": 0.12})

# (a) completion time
for k, B in RATES.items():
    a1.loglog(n, t_ring(n, B), LS[k], color=C[k], lw=1.2, label=f"Ring, {k} ($B$={B/GB:.0f} GB/s)")
    x = ring_crossover(B)
    a1.plot([x], [t_ring(x, B)], "o", ms=3.5, color=C[k], mec="white", mew=0.6, zorder=5)
a1.loglog(n, t_tree(n, RATES["1.6T"]), ls=(0, (1.2, 1.4)), color=GREY, lw=1.0,
          label="Tree algorithm, 1.6T (idealised)")
a1.axhline(2 * (P - 1) * ALPHA, color="#b0b0b0", lw=0.5, ls=":")
a1.text(1.4e4, 2 * (P - 1) * ALPHA * 1.3, r"ring floor $2(P-1)\alpha\approx10$ ms", fontsize=6.2, color="#555555")
a1.text(1.4e4, 2 * 10 * ALPHA * 1.5, r"tree floor $\approx0.1$ ms", fontsize=6.2, color="#555555")
for m, N in {"7B": 7e9, "70B": 70e9, "405B": 405e9}.items():
    a1.axvline(2 * N, color="#cccccc", lw=0.5, zorder=0)
    a1.text(2 * N * (1.1 if m == "7B" else 0.9), 2.2e-5, m, fontsize=6.0, color="#555555",
            ha="left" if m == "7B" else "right", va="bottom")
a1.axvline(25 * MB, color="#cccccc", lw=0.5, zorder=0)
a1.text(25 * MB * 1.12, 2.2e-5, "25 MB bucket", fontsize=6.0, color="#555555", ha="left", va="bottom")
a1.set_ylabel("AllReduce time (s)")
a1.set_ylim(2e-5, 80)
a1.legend(loc="upper left", fontsize=6.2, handlelength=2.6, borderaxespad=0.3)
a1.text(0.98, 0.16, r"(a)  $\bullet$ ring crossover $n^{*}=P\alpha B$", transform=a1.transAxes,
        ha="right", fontsize=6.3)
a1.grid(True, which="major", color="#ececec", lw=0.4)

# (b) speed-up over 400G
a2.semilogx(n, np.ones_like(n), LS["400G"], color=C["400G"], lw=1.0, label="400G (baseline)")
a2.semilogx(n, t_ring(n, RATES["400G"]) / t_ring(n, RATES["800G"]), LS["800G"], color=C["800G"], lw=1.2,
            label="800G")
a2.semilogx(n, t_ring(n, RATES["400G"]) / t_ring(n, RATES["1.6T"]), LS["1.6T"], color=C["1.6T"], lw=1.2,
            label="1.6T (FECo path)")
for lab, d, ls in (("0.2", D_FEC["0.2"], (0, (4, 1.5))), ("0.4", D_FEC["0.4"], ":")):
    a2.semilogx(n, t_ring(n, RATES["400G"]) / t_ring(n, RATES["1.6T"], ALPHA + d), ls=ls, color=FEC_INK, lw=1.1,
                label=rf"1.6T + {lab} $\mu$s FECi delay")
    be = fec_break_even(d, RATES["400G"], RATES["1.6T"])
    a2.plot([be], [1.0], "o", ms=3.3, color=FEC_INK, mec="white", mew=0.6, zorder=6)
a2.set_ylabel("Speedup over 400G")
a2.set_xlabel("Gradient message size per GPU, $n$ (bytes)")
a2.set_ylim(0.8, 4.3)
a2.set_yticks([1, 2, 3, 4])
a2.legend(loc="upper left", fontsize=6.2, handlelength=2.6, borderaxespad=0.3)
a2.text(0.98, 0.6, "(b)", transform=a2.transAxes, ha="right", fontsize=6.3)
be2 = fec_break_even(D_FEC["0.2"], RATES["400G"], RATES["1.6T"]) / MB
be4 = fec_break_even(D_FEC["0.4"], RATES["400G"], RATES["1.6T"]) / MB
a2.text(5e9, 1.08, "$\\bullet$ break even vs 400G:\n" + rf"{be2:.1f} MB (+0.2 $\mu$s)" + "\n" + rf"{be4:.1f} MB (+0.4 $\mu$s)",
        fontsize=5.5, color="#444444", linespacing=1.1)
a2.grid(True, which="major", color="#ececec", lw=0.4)
a2.set_xlim(1e4, 1e12)
fig.savefig(os.path.join(OUT, "fig_allreduce.pdf"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(OUT, "fig_allreduce.png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
