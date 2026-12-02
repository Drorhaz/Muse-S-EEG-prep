"""Run the pipeline headless on the demo recording and draw docs/img/overview.png.

    python examples/make_demo_data.py
    python scripts/make_figures.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import kurtosis  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prep_preprocessing import EEGPreprocessor  # noqa: E402

mne.set_log_level("ERROR")
INK, MUTED, BLUE, RED, GREY = "#1b2a38", "#6b7785", "#1d6fa5", "#c2552d", "#b9c2cc"

pipe = EEGPreprocessor(str(ROOT / "data" / "demo_muse_256hz.csv"))
pipe.base_filtering()
pipe.annotate_dynamic_p2p(n_mads=8, win_sec=0.05, step_sec=0.01)
# Fit on all data: the flagged segments are mostly blinks, which ICA needs to see.
ica = pipe.run_ica(show=False, reject_by_annotation=False)
ch = pipe.raw.ch_names
sources = ica.get_sources(pipe.raw).get_data()
blink_comp = int(np.argmax(kurtosis(sources, axis=1)))   # blinks make the spikiest source
clean = pipe.remove_ica_comp_and_plot(ica, [blink_comp], show=False)

sf = pipe.raw.info["sfreq"]
t = pipe.raw.times
data_uv = pipe.raw.get_data() * 1e6
clean_uv = clean.get_data() * 1e6

fig = plt.figure(figsize=(13, 3.9), dpi=150)
gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1, 1], wspace=0.28)

# 1. artifact annotation across the whole recording
ax = fig.add_subplot(gs[0])
for k, name in enumerate(["AF7", "AF8", "TP9", "TP10"]):
    ax.plot(t, data_uv[ch.index(name)] / 120 - k, color=INK, lw=0.35)
    ax.text(-1.2, -k, name, ha="right", va="center", fontsize=8, color=MUTED)
for on, du, desc in zip(pipe.raw.annotations.onset, pipe.raw.annotations.duration,
                        pipe.raw.annotations.description):
    if desc == "BAD_dynamic":
        ax.axvspan(on, on + du, color=RED, alpha=0.25, lw=0)
ax.axvspan(20, 40, color=BLUE, alpha=0.06, lw=0)
ax.text(30, 0.75, "eyes closed", ha="center", fontsize=8, color=BLUE)
ax.set_xlim(0, t[-1]); ax.set_ylim(-3.7, 1.0); ax.set_yticks([])
ax.set_xlabel("time (s)"); ax.set_title("Artifacts flagged automatically (red)", loc="left", fontsize=10, color=INK)
ax.spines[["top", "right", "left"]].set_visible(False)

# 2. blink removal with ICA
ax = fig.add_subplot(gs[1])
w = (t >= 2) & (t < 9)
i = ch.index("AF7")
ax.plot(t[w], data_uv[i, w], color=GREY, lw=1.0, label="before ICA")
ax.plot(t[w], clean_uv[i, w], color=BLUE, lw=0.9, label="after removing the blink component")
ax.set_xlabel("time (s)"); ax.set_ylabel("AF7 (µV)")
ax.set_title("Eye blinks removed with ICA", loc="left", fontsize=10, color=INK)
ax.legend(frameon=False, fontsize=7, loc="upper right")
ax.spines[["top", "right"]].set_visible(False)

# 3. alpha rhythm in the spectrum
ax = fig.add_subplot(gs[2])
j = ch.index("TP9")
for (a, b), label, color in (((2, 18), "eyes open", INK), ((22, 38), "eyes closed", BLUE)):
    seg = data_uv[j, int(a * sf):int(b * sf)]          # filtered, before ICA (see README)
    psd, freqs = mne.time_frequency.psd_array_welch(seg, sf, fmin=1, fmax=45, n_fft=512, verbose=False)
    ax.semilogy(freqs, psd, color=color, lw=1.6, label=label)
ax.axvspan(8, 13, color=BLUE, alpha=0.08, lw=0)
ax.text(10.5, ax.get_ylim()[1] * 0.5, "alpha", ha="center", fontsize=8, color=BLUE)
ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("TP9 power (µV²/Hz)")
ax.set_title("Alpha rhythm appears when eyes close", loc="left", fontsize=10, color=INK)
ax.legend(frameon=False, fontsize=7)
ax.spines[["top", "right"]].set_visible(False)

out = ROOT / "docs" / "img" / "overview.png"
fig.savefig(out, bbox_inches="tight")
n_bad = int(np.sum(pipe.raw.annotations.description == "BAD_dynamic"))
print(f"blink component: ICA{blink_comp:03d} · flagged segments: {n_bad} · saved {out}")
