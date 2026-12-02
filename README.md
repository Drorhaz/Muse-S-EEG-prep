# Muse-S-EEG-prep

**A modular preprocessing pipeline for 4-channel Muse S EEG: load, filter, flag artifacts, remove blinks with ICA, and extract frequency bands.**

<p align="center">
  <img src="docs/img/overview.png" width="100%" alt="Artifact flagging, blink removal with ICA, and an alpha peak when the eyes close">
</p>

Consumer EEG headbands are cheap and easy to wear, which makes them useful for experiments outside the lab, but their signals are noisy: four dry electrodes, blinks and jaw movement, mains interference. This pipeline turns a Mind Monitor export into clean MNE data and per-band signals, with every step visible.

Hackathon project by Dror Hazan, Shaked Aglamaz and Mor Zada Naveh.

> The figure above comes from a **synthetic** 60-second recording (`examples/make_demo_data.py`), built so each step has something real to find: blinks at the frontal sites, a 10 Hz alpha rhythm at the temporal sites while the eyes are closed (20–40 s), two jaw clenches and 50 Hz mains noise.

## Pipeline

1. **Load** a Mind Monitor CSV, drop event-only rows, check the sampling rate, convert µV to volts, attach the Muse montage (AF7, AF8, TP9, TP10).
2. **Filter**: 1 Hz high-pass, 50 Hz notch, 40 Hz low-pass, average reference.
3. **Flag artifacts**: sliding-window peak-to-peak amplitude, thresholded at *n* median absolute deviations above the median, overlapping windows merged.
4. **ICA** (FastICA): inspect components and remove eye-blink sources.
5. **Spectrum**: power spectral density per channel, 0–50 Hz.
6. **Bands**: delta, theta, alpha, beta and gamma signals per channel.
7. **Export**: one `.fif` file per channel and a CSV with time, artifact labels and every band.

## Quick start

```bash
pip install -r requirements.txt
python examples/make_demo_data.py      # writes data/demo_muse_256hz.csv
python scripts/make_figures.py         # runs the pipeline headless, draws docs/img/overview.png
python -m unittest validation.test_utils
```

For the interactive, step-by-step version (Qt plots for inspecting signals and ICA components), open [`pipeline.ipynb`](pipeline.ipynb).

```python
from prep_preprocessing import EEGPreprocessor
from prep_features import extract_frequency_bands

pre = EEGPreprocessor("data/demo_muse_256hz.csv")
pre.base_filtering()
pre.annotate_dynamic_p2p(n_mads=8, win_sec=0.05, step_sec=0.01)
ica = pre.run_ica(show=False, reject_by_annotation=False)
bands = extract_frequency_bands(pre.raw)
```

## Things we learned the hard way

- **Export at full rate.** Mind Monitor's default recording interval saves one sample every 0.5–1 s. That is not EEG at 256 Hz, and filtering it as if it were produces meaningless spectra. In Mind Monitor, set *Recording Interval* to **Constant**. The loader now checks the timestamps and stops with a clear message otherwise.
- **Four channels give only three ICA components.** The average reference removes one degree of freedom, so ICA runs with three components. With so few, a blink component can also carry other activity; in the demo, removing it also removes most of the alpha rhythm. Inspect components before removing them, and compute spectra on the filtered data when that matters.
- **Let ICA see the blinks.** The artifact step flags blinks as bad segments. Fitting ICA only on clean segments hides the very pattern it should learn, so fit with `reject_by_annotation=False` when the goal is blink removal.

## Project structure

| File | Role |
|---|---|
| `prep_config.py` | Channel names, sampling rate, electrode positions, filter and band settings |
| `prep_io.py` | `EEGIOHandler`: CSV loading and checks, FIF and CSV export |
| `prep_preprocessing.py` | `EEGPreprocessor`: filtering, artifact flagging, ICA, spectra |
| `prep_features.py` | Band extraction per channel |
| `examples/make_demo_data.py` | Synthetic Muse recording for demos and tests |
| `scripts/make_figures.py` | Headless run that produces the figure above |
| `validation/test_utils.py` | Tests: units, sampling-rate check, artifact flagging, ICA rank, exports |

Built with Python, MNE, NumPy, pandas, SciPy and Matplotlib.
