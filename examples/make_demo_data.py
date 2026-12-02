"""Write a synthetic 60-second Muse S recording in Mind Monitor's CSV format.

The signal is built so every pipeline step has something real to find:
  * 1/f background EEG on all four channels
  * a 10 Hz alpha rhythm at the temporal sites (TP9, TP10) while the eyes are closed (20-40 s)
  * eye blinks at the frontal sites (AF7, AF8) while the eyes are open
  * two jaw clenches (broadband muscle bursts on every channel)
  * 50 Hz mains interference

    python examples/make_demo_data.py   ->  data/demo_muse_256hz.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

FS, SECONDS, SEED = 256, 60, 7
rng = np.random.default_rng(SEED)
n = FS * SECONDS
t = np.arange(n) / FS


def pink(size):
    spec = np.fft.rfft(rng.normal(size=size))
    f = np.fft.rfftfreq(size, 1 / FS)
    spec[1:] /= np.sqrt(f[1:])
    x = np.fft.irfft(spec, n=size)
    return x / x.std()


eyes_closed = (t >= 20) & (t < 40)
alpha = 9.0 * np.sin(2 * np.pi * 10.0 * t + rng.uniform(0, 2 * np.pi)) * eyes_closed
alpha *= 1 + 0.3 * np.sin(2 * np.pi * 0.3 * t)

blinks = np.zeros(n)
for onset in np.arange(1.5, SECONDS - 1, 3.2) + rng.uniform(-0.4, 0.4, len(np.arange(1.5, SECONDS - 1, 3.2))):
    if 20 <= onset < 40:
        continue
    blinks += 140.0 * np.exp(-0.5 * ((t - onset) / 0.07) ** 2)

emg = np.zeros(n)
for onset in (12.0, 48.0):
    burst = (t >= onset) & (t < onset + 1.2)
    emg[burst] = 35.0 * rng.normal(size=burst.sum())

mains = 4.0 * np.sin(2 * np.pi * 50.0 * t)
# Background EEG is spatially correlated: one left- and one right-hemisphere
# source, plus a little independent sensor noise per electrode.
left_bg, right_bg = pink(n), pink(n)
noise = lambda: 1.5 * pink(n)
channels = {
    "RAW_TP9":  6 * left_bg + 1 * right_bg + noise() + alpha + 0.10 * blinks + emg + mains,
    "RAW_AF7":  5 * left_bg + 1 * right_bg + noise() + 0.2 * alpha + blinks + emg + mains,
    "RAW_AF8":  1 * left_bg + 5 * right_bg + noise() + 0.2 * alpha + 0.95 * blinks + emg + mains,
    "RAW_TP10": 1 * left_bg + 6 * right_bg + noise() + 0.9 * alpha + 0.10 * blinks + emg + mains,
}
start = pd.Timestamp("2025-05-21 12:00:00")
df = pd.DataFrame({"TimeStamp": (start + pd.to_timedelta(t, unit="s")).strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3]})
for name, x in channels.items():
    df[name] = np.round(800.0 + x, 3)          # Mind Monitor centres raw EEG near 800 µV

out = Path(__file__).resolve().parents[1] / "data" / "demo_muse_256hz.csv"
out.parent.mkdir(exist_ok=True)
df.to_csv(out, index=False)
print(f"wrote {out} ({len(df)} rows)")
