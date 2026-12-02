import numpy as np
import pandas as pd
import mne
import os
from prep_config import Config

class EEGIOHandler:
    """
    EEGIOHandler provides methods for all input/output operations:
    - Loading Muse CSV files as MNE Raw objects
    - Saving Raw objects to FIF
    - Saving DataFrames to CSV
    - Exporting all per-channel frequency band data to CSV
    - Saving all outputs (FIF and CSV) for a set of per-channel Raw objects
    """
    @staticmethod
    def load_muse_csv(csv_path, check_rate=True):
        """
        Load a Mind Monitor / Muse CSV export into an MNE Raw object (volts).

        Rows that carry only events (blinks, jaw clenches, connection messages) are
        dropped. The sampling rate is estimated from the timestamps and must match
        Config.SFREQ: Mind Monitor's default "recording interval" saves one sample
        every 0.5-1 s, which cannot be filtered or analysed as EEG.
        """
        df = pd.read_csv(csv_path)
        ts_col = next((c for c in df.columns if c.lower() == 'timestamp'), None)
        if ts_col is None:
            raise ValueError("Input CSV must contain a 'TimeStamp' column.")
        curr_raw_names = [val for key, val in Config.RAW_CHANNEL_NAMES.items() if key in df.columns][0]
        df = df.dropna(subset=curr_raw_names, how='all').reset_index(drop=True)

        if check_rate:
            dt = pd.to_datetime(df[ts_col]).diff().dt.total_seconds().to_numpy()[1:]
            est = 1.0 / np.median(dt[dt > 0])
            if abs(est - Config.SFREQ) > 0.1 * Config.SFREQ:
                raise ValueError(
                    f"Timestamps imply about {est:.1f} Hz, but the pipeline expects {Config.SFREQ} Hz. "
                    "In Mind Monitor, set Recording Interval to 'Constant' to export raw EEG at full rate."
                )

        df_eeg = df[curr_raw_names]
        nan_pct = df_eeg.isna().to_numpy().mean() * 100
        print(f"Percentage of NaN values interpolated in EEG data: {nan_pct:.2f}%")
        df_clean = df_eeg.interpolate(method='linear', axis=0).bfill().ffill()
        df_centered = df_clean - df_clean.mean(axis=0)
        data_volts = df_centered.values * 1e-6  # Mind Monitor raw EEG is in microvolts
        info = mne.create_info(Config.CH_NAMES, Config.SFREQ, Config.CH_TYPES)
        raw = mne.io.RawArray(data_volts.T, info)
        montage = mne.channels.make_dig_montage(Config.MUSE_POSITIONS, coord_frame='head')
        raw.set_montage(montage)
        return raw

    @staticmethod
    def export_all_data_to_csv(per_channel_raws, csv_path):
        """
        Export all per-channel frequency band data to a CSV file.

        Parameters
        ----------
        per_channel_raws : dict
            Dictionary of channel name to Raw object. Each value should be an MNE Raw object containing
            the original channel and its frequency band decompositions as separate channels.
        csv_path : str
            Path to save the CSV file.

        Output
        ------
        Writes a CSV file with columns:
            - 'time_s': time in seconds
            - 'artifact': annotation label for each timepoint (if any)
            - one column per channel and per band (e.g., 'AF7', 'AF7_delta', ...)
        The CSV is saved to the specified path. Prints a confirmation message on success.
        """
        first_raw = per_channel_raws[next(iter(per_channel_raws))]
        times = first_raw.times
        annot = first_raw.annotations
        artifact = pd.Series([''] * len(times), dtype=object)
        for onset, duration, desc in zip(annot.onset, annot.duration, annot.description):
            mask = (times >= onset) & (times < (onset + duration))
            artifact[mask] = desc
        all_data = {'time_s': times, 'artifact': artifact}
        for raw_ch in per_channel_raws.values():
            data = raw_ch.get_data()
            for idx, name in enumerate(raw_ch.ch_names):
                all_data[name] = data[idx]
        df_all = pd.DataFrame(all_data)
        df_all.to_csv(csv_path, index=False)
        print(f"Saved combined data to {csv_path}")

    @staticmethod
    def save_all_outputs(per_channel_raws, output_dir):
        """
        Save all per-channel Raw objects to FIF files in the output directory and export all data to a CSV file.

        Parameters
        ----------
        per_channel_raws : dict
            Dictionary of channel name to Raw object.
        output_dir : str
            Directory to save the output files.
        """
        for curr_chan, curr_raw in per_channel_raws.items():
            curr_raw.save(os.path.join(output_dir, f"{curr_chan}_decomposed_raw.fif"), overwrite=True)
        csv_path = os.path.join(output_dir, 'all_channels_with_bands.csv')
        EEGIOHandler.export_all_data_to_csv(per_channel_raws, csv_path)