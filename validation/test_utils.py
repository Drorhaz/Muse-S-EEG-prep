import glob
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prep_features import extract_frequency_bands  # noqa: E402
from prep_io import EEGIOHandler  # noqa: E402
from prep_preprocessing import EEGPreprocessor  # noqa: E402

DEMO = ROOT / "data" / "demo_muse_256hz.csv"


class TestEEGPreprocessor(unittest.TestCase):
    def setUp(self):
        if not DEMO.exists():
            self.skipTest("Run `python examples/make_demo_data.py` first.")

    def test_loads_in_volts(self):
        raw = EEGPreprocessor(str(DEMO)).raw
        self.assertEqual(raw.info["sfreq"], 256)
        self.assertLess(np.abs(raw.get_data()).max(), 1e-3)   # microvolt-range data, stored in volts

    def test_rejects_low_rate_export(self):
        df = pd.read_csv(DEMO).iloc[::128]                      # 2 Hz, like Mind Monitor's default
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
            df.to_csv(f.name, index=False)
        with self.assertRaises(ValueError):
            EEGIOHandler.load_muse_csv(f.name)
        os.unlink(f.name)

    def test_artifacts_flagged(self):
        pre = EEGPreprocessor(str(DEMO))
        pre.base_filtering()
        pre.annotate_dynamic_p2p(n_mads=8, win_sec=0.05, step_sec=0.01)
        self.assertGreater(int(np.sum(pre.raw.annotations.description == "BAD_dynamic")), 5)

    def test_ica_uses_rank_after_average_reference(self):
        pre = EEGPreprocessor(str(DEMO))
        pre.base_filtering()
        ica = pre.run_ica(show=False, reject_by_annotation=False)
        self.assertEqual(ica.n_components_, 3)

    def test_output_files_created(self):
        pre = EEGPreprocessor(str(DEMO))
        pre.base_filtering()
        per_channel = extract_frequency_bands(pre.raw)
        with tempfile.TemporaryDirectory() as out:
            EEGIOHandler.save_all_outputs(per_channel, out)
            self.assertEqual(len(glob.glob(os.path.join(out, "*_decomposed_raw.fif"))), 4)
            self.assertTrue(os.path.exists(os.path.join(out, "all_channels_with_bands.csv")))


if __name__ == "__main__":
    unittest.main()
