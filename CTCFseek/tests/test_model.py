import unittest
from pathlib import Path
import numpy as np
from CTCFseek.CTCFseek import load_model, run_windows, call_sites

class ModelTests(unittest.TestCase):
    def test_checkpoint(self):
        path = Path(__file__).resolve().parents[1] / 'models/CTCFseek_atac_motif_best_model.pt'
        model, device, kind, threshold = load_model(path, 'cpu')
        self.assertEqual(kind, 'atac+motif')
        p, c = run_windows(model, device, np.zeros((1, 5000), dtype=np.uint8), np.zeros((1, 5000), dtype=np.float32), 1)
        self.assertEqual(p.shape, (1, 100))
        self.assertEqual(c.shape, (1, 100))
        self.assertTrue(np.isfinite(p).all() and np.isfinite(c).all())
        self.assertTrue(((p >= 0) & (p <= 1)).all())
        self.assertTrue((c >= 0).all())
    def test_sites(self):
        self.assertEqual(call_sites(np.array([0.1, 0.8, 0.9, 0.2]), 0.5), [(1, 3, 2)])
