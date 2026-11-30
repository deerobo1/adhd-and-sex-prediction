import tempfile
import unittest
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from src.plots import feature_block_comparison


class FeatureBlockPlotTests(unittest.TestCase):
    def test_feature_block_comparison_saves_figure(self):
        names = [
            "Logistic regression, metadata, tuned thresholds",
            "LR, connectome only",
            "LR, metadata + connectome",
            "LR, tangent-space connectome",
        ]
        scores = {
            name: pd.DataFrame({
                "fold": np.arange(5),
                "adhd_f1": np.linspace(0.7, 0.8, 5),
                "sex_f1": np.linspace(0.6, 0.7, 5),
                "project_score": np.linspace(0.65, 0.75, 5),
            })
            for name in names
        }

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fig3.png"
            figure = feature_block_comparison(scores, path)
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 0)
            self.assertEqual(len(figure.axes), 3)
            matplotlib.pyplot.close(figure)

    def test_feature_block_comparison_requires_same_folds(self):
        names = [
            "Logistic regression, metadata, tuned thresholds",
            "LR, connectome only",
            "LR, metadata + connectome",
            "LR, tangent-space connectome",
        ]
        scores = {
            name: pd.DataFrame({
                "fold": [0, 1, 2, 3, 4],
                "adhd_f1": [0.7, 0.7, 0.7, 0.7, 0.7],
                "sex_f1": [0.6, 0.6, 0.6, 0.6, 0.6],
                "project_score": [0.65, 0.65, 0.65, 0.65, 0.65],
            })
            for name in names
        }
        scores[names[-1]]["fold"] = [1, 0, 2, 3, 4]

        with self.assertRaisesRegex(ValueError, "same ordered CV folds"):
            feature_block_comparison(scores, Path("unused.png"))


if __name__ == "__main__":
    unittest.main()
