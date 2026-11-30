import unittest

import numpy as np
import pandas as pd

from src.features import ConnectomeSummarizer


def connectome_frame(n_rows=4, n_regions=8, seed=7):
    rng = np.random.default_rng(seed)
    columns = [
        f"{row}throw_{column}thcolumn"
        for row in range(n_regions)
        for column in range(row + 1, n_regions)
    ]
    return pd.DataFrame(
        rng.uniform(-0.4, 0.6, size=(n_rows, len(columns))),
        columns=columns,
    )


class ConnectomeSummarizerTests(unittest.TestCase):
    def test_features_are_per_child_and_match_expected_summaries(self):
        frame = connectome_frame()
        training = frame.iloc[:3]
        validation = frame.iloc[3:]
        summarizer = ConnectomeSummarizer(n_regions=8, n_modules=3)

        summarizer.fit(training)
        learned_modules = summarizer.module_labels_.copy()
        features = summarizer.transform(validation)
        matrices = summarizer.rebuild_matrices(validation)

        self.assertEqual(features.shape, (len(validation), 8 + 6 + 2))
        np.testing.assert_allclose(matrices, matrices.transpose(0, 2, 1))
        np.testing.assert_allclose(np.diagonal(matrices, axis1=1, axis2=2), 1.0)
        np.testing.assert_allclose(
            features[:, :8],
            np.abs(matrices).sum(axis=2) - 1.0,
        )
        np.testing.assert_array_equal(summarizer.module_labels_, learned_modules)

        expected_module_means = [
            validation.iloc[:, edge_indices].mean(axis=1).to_numpy()
            if len(edge_indices)
            else np.zeros(len(validation))
            for edge_indices in summarizer.module_edge_indices_
        ]
        np.testing.assert_allclose(features[:, 8:14], np.column_stack(expected_module_means))
        np.testing.assert_allclose(features[:, -2], validation.to_numpy().mean(axis=1))
        np.testing.assert_allclose(features[:, -1], validation.to_numpy().std(axis=1))
        self.assertEqual(len(summarizer.get_feature_names_out()), features.shape[1])

    def test_invalid_module_count_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "n_modules"):
            ConnectomeSummarizer(n_regions=8, n_modules=1).fit(connectome_frame())


if __name__ == "__main__":
    unittest.main()
