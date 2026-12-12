import unittest
from argparse import Namespace
from tempfile import TemporaryDirectory

import torch

from scripts.eval.eval_concept_linear_probe import (
    adjusted_accuracy,
    chance_accuracy_from_labels,
    confusion_matrix_counts,
    group_hard_assignments,
    heldout_r2,
    load_indexed_feature_payload,
    load_generated_probe_inputs,
    make_train_eval_split,
    summarize_usage,
)


class ConceptLinearProbeTests(unittest.TestCase):
    def test_group_hard_assignments_are_groupwise(self):
        posterior = torch.tensor(
            [
                [[0.1, 0.7, 0.2], [0.8, 0.1, 0.1]],
                [[0.6, 0.2, 0.2], [0.1, 0.2, 0.7]],
            ],
            dtype=torch.float32,
        )

        labels = group_hard_assignments(posterior)

        self.assertEqual(tuple(labels.shape), (2, 2))
        self.assertEqual(labels.tolist(), [[1, 0], [0, 2]])

    def test_chance_adjusted_accuracy_uses_empirical_marginals(self):
        labels = torch.tensor([0, 0, 0, 1], dtype=torch.long)

        chance = chance_accuracy_from_labels(labels, num_classes=2)
        adjusted = adjusted_accuracy(acc=0.75, p_chance=chance)

        self.assertAlmostEqual(chance, 0.625, places=6)
        self.assertAlmostEqual(adjusted, 1.0 / 3.0, places=6)

    def test_heldout_r2_can_be_negative(self):
        y_true = torch.tensor([1.0, 2.0])
        y_pred = torch.tensor([2.0, 1.0])

        score = heldout_r2(y_true, y_pred)

        self.assertAlmostEqual(score, -3.0, places=6)

    def test_heldout_r2_returns_none_for_constant_targets(self):
        y_true = torch.tensor([0.5, 0.5, 0.5])
        y_pred = torch.tensor([0.1, 0.5, 0.9])

        self.assertIsNone(heldout_r2(y_true, y_pred))

    def test_summarize_usage_reports_effective_components_per_group(self):
        labels = torch.tensor(
            [
                [0, 1],
                [0, 1],
                [1, 2],
                [1, 2],
            ],
            dtype=torch.long,
        )

        usage = summarize_usage(labels, num_groups=2, concepts_per_group=3)

        self.assertEqual(usage["group_0"]["num_active_components"], 2)
        self.assertAlmostEqual(usage["group_0"]["effective_components"], 2.0, places=6)
        self.assertEqual(usage["group_1"]["counts"], [0, 2, 2])
        self.assertAlmostEqual(usage["group_1"]["effective_components"], 2.0, places=6)

    def test_confusion_matrix_counts_uses_fixed_class_axis(self):
        y_true = torch.tensor([0, 2, 2, 1])
        y_pred = torch.tensor([0, 1, 2, 1])

        matrix = confusion_matrix_counts(y_true, y_pred, num_classes=4)

        self.assertEqual(
            matrix.tolist(),
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 1, 1, 0],
                [0, 0, 0, 0],
            ],
        )

    def test_grouped_split_keeps_source_repeats_together(self):
        labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long)
        source_ids = torch.tensor([10, 10, 11, 11, 20, 20, 21, 21], dtype=torch.long)

        train_idx, eval_idx, stratified = make_train_eval_split(
            labels.numpy(),
            eval_fraction=0.5,
            seed=0,
            group_ids=source_ids.numpy(),
        )

        train_sources = set(source_ids[torch.from_numpy(train_idx)].tolist())
        eval_sources = set(source_ids[torch.from_numpy(eval_idx)].tolist())
        self.assertTrue(stratified)
        self.assertTrue(train_sources.isdisjoint(eval_sources))
        self.assertEqual(set(labels[torch.from_numpy(eval_idx)].tolist()), {0, 1})

    def test_load_generated_probe_inputs_uses_posterior_targets(self):
        posterior = torch.tensor(
            [
                [[0.7, 0.3]],
                [[0.2, 0.8]],
                [[0.6, 0.4]],
            ],
            dtype=torch.float32,
        )

        with TemporaryDirectory() as tmpdir:
            path = f"{tmpdir}/generated_bank.pt"
            torch.save(
                {
                    "posterior_mean_codes": posterior,
                    "source_cache_indices": torch.tensor([5, 6, 7], dtype=torch.long),
                },
                path,
            )
            args = Namespace(
                generated_bank_path=path,
                max_samples=None,
                subset_seed=0,
            )

            _, rows, targets, labels, split_group_ids = load_generated_probe_inputs(args)

        self.assertEqual(rows.tolist(), [0, 1, 2])
        self.assertTrue(torch.equal(targets, posterior))
        self.assertEqual(labels.tolist(), [[0], [1], [0]])
        self.assertEqual(split_group_ids.tolist(), [5, 6, 7])

    def test_load_indexed_feature_payload_normalizes_selected_rows(self):
        with TemporaryDirectory() as tmpdir:
            path = f"{tmpdir}/features.pt"
            torch.save(
                {
                    "features": torch.tensor(
                        [
                            [3.0, 4.0],
                            [0.0, 2.0],
                            [5.0, 0.0],
                        ],
                        dtype=torch.float32,
                    )
                },
                path,
            )

            features = load_indexed_feature_payload(path, torch.tensor([2, 0]))

        self.assertEqual(tuple(features.shape), (2, 2))
        self.assertTrue(torch.allclose(features.norm(dim=-1), torch.ones(2)))
        self.assertTrue(torch.allclose(features[0], torch.tensor([1.0, 0.0])))


if __name__ == "__main__":
    unittest.main()
