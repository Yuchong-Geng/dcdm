import unittest

import torch
import torch.nn.functional as F

from scripts.eval.eval_concept_cac_ablation import (
    apply_probability_intervention,
    choose_second_high_control_concepts,
    cosine_direction_consistency,
    sample_posterior_codes_from_logits,
)


class ConceptCACAblationTests(unittest.TestCase):
    def test_probability_intervention_renormalizes_target_group(self):
        codes = torch.tensor(
            [
                [[0.2, 0.3, 0.5], [0.4, 0.6, 0.0]],
                [[0.1, 0.8, 0.1], [0.2, 0.2, 0.6]],
            ],
            dtype=torch.float32,
        )

        ablated = apply_probability_intervention(
            codes,
            group_idx=0,
            concept_indices=torch.tensor([1, 1]),
            multiplier=0.0,
        )

        self.assertTrue(torch.allclose(ablated[:, 0].sum(dim=-1), torch.ones(2)))
        self.assertTrue(torch.allclose(ablated[:, 1], codes[:, 1]))
        self.assertTrue(torch.allclose(ablated[:, 0, 1], torch.zeros(2)))
        self.assertAlmostEqual(float(ablated[0, 0, 0]), 0.2 / 0.7, places=6)
        self.assertAlmostEqual(float(ablated[1, 0, 2]), 0.1 / 0.2, places=6)

    def test_probability_intervention_supports_rowwise_concepts(self):
        codes = torch.tensor(
            [
                [[0.2, 0.3, 0.5]],
                [[0.1, 0.8, 0.1]],
            ],
            dtype=torch.float32,
        )

        halved = apply_probability_intervention(
            codes,
            group_idx=0,
            concept_indices=torch.tensor([0, 2]),
            multiplier=0.5,
        )

        self.assertTrue(torch.allclose(halved[:, 0].sum(dim=-1), torch.ones(2)))
        self.assertLess(float(halved[0, 0, 0]), float(codes[0, 0, 0]))
        self.assertLess(float(halved[1, 0, 2]), float(codes[1, 0, 2]))

    def test_cosine_direction_consistency_uses_pairwise_off_diagonal(self):
        directions = F.normalize(
            torch.tensor(
                [
                    [1.0, 0.0],
                    [1.0, 0.0],
                    [0.0, 1.0],
                ],
                dtype=torch.float32,
            ),
            dim=-1,
        )

        score = cosine_direction_consistency(directions)

        self.assertAlmostEqual(score, 1.0 / 3.0, places=6)

    def test_sample_posterior_codes_from_logits_is_simplex_and_seeded(self):
        logits = torch.tensor(
            [
                [[1.0, 0.5, -0.5], [0.1, 0.2, 0.3]],
                [[-0.2, 0.4, 0.8], [2.0, 1.0, -1.0]],
            ],
            dtype=torch.float32,
        )
        posterior_config = {
            "dirichlet_alpha_activation": "softplus",
            "dirichlet_tau": 1.0,
            "dirichlet_prior_eps": 1e-4,
            "dirichlet_kappa": 4.0,
            "dirichlet_exp_logit_min": -10.0,
            "dirichlet_exp_logit_max": 10.0,
        }

        sampled_a = sample_posterior_codes_from_logits(logits, posterior_config, seed=123)
        sampled_b = sample_posterior_codes_from_logits(logits, posterior_config, seed=123)

        self.assertTrue(torch.allclose(sampled_a, sampled_b))
        self.assertTrue(torch.allclose(sampled_a.sum(dim=-1), torch.ones(2, 2), atol=1e-6))
        self.assertTrue(torch.all(sampled_a >= 0))

    def test_second_high_control_concepts_select_highest_non_target(self):
        codes = torch.tensor(
            [
                [[0.10, 0.50, 0.30, 0.10]],
                [[0.70, 0.20, 0.05, 0.05]],
                [[0.10, 0.35, 0.40, 0.15]],
            ],
            dtype=torch.float32,
        )

        controls = choose_second_high_control_concepts(
            codes,
            group_idx=0,
            target_concept_idx=0,
        )

        self.assertTrue(torch.equal(controls, torch.tensor([1, 1, 2])))


if __name__ == "__main__":
    unittest.main()
