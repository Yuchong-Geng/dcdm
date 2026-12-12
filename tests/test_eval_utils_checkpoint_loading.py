import unittest
from unittest import mock

from scripts.eval.eval_utils import load_model_from_config


class DummyModel:
    def init_from_ckpt(self, path):
        self.loaded_path = path

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        return self


class CheckpointLoadingTests(unittest.TestCase):
    def test_full_checkpoint_does_not_require_training_preloads(self):
        config = """
model:
  class_path: dcdm.nn.ldcd.LDCD
  init_args:
    ckpt_path: models/old-full.ckpt
    unet_ckpt_path: models/old-unet.ckpt
    num_concepts: 24
"""
        model = DummyModel()
        with mock.patch("builtins.open", mock.mock_open(read_data=config)):
            with mock.patch(
                "scripts.eval.eval_utils.instantiate_from_config", return_value=model
            ) as instantiate:
                loaded = load_model_from_config("config.yaml", "model.ckpt", "cpu")

        self.assertIs(loaded, model)
        self.assertEqual(model.loaded_path, "model.ckpt")
        instantiate.assert_called_once_with(
            {"target": "dcdm.nn.ldcd.LDCD", "params": {"num_concepts": 24}}
        )


if __name__ == "__main__":
    unittest.main()
