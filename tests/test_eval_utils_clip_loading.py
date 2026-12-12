import unittest
from unittest import mock

from scripts.eval.eval_utils import load_clip_model


class ClipLoadingTests(unittest.TestCase):
    def _load(self, **kwargs):
        with mock.patch("transformers.CLIPProcessor.from_pretrained") as processor, mock.patch(
            "transformers.CLIPModel.from_pretrained"
        ) as model:
            load_clip_model("openai/clip-vit-base-patch32", "cpu", **kwargs)
        return processor, model

    def test_defaults_to_local_cache_only(self):
        processor, model = self._load()
        processor.assert_called_once_with("openai/clip-vit-base-patch32", local_files_only=True)
        model.assert_called_once_with("openai/clip-vit-base-patch32", local_files_only=True)

    def test_downloads_when_allowed(self):
        processor, model = self._load(local_files_only=False)
        processor.assert_called_once_with("openai/clip-vit-base-patch32", local_files_only=False)
        model.assert_called_once_with("openai/clip-vit-base-patch32", local_files_only=False)


if __name__ == "__main__":
    unittest.main()
