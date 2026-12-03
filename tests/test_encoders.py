import sys
import types

import pytest
from PIL import Image

torch = pytest.importorskip("torch")  # CI installs without torch

from scripts.temporal_clip_features import cache_meta, default_out  # noqa: E402
from soccer.encoders import FULL_FRAME_SIZE, build_encoder  # noqa: E402


class FakeProcessor:
    calls = []

    @classmethod
    def from_pretrained(cls, name):
        return cls()

    def __call__(self, images, return_tensors, **kwargs):
        FakeProcessor.calls.append(kwargs)
        return {"pixel_values": torch.zeros(len(images), 3, 2, 2)}


class FakeModel:
    @classmethod
    def from_pretrained(cls, name):
        return cls()

    def to(self, device):
        return self

    def eval(self):
        return self

    def __call__(self, pixel_values):
        return types.SimpleNamespace(last_hidden_state=torch.ones(pixel_values.shape[0], 5, 4))


@pytest.fixture
def fake_transformers(monkeypatch):
    FakeProcessor.calls = []
    monkeypatch.setitem(sys.modules, "transformers",
                        types.SimpleNamespace(AutoImageProcessor=FakeProcessor, AutoModel=FakeModel))
    return FakeProcessor.calls


def test_default_dinov2_keeps_the_processor_centre_crop(fake_transformers):
    enc = build_encoder("facebook/dinov2-base", "cpu")
    enc.encode_batch([Image.new("RGB", (1024, 576))])
    assert fake_transformers == [{}, {}]  # probe + batch, no overrides


def test_full_frame_turns_off_the_crop_and_resizes_the_whole_frame(fake_transformers):
    enc = build_encoder("facebook/dinov2-base", "cpu", full_frame=True)
    feats = enc.encode_batch([Image.new("RGB", (1024, 576))] * 2)
    assert feats.shape == (2, 4)
    expected = {"do_center_crop": False, "size": {"height": 224, "width": 392}}
    assert fake_transformers == [expected, expected]
    assert FULL_FRAME_SIZE["height"] % 14 == 0 and FULL_FRAME_SIZE["width"] % 14 == 0


def test_full_frame_is_refused_for_clip():
    with pytest.raises(ValueError, match="full_frame"):
        build_encoder("openai/clip-vit-base-patch32", "cpu", full_frame=True)


def test_full_frame_gets_its_own_output_dir_and_cache_fingerprint():
    cfg = {"data_root": "/data", "paths": {"features": "features"}}
    assert default_out(cfg, "facebook/dinov2-base", False).name == "temporal_dinov2-base"
    assert default_out(cfg, "facebook/dinov2-base", True).name == "temporal_dinov2-base_full"
    # centre-crop meta is unchanged, so existing caches stay valid
    assert cache_meta("facebook/dinov2-base", 60, False) == {"model": "facebook/dinov2-base", "max_frames": 60}
    assert cache_meta("facebook/dinov2-base", 60, True)["full_frame"] is True
