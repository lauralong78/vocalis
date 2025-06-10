import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vocalis.models.acoustic import AcousticModel  # noqa: E402


def _small_model() -> "AcousticModel":
    return AcousticModel(
        vocab_size=50, d_model=32, n_heads=2, n_layers=2, d_inner=64, n_mels=80, kernel_size=3
    )


def test_forward_shapes():
    model = _small_model()
    tokens = torch.randint(1, 50, (1, 7))
    durations = torch.full((1, 7), 2, dtype=torch.long)
    mel, mel_post, log_dur = model(tokens, durations=durations)
    assert mel.shape == (1, 14, 80)
    assert mel_post.shape == (1, 14, 80)
    assert log_dur.shape == (1, 7)


def test_infer_returns_mel():
    model = _small_model()
    mel = model.infer([1, 2, 3, 4, 5])
    assert mel.ndim == 2
    assert mel.shape[0] == 80
    assert np.isfinite(mel).all()
