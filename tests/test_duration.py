import pytest

torch = pytest.importorskip("torch")

from vocalis.models.duration import LengthRegulator, VariancePredictor  # noqa: E402


def test_variance_predictor_shape():
    predictor = VariancePredictor(32)
    assert predictor(torch.randn(2, 6, 32)).shape == (2, 6)


def test_length_regulator_single():
    regulator = LengthRegulator()
    x = torch.randn(1, 3, 8)
    out, lengths = regulator(x, torch.tensor([[2, 1, 3]]))
    assert out.shape == (1, 6, 8)
    assert lengths.tolist() == [6]


def test_length_regulator_batch_pads():
    regulator = LengthRegulator()
    x = torch.randn(2, 2, 4)
    out, lengths = regulator(x, torch.tensor([[1, 1], [2, 3]]))
    assert out.shape == (2, 5, 4)
    assert lengths.tolist() == [2, 5]
