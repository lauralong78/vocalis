import numpy as np

from vocalis.audio.io import write_wav
from vocalis.cli import main


def _make_wav(tmp_path):
    sr = 22050
    t = np.linspace(0.0, 0.4, int(sr * 0.4), endpoint=False)
    y = 0.4 * np.sin(2 * np.pi * 220.0 * t)
    path = tmp_path / "in.wav"
    write_wav(path, y, sr)
    return path


def test_info(capsys):
    assert main(["info"]) == 0
    assert "vocalis" in capsys.readouterr().out


def test_g2p(capsys):
    assert main(["g2p", "hello"]) == 0
    assert "HH" in capsys.readouterr().out


def test_normalize(capsys):
    assert main(["normalize", "Dr. Smith"]) == 0
    assert "doctor" in capsys.readouterr().out


def test_no_command_prints_help():
    assert main([]) == 1


def test_features(tmp_path):
    inp = _make_wav(tmp_path)
    out = tmp_path / "mel.npy"
    assert main(["features", str(inp), "-o", str(out)]) == 0
    assert out.exists()
    assert np.load(out).shape[0] == 80


def test_reconstruct(tmp_path):
    inp = _make_wav(tmp_path)
    out = tmp_path / "out.wav"
    assert main(["reconstruct", str(inp), "-o", str(out), "--iters", "5"]) == 0
    assert out.exists()
