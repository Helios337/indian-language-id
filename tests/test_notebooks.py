import re

import numpy as np
import pytest
import torch

import notebooks

FIRST, SECOND, THIRD = notebooks.NAMES
RATE = 16_000


@pytest.fixture(scope="module")
def code():
    return {name: notebooks.load(name) for name in notebooks.NAMES}


def voice(seconds: float, seed: int = 0) -> np.ndarray:
    """A made-up sound with a changing pitch and some noise, about as loud as speech."""
    time = np.arange(int(RATE * seconds)) / RATE
    pitch = 180 + 60 * np.sin(2 * np.pi * 1.5 * time)
    tone = sum(np.sin(2 * np.pi * k * np.cumsum(pitch) / RATE) / k for k in range(1, 12))
    noise = np.random.default_rng(seed).normal(0, 0.05, len(time))
    return (0.1 * (tone + noise)).astype(np.float32)


# The notebooks themselves

@pytest.mark.parametrize("name", notebooks.NAMES)
def test_every_code_cell_is_valid_python(name):
    for cell in notebooks.code_cells(name):
        notebooks.parse(cell)


@pytest.mark.parametrize("name", notebooks.NAMES)
def test_the_saved_run_was_complete_and_in_order(name):
    cells = notebooks.code_cells(name)
    assert [cell.execution_count for cell in cells] == list(range(1, len(cells) + 1))
    assert not [output.ename for cell in cells for output in cell.outputs if output.output_type == "error"]


@pytest.mark.parametrize("setting", ["LANGUAGES", "SAMPLE_RATE", "CLIP_SECONDS", "CLIP_LEN", "SEED"])
def test_the_notebooks_use_the_same_settings(code, setting):
    values = [scope[setting] for scope in code.values() if setting in scope]
    assert len(values) >= 2
    assert all(value == values[0] for value in values)


# Code that is repeated in a later notebook must still do the same thing

def test_both_spectrograms_are_the_same(code):
    x = voice(3)
    stored = (x * 32767).astype(np.int16)
    trained_on = code[SECOND]["log_mel"](stored)
    tested_on = code[THIRD]["log_mel"](stored.astype(np.float32) / 32767)
    assert trained_on.shape == (64, 301)
    np.testing.assert_allclose(trained_on, tested_on, atol=2e-3)


def test_both_cnns_are_the_same(code):
    torch.manual_seed(0)
    trained, tested = code[SECOND]["SmallCNN"]().eval(), code[THIRD]["SmallCNN"]().eval()
    tested.load_state_dict(trained.state_dict())
    x = torch.randn(2, 64, 301)
    assert trained(x).shape == (2, 6)
    torch.testing.assert_close(trained(x), tested(x))


@pytest.mark.parametrize("function", ["match_loudness", "phone_quality"])
def test_both_sound_functions_are_the_same(code, function):
    x = voice(3)
    np.testing.assert_allclose(code[FIRST][function](x), code[THIRD][function](x))


# What the functions do

def test_clips_are_three_seconds_and_equally_loud(code):
    quiet, loud = voice(7) * 0.1, voice(7) * 2
    for x in (quiet, loud):
        clips = code[THIRD]["cut_clips"](x, limit=5)
        assert len(clips) == 2
        for clip in clips:
            assert len(clip) == 3 * RATE
            assert np.sqrt(np.mean(clip ** 2)) == pytest.approx(0.08, rel=0.01)
            assert np.abs(clip).max() <= 0.99


def test_silence_and_short_recordings_give_no_clip(code):
    cut = code[THIRD]["cut_clips"]
    mostly_silent = np.zeros(4 * RATE, dtype=np.float32)
    mostly_silent[:1600] = mostly_silent[-1600:] = voice(0.1)
    assert cut(mostly_silent, limit=5) == []
    assert cut(voice(2), limit=5) == []
    assert len(cut(voice(20), limit=5)) == 5


@pytest.mark.parametrize("rate", [8000, 16000, 44100, 48000])
def test_any_recording_becomes_16k_mono(code, rate):
    time = np.arange(2 * rate) / rate
    stereo = np.stack([np.sin(2 * np.pi * 440 * time)] * 2, axis=1)
    x = code[THIRD]["to_16k_mono"](stereo, rate)
    assert x.dtype == np.float32
    assert x.shape == (2 * RATE,)
    loudest = np.fft.rfftfreq(len(x), 1 / RATE)[np.abs(np.fft.rfft(x)).argmax()]
    assert loudest == pytest.approx(440, abs=1)


def test_a_phone_line_removes_sound_above_4_khz(code):
    time = np.arange(3 * RATE) / RATE
    low, high = (0.5 * np.sin(2 * np.pi * f * time).astype(np.float32) for f in (1000, 6000))
    phone = code[THIRD]["phone_quality"]
    assert len(phone(low)) == len(low)
    assert np.std(phone(low)) == pytest.approx(np.std(low), rel=0.05)
    assert np.std(phone(high)) < 0.05 * np.std(high)


def test_balanced_accuracy_counts_each_language_equally(code):
    truth = np.array([0] * 90 + [1] * 10)
    always_the_first = np.zeros(100, dtype=int)
    assert code[FIRST]["balanced_accuracy"](truth, always_the_first) == 0.5
    assert code[SECOND]["balanced_accuracy"](truth, always_the_first) == 50


def test_temperature_lowers_confidence_but_not_the_answer(code):
    scores = np.array([[2.0, 1.0, 0.0], [1000.0, 0.0, -1000.0]])
    sure, calm = (code[THIRD]["to_percentages"](scores, t) for t in (1, 5))
    for chance in (sure, calm):
        np.testing.assert_allclose(chance.sum(axis=1), 1)
        assert (chance.argmax(axis=1) == 0).all()
    assert calm[0, 0] < sure[0, 0]


# The numbers in the README must be the ones the notebooks printed

README = (notebooks.ROOT / "README.md").read_text(encoding="utf-8")


def test_the_readme_gives_the_right_model_size(code):
    millions = sum(p.numel() for p in code[SECOND]["SmallCNN"]().parameters()) / 1e6
    assert f"({millions:.2f} million parameters)" in README


def test_the_readme_repeats_the_saved_results():
    output = notebooks.printed(THIRD)
    before, after = re.search(r"Kept 12 of 24 layers: (\d+) -> (\d+) million", output).groups()
    assert f"from {before} to {after} million parameters" in README
    said, right = re.search(r"Before: it says (\d+)% sure on average, and is right (\d+)%", output).groups()
    assert f"claimed {said}% confidence but was right {right}% of the time" in README
    calmer = re.search(r"After temperature scaling: it says (\d+)%", output)[1]
    assert f"After temperature scaling, it claimed {calmer}%" in README
    cnn, wav2vec2 = (re.search(rf"{model}: FLEURS \d+%, radio news (\d+)%", output)[1]
                     for model in ("Small CNN", "wav2vec2"))
    assert re.search(rf"\| Radio news, new source .*\| {cnn}% \| \*\*{wav2vec2}%\*\* \|", README)
