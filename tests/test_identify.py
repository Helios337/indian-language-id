"""The command must give the same answers as the demo in Notebook 3. A tiny model stands in for the real one."""
import re

import joblib
import numpy as np
import pytest
import soundfile as sf
import torch
import transformers
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import identify
import notebooks
from test_notebooks import RATE, voice

THIRD = notebooks.NAMES[2]


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    """Notebook 3 after loading its models, and the classifier file that both of them use."""
    folder, layer = tmp_path_factory.mktemp("model"), 2
    torch.manual_seed(0)
    config = transformers.Wav2Vec2Config(
        hidden_size=24, num_hidden_layers=4, num_attention_heads=2, intermediate_size=32, conv_dim=(16, 16, 16),
        conv_stride=(5, 8, 8), conv_kernel=(10, 8, 8), num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2,
        do_stable_layer_norm=True, feat_extract_norm="layer")         # built like the real one
    transformers.Wav2Vec2Model(config).save_pretrained(folder / "wav2vec2")

    scope = notebooks.load(THIRD)
    languages = list(scope["LANGUAGES"])
    model = transformers.AutoModel.from_pretrained(folder / "wav2vec2").eval()
    model.encoder.layers, model.encoder.layer_norm = model.encoder.layers[:layer], torch.nn.Identity()
    scope.update(wav2vec2=model, DEVICE="cpu", NUMBER_TYPE=torch.float32, temperature=identify.TEMPERATURE,
                 NAMES=list(scope["LANGUAGES"].values()))

    # Six made-up "languages": the same voice at different speeds and with different noise.
    clips = np.stack([scope["cut_clips"](sound(k, seed), limit=1)[0] for k in range(6) for seed in range(12)])
    truth = np.repeat(range(6), 12)
    x = torch.from_numpy(clips)
    x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-7)
    with torch.inference_mode():
        features = model(x).last_hidden_state.mean(1).numpy()
    # The noise keeps it unsure. A model that is always 100% sure would hide mistakes.
    noise = np.random.default_rng(0).normal(0, features.std(axis=0), features.shape)
    classifier = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
    scope["classifier"] = classifier.fit(features + noise, truth)
    saved = folder / "classifier.joblib"
    joblib.dump({"classifier": classifier, "layer": layer, "wav2vec2": str(folder / "wav2vec2"),
                 "languages": languages}, saved)
    return scope, saved


def sound(k: int, seed: int, seconds: float = 3.2) -> np.ndarray:
    x = voice(seconds * (1 + k / 4), seed)
    return np.interp(np.arange(int(seconds * RATE)) * (1 + k / 4), np.arange(len(x)), x).astype(np.float32)


def test_the_answer_is_the_one_from_the_demo(demo, tmp_path, capsys):
    scope, classifier = demo
    model, answers = identify.LanguageModel(classifier), set()
    for k in range(6):
        file, rate = tmp_path / f"{k}.wav", [8000, 16000, 44100][k % 3]
        # Stereo with a different voice on each side, another one in the second half, and the
        # constant offset of a cheap microphone.
        left = np.concatenate([sound(k, seed=99, seconds=4), sound(k + 2, seed=98, seconds=4)])
        right = np.concatenate([sound(k + 1, seed=97, seconds=4), sound(k, seed=96, seconds=4)])
        time = np.arange(8 * rate) / rate * RATE
        x = np.stack([np.interp(time, np.arange(len(side)), side) for side in (left, right)], axis=1)
        sf.write(file, x.astype(np.float32) + 0.1, rate, subtype="FLOAT")
        text, expected = scope["identify"]((rate, sf.read(file, dtype="float32")[0]))

        assert model.chances(identify.read_clips(file)) == pytest.approx(expected, abs=0.01)
        assert identify.main([str(file), "--classifier", str(classifier)]) == 0
        printed, best = capsys.readouterr().out, max(expected, key=expected.get)
        assert printed.startswith(f"{file}: " + ("not sure" if "Not sure" in text else f"{best} ("))
        answers.add(best)
    assert len(answers) >= 3           # otherwise this test would prove little


def test_one_bad_file_does_not_stop_the_others(demo, tmp_path, capsys):
    bad = {"short.wav": voice(2), "silent.wav": np.zeros(5 * RATE), "empty.wav": np.zeros(0)}
    for name, x in bad.items():
        sf.write(tmp_path / name, x, RATE)
    (tmp_path / "notes.txt").write_text("This is not a sound.")
    sf.write(tmp_path / "good.flac", voice(4), RATE)
    files = [*bad, "notes.txt", "missing.wav", "good.flac"]

    code = identify.main([*(str(tmp_path / name) for name in files), "--classifier", str(demo[1])])

    shown = capsys.readouterr()
    assert code == 1
    assert "good.flac: " in shown.out and shown.out.count("\n") == 1
    for name, reason in [("short.wav", "at least 3 seconds"), ("silent.wav", "nothing to hear"),
                         ("empty.wav", "nothing to hear"), ("notes.txt", "WAV, FLAC, OGG and MP3 work"),
                         ("missing.wav", "no such file")]:
        assert re.search(rf"{re.escape(name)}: .*{reason}", shown.err)


def test_without_a_classifier_it_says_what_to_do(tmp_path, capsys):
    with pytest.raises(SystemExit) as stop:
        identify.main([str(tmp_path / "x.wav"), "--classifier", str(tmp_path / "nothing.joblib")])
    assert stop.value.code == 2
    assert "Run Notebooks 1 and 2 first" in capsys.readouterr().err


def test_it_says_when_it_is_not_sure():
    chances = {"Marathi": 0.41, "Hindi": 0.38, "Tamil": 0.21}
    assert identify.describe(chances) == "not sure. The closest match is Marathi (41%), then Hindi (38%)"
    assert identify.describe({"Tamil": 0.5, "Telugu": 0.5}) == "Tamil (50%), then Telugu (50%)"


def test_the_settings_are_the_ones_from_the_notebook():
    scope = notebooks.load(THIRD)
    assert identify.NAMES == scope["LANGUAGES"]
    assert (identify.SAMPLE_RATE, identify.CLIP_LEN) == (scope["SAMPLE_RATE"], scope["CLIP_LEN"])
    assert float(re.search(r"Temperature: ([\d.]+)", notebooks.printed(THIRD))[1]) == identify.TEMPERATURE
