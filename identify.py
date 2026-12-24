"""Name the language of your own recordings: python identify.py clip.wav [more files]

It gives the same answer as the live demo in Notebook 3, without a notebook.
Run Notebooks 1 and 2 first, because it needs the classifier that Notebook 2 saves.
"""
from __future__ import annotations

import argparse
import sys
from math import gcd
from pathlib import Path

import joblib
import librosa
import numpy as np
import soundfile as sf
import torch
import transformers
from scipy.signal import resample_poly

SAMPLE_RATE, CLIP_SECONDS = 16000, 3
CLIP_LEN = SAMPLE_RATE * CLIP_SECONDS
MAX_CLIPS = 5                # the first 15 seconds of speech
LONGEST = 300                # only look for speech in the first five minutes
TEMPERATURE = 5.0            # chosen on the FLEURS dev clips in Notebook 3
SURE = 0.5                   # below this, the answer is "not sure"
NAMES = {"hi_in": "Hindi", "bn_in": "Bengali", "mr_in": "Marathi",
         "ta_in": "Tamil", "te_in": "Telugu", "or_in": "Odia"}
CLASSIFIER = Path(__file__).parent / "data" / "models" / "wav2vec2_classifier.joblib"


class CannotTell(Exception):
    """There is no answer for this recording. The message says why."""


# These four functions are the same as in Notebook 3. The tests check that.

def match_loudness(x, target=0.08):
    x = x * (target / (np.sqrt(np.mean(x ** 2)) + 1e-9))
    return x * min(1.0, 0.99 / (np.abs(x).max() + 1e-9))


def cut_clips(x, limit):
    x, _ = librosa.effects.trim(x, top_db=30)
    clips = []
    for start in range(0, len(x) - CLIP_LEN + 1, CLIP_LEN):
        clip = x[start:start + CLIP_LEN]
        db = 20 * np.log10(librosa.feature.rms(y=clip, frame_length=400, hop_length=160)[0] + 1e-6)
        if np.mean(db > db.max() - 30) >= 0.5:
            clips.append(match_loudness(clip))
        if len(clips) == limit:
            break
    return clips


def to_16k_mono(x, rate):
    x = np.asarray(x, dtype=np.float32)
    x = x.mean(axis=1) if x.ndim == 2 else x
    if rate == SAMPLE_RATE:
        return x
    shared = gcd(SAMPLE_RATE, int(rate))
    return resample_poly(x, SAMPLE_RATE // shared, int(rate) // shared).astype(np.float32)


def to_percentages(s, temperature):
    s = s / temperature
    p = np.exp(s - s.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def read_clips(file: Path) -> np.ndarray:
    """The speech in a sound file, as clips of 3 seconds."""
    if not file.is_file():
        raise CannotTell("there is no such file.")
    try:
        with sf.SoundFile(file) as sound:
            rate, x = sound.samplerate, sound.read(LONGEST * sound.samplerate, dtype="float32")
    except sf.LibsndfileError:
        raise CannotTell("this file cannot be read. WAV, FLAC, OGG and MP3 work.") from None
    if x.size == 0 or np.abs(x).max() < 0.01:
        raise CannotTell("there is nothing to hear.")
    clips = cut_clips(to_16k_mono(x, rate), limit=MAX_CLIPS)
    if not clips:
        raise CannotTell("this needs at least 3 seconds of speech.")
    return np.stack(clips)


class LanguageModel:
    """wav2vec2 up to the best layer, and the classifier from Notebook 2."""

    def __init__(self, classifier_file: Path):
        saved = joblib.load(classifier_file)
        self.classifier = saved["classifier"]
        self.names = [NAMES.get(code, code) for code in saved["languages"]]
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.number_type = torch.float32 if self.device == "cpu" else torch.float16
        transformers.logging.set_verbosity_error()
        model = transformers.AutoModel.from_pretrained(saved["wav2vec2"]).eval()
        model.encoder.layers = model.encoder.layers[:saved["layer"]]     # the later layers are not used
        model.encoder.layer_norm = torch.nn.Identity()
        self.wav2vec2 = model.to(self.device, self.number_type)

    @torch.inference_mode()
    def chances(self, clips: np.ndarray) -> dict[str, float]:
        """How likely each language is, with the most likely one first."""
        x = torch.from_numpy(clips)
        x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-7)
        features = self.wav2vec2(x.to(self.device, self.number_type)).last_hidden_state.float().mean(1).cpu().numpy()
        scores = self.classifier.decision_function(features).mean(axis=0, keepdims=True)
        chance = dict(zip(self.names, to_percentages(scores, TEMPERATURE)[0].tolist()))
        return dict(sorted(chance.items(), key=lambda item: -item[1]))


def describe(chances: dict[str, float]) -> str:
    (best, sure), (second, less), *_ = chances.items()
    answer = best if sure >= SURE else f"not sure. The closest match is {best}"
    return f"{answer} ({sure:.0%}), then {second} ({less:.0%})"


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Name the language of recordings: Hindi, Bengali, Marathi, Tamil, Telugu or Odia.")
    parser.add_argument("files", nargs="+", type=Path, metavar="file", help="WAV, FLAC, OGG or MP3")
    parser.add_argument("--classifier", type=Path, default=CLASSIFIER,
                        help="the file from Notebook 2. Only use one you trust, because loading it can run code")
    options = parser.parse_args(arguments)
    if not options.classifier.is_file():
        parser.error(f"{options.classifier} is missing. Run Notebooks 1 and 2 first, or copy it from your Google Drive.")

    model, failed = None, False
    for file in options.files:
        try:
            clips = read_clips(file)
            if model is None:
                print("Loading wav2vec2. The first time, this downloads 1.3 GB.", file=sys.stderr)
                model = LanguageModel(options.classifier)
            print(f"{file}: {describe(model.chances(clips))}")
        except CannotTell as problem:
            print(f"{file}: {problem}", file=sys.stderr)
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
