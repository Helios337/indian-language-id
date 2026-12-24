# Indian Spoken Language Identifier

This project listens to 3 seconds of speech and names the language: Hindi, Bengali, Marathi, Tamil, Telugu or Odia.

It compares a small CNN trained from scratch with a pretrained speech model (wav2vec2).
It then tests both on recordings from sources they have never seen, and on phone-quality audio.

![Spectrograms of one clip in each of the six languages](images/spectrograms.png)

## Results

The scores are balanced accuracy, so every language counts equally.
Guessing gives 17%.

| Test audio | Small CNN | wav2vec2 |
|---|---|---|
| FLEURS, new speakers | 44% | **72%** |
| Radio news, new source (5 languages, no Odia) | 30% | **67%** |
| Studio speech, new source | 30% | **67%** |
| FLEURS, phone quality | 36% | **68%** |
| Radio news, phone quality | 24% | **67%** |
| Studio speech, phone quality | 27% | **63%** |

![Scores for both models on each test source](images/results.png)

The CNN row uses the best of three training runs, chosen on the dev set.
The average of the three runs on FLEURS is 42%.

## What I learned

**A test set from the same source can be misleading.**
The CNN scored 92% on Bengali in FLEURS, but only 22% on radio news.
It was mostly recognising the recordings, not the language.

**A random split can make a useless model look good.**
I trained a classifier on four simple facts about each recording, such as loudness and background noise.
It scored about 72% on a random split, but only 21% on new speakers.

**The middle layers of wav2vec2 know the most about language.**
Layer 12 of 24 scored 71% on the dev set, and the last layer scored 48%.
Removing the unused layers cut the model from 315 to 164 million parameters with the same output.

**Models can be too sure of themselves.**
On radio news, wav2vec2 claimed 93% confidence but was right 67% of the time.
After temperature scaling, it claimed 70%.

## Known weaknesses

![Correct answers for each language and source](images/per_language.png)

- **Hindi drops from 84% to about 26% on new sources.** The model calls most of those clips Marathi. The cause is not proven. One possible reason is that the Marathi training recordings had the quietest background.
- **The high Marathi scores on new sources are partly inflated**, because the model says "Marathi" too often there.
- **The tests on new sources are small**, with 120 to 160 clips per language. The studio set has only 2 to 4 speakers per language.
- **The FLEURS test set is unbalanced.** All Bengali test voices are male, and nearly all Odia ones are female.
- **The model only knows six languages.** It may name one of them even if you speak another language.

Next, I would train on more sources and add background noise to the training clips.

## How it works

```mermaid
flowchart TD
    speech["3 seconds of speech"] --> clean["Trim silence and match the loudness"]
    clean --> spec["Log-mel spectrogram"]
    spec --> cnn["Small CNN<br/>trained from scratch"]
    clean --> w2v["wav2vec2, layer 12<br/>used without changes"]
    w2v --> lda["LDA classifier"]
    cnn --> test["Tests on new speakers,<br/>new sources and phone audio"]
    lda --> test
    test --> demo["Live demo<br/>language, or Not sure"]
```

1. **Prepare the data.** Trim silence, cut 3-second clips and match the loudness. Training uses equal numbers of male and female recordings.
2. **Train a small CNN** (0.24 million parameters) on log-mel spectrograms.
3. **Use wav2vec2 without changing it.** Average the output of layer 12 over time, then train a simple classifier (LDA) on it.
4. **Test honestly.** Use new speakers, two new sources and simulated phone audio (8 kHz, G.711 style).
5. **Run a live demo.** It says "Not sure" when its confidence is below 50%.

## Run it

The notebooks are made for Google Colab.
Run them in this order, because each one uses files saved by the one before.

| Notebook | What it does | GPU |
|---|---|---|
| [01_data_and_spectrograms.ipynb](01_data_and_spectrograms.ipynb) | Downloads speech, makes clips, checks for shortcuts | Not needed |
| [02_train_models.ipynb](02_train_models.ipynb) | Trains and compares both models | Recommended |
| [03_honest_test_and_demo.ipynb](03_honest_test_and_demo.ipynb) | Tests on new sources and phone audio, runs the demo | Recommended |

1. Open each notebook in [Google Colab](https://colab.research.google.com).
2. For Notebooks 2 and 3, choose **Runtime > Change runtime type > T4 GPU**.
3. Choose **Runtime > Run all**, and allow Google Drive access when asked.

To check that everything works first, set `QUICK_TEST = True` in all three notebooks.
Quick-test scores mean nothing, because the models see very little data.

To run on your own computer, install these packages first.
The notebooks then save their files in a `data` folder.

```bash
pip install jupyter torch transformers librosa soundfile scipy scikit-learn pandas matplotlib requests pyarrow huggingface_hub joblib "gradio>=5.20"
```

## Use it on your own recordings

```bash
python identify.py recording.wav another.mp3
```

It prints one line per file: the language, how sure the model is, and the runner-up.
Below 50% it says "not sure" instead of guessing.
It listens to the first 15 seconds of speech and gives the same answer as the demo in Notebook 3.

The command needs the classifier that Notebook 2 saves in `data/models/`.
If you ran the notebooks in Colab, copy `wav2vec2_classifier.joblib` there from `indian-language-id/models` in your Google Drive.
The first run also downloads wav2vec2 (1.3 GB).

## Test it

```bash
pip install -r tests/requirements.txt
pytest
```

The tests need no downloads, no GPU and no trained models.
They read the functions straight out of the notebooks and check that:

- every cell is valid, and the saved run was complete and in order;
- code that Notebook 3 repeats from Notebooks 1 and 2 still behaves the same;
- `identify.py` gives the same answers as the demo, with a tiny model in place of the real one;
- the clips, the spectrograms and the simulated phone line are what this page says they are;
- the numbers on this page are the ones the notebooks printed.

## Data and model credits

- [FLEURS](https://huggingface.co/datasets/google/fleurs) by Google (CC BY 4.0): training and testing
- [Shrutilipi](https://huggingface.co/datasets/amithm3/shrutilipi) by AI4Bharat, from All India Radio news: testing only
- [IndicTTS](https://huggingface.co/SPRINGLab) by IIT Madras: testing only
- [wav2vec2 XLS-R 300M](https://huggingface.co/facebook/wav2vec2-xls-r-300m) by Meta: pretrained model

The datasets are not included in this repository, except for a few short FLEURS example clips inside Notebook 1.
Check each source's licence before you reuse its data.

## Licence

The code is under the [MIT License](LICENSE).
The speech clips and the pretrained model have their own licences, listed above.
