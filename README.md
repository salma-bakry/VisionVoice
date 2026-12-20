# VisionVoice

VisionVoice turns images of printed English text into editable text and a playable voice note. The project uses a character classifier trained by the team with HOG features and an RBF support vector machine (SVM).

## Features

- Upload PNG or JPEG images through a Streamlit interface.
- Preprocess the image and segment it into character crops.
- Recognize 62 classes: digits, uppercase letters and lowercase letters.
- Edit the reconstructed text before generating speech.
- Play, pause and download the generated WAV audio.

## Requirements

- Python 3.12 was used during development.
- Windows with an installed speech voice and PowerShell is required for WAV generation.
- The trained model must be available at `dataset/processed/ocr_svm_normalized.pkl`.

Install the Python dependencies from the project root:

```powershell
python -m pip install numpy opencv-python scikit-image scikit-learn joblib streamlit
```

For the optional visual experiments and the original direct-speech test:

```powershell
python -m pip install matplotlib pyttsx3
```

## Run the app

From the project root:

```powershell
python -m streamlit run app.py
```

1. Choose a clear image containing printed English text.
2. Select **Recognize text**.
3. Review and edit the recognized text.
4. Select **Generate voice note**.
5. Use the audio player or download the WAV file.

The model and dataset are stored under `dataset/`, which is ignored by Git in this project. Obtain the trained model from the project team before running the app on another computer. Training also requires the raw dataset.

## How it works

1. **Preprocessing** converts the image to grayscale, thresholds it and estimates rotation. The app passes the deskewed image to segmentation.
2. **Segmentation** uses horizontal and vertical projections to locate lines and character crops.
3. **Normalization** crops whitespace and centers each character on a 32 × 32 canvas.
4. **HOG** represents each crop with 324 features.
5. **SVM** predicts a character from the 62 trained classes.
6. **Text reconstruction** orders the character boxes and estimates spaces and line breaks.
7. **Speech generation** uses the installed Windows speech voice to create a WAV from the edited text.

## Project structure

```text
VisionVoice/
├── app.py                    Streamlit interface
├── src/                      Runtime modules
│   ├── preprocessing.py
│   ├── segmentation.py
│   ├── normalize.py
│   ├── recognize.py
│   ├── rebuild_text.py
│   ├── speech_audio.py
│   └── speech.py             Original direct-speech helper
├── scripts/
│   ├── data/                 Dataset inspection and preparation
│   ├── training/             HOG extraction and SVM training
│   └── evaluation/           Validation experiments and final evaluation
├── experiments/              Manual visual checks and demos
├── test_images/              Sample inputs
└── dataset/
    ├── raw/                  Original dataset
    └── processed/            Splits, features, models and results
```

## Model and results

The project uses the English font subset of Chars74K. The prepared dataset contains 62,992 isolated character images.

| Split | Images |
| --- | ---: |
| Training | 44,094 |
| Validation | 9,449 |
| Test | 9,449 |

| Experiment | Accuracy |
| --- | ---: |
| Original SVM, validation | 87.46% |
| Normalized SVM, validation | 89.78% |
| Normalized SVM, held-out test | 90.04% |

The selected model uses an RBF kernel, `C=10` and `gamma="scale"`. Its test macro F1 score is **0.9001**.

These metrics measure isolated-character classification. Full-image transcription also depends on segmentation and image quality.

## Reproduce training

Place the Chars74K English font data under `dataset/raw/English/Fnt`. Run these commands from the project root:

```powershell
python -m scripts.data.dataset_preparation
python -m scripts.training.hog_normalized
python -m scripts.training.train_svm_normalized
```

These scripts write data or model files under `dataset/processed/`. Back up existing results first if you want to preserve them.

For validation error analysis:

```powershell
python -m scripts.evaluation.evaluate_svm_normalized
```

After selecting the model, the held-out evaluation can be run with:

```powershell
python -m scripts.evaluation.final_evaluation
```

Keep the test set out of parameter selection. The final evaluation writes a report under `dataset/processed/`.

## Limitations

- The model is trained on isolated printed English letters and digits.
- Punctuation, handwriting and other scripts have no trained classes.
- Touching letters, noisy backgrounds and uneven lighting can affect segmentation.
- Similar shapes such as uppercase O, lowercase o and zero can be confused.
- The random image split may include similar font variants across sets.

