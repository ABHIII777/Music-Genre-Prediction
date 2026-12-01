# Music Genre Prediction

A deep-learning audio classification pipeline that predicts song genres from raw audio using 128-band Mel spectrograms and a Convolutional Neural Network (CNN) in TensorFlow/Keras.

---

## Overview

Because genre is a song-level property while CNNs operate on fixed-size inputs, this pipeline splits full audio tracks into **5-second chunks**, transforms each chunk into a normalized **128-band Mel spectrogram**, classifies each chunk with a CNN, and aggregates chunk predictions via **majority voting** to produce a song-level genre and confidence score.

---

## Pipeline & Architecture

- **Audio Preprocessing (`librosa`)**:
  - Sample rate: `22,050 Hz`, chunk duration: `5s`, `n_mels = 128`, fixed frame width: `216` (padded or truncated).
  - Silence filtering: skips chunks with mean absolute amplitude `< 0.01`.
  - Per-chunk standardization (`(mel - mean) / (std + 1e-6)`).
- **Data Augmentation**:
  - Random Gaussian noise injection (`0.003 * randn`).
  - Random time stretching (`rate` between `0.9` and `1.1`).
- **Model Training (`TensorFlow / Keras`)**:
  - Multi-block CNN trained for up to `30` epochs (`batch_size = 32`) with class weighting (`compute_class_weight`) to handle class imbalance.
  - Exports trained weights (`genre_cnn.h5`) and label mappings for inference.
- **Song-Level Inference (`predict_song`)**:
  - Splits an input audio file into 5-second chunks, runs Mel spectrogram extraction and CNN inference per chunk, and aggregates predictions into a final song-level genre.

---

## Project Structure

```text
Music-Genre-Prediction/
└── DL_PROJECT.ipynb    # End-to-end training, evaluation, and song-level inference notebook
```

---

## Tech Stack

- **Python**, **TensorFlow / Keras**, **Librosa**, **NumPy**, **scikit-learn**

---

## Getting Started

1. Open `DL_PROJECT.ipynb` in Google Colab or Jupyter.
2. Install dependencies:
   ```bash
   pip install librosa tensorflow scikit-learn
   ```
3. Point `DATASET_PATH` to your genre-labeled audio chunk directory (or mount Google Drive) and run the training and prediction cells.
