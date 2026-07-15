# End-of-Turn Detection using Handcrafted Speech Features

A real-time **End-of-Turn (EOT) Detection** system that predicts whether a speaker has finished speaking or is only pausing during a conversation. The project uses **handcrafted acoustic features** extracted from the speech signal and a **Gradient Boosting Classifier** trained entirely from scratch.

The system is fully **causal**, meaning it only analyzes audio available **before the pause begins**, making it suitable for real-time conversational AI applications.

---

## Overview

In spoken conversations, pauses do not always indicate that a speaker has finished talking. A voice assistant must decide whether to:

- Wait for the speaker to continue (**Hold**)
- Respond immediately (**End-of-Turn**)

Instead of relying solely on silence duration, this project analyzes acoustic and prosodic cues immediately before each pause to determine whether the speaker has completed their utterance.

---

## Features

The model extracts **18 handcrafted speech features** from a **1.5-second causal window** preceding each pause.

### Energy Features

- Energy slope
- Mean RMS energy
- Final RMS energy
- Short-term vs. long-term energy ratio

### Pitch Features

- Voiced fraction
- Pitch slope
- Final pitch
- Pitch range
- Pitch standard deviation
- Tail pitch slope
- Final voiced segment duration

### Spectral Features

- Zero Crossing Rate (ZCR)
- Speaking-rate proxy (onset density)
- Spectral centroid mean
- Spectral centroid near pause
- Spectral centroid slope

### Context Features

- Turn duration so far
- Analysis window duration

---

## Model

- Gradient Boosting Classifier (Scikit-learn)
- Trained entirely from scratch
- No pretrained models or downloaded weights
- 5-Fold Group Cross Validation
- Turn-level grouping to prevent data leakage

---

## Project Structure

```text
End-of-Turn-Detection/
│
├── eot_data/
│   ├── english/
│   └── hindi/
│
├── starter/
│
├── features.py
├── train.py
├── predict.py
├── score.py
│
├── predictions_en.csv
├── predictions_hi.csv
│
├── SUMMARY.html
├── RUNLOG.md
├── NOTES.md
│
├── .gitignore
└── README.md
```

---

## Installation

Clone the repository

```bash
git clone https://github.com/gowthamlaptop17-cloud/End-of-Turn-Detection.git
cd End-of-Turn-Detection
```

Create a virtual environment (recommended)

```bash
python -m venv env
```

### Linux / macOS

```bash
source env/bin/activate
```

### Windows

```bash
env\Scripts\activate
```

Install the required libraries

```bash
pip install numpy pandas librosa scikit-learn joblib
```

---

## Training

Train the model

```bash
python train.py
```

The trained classifier is saved as:

```text
model.joblib
```

---

## Prediction

### English Dataset

```bash
python predict.py --data_dir eot_data/english --out predictions_en.csv
```

### Hindi Dataset

```bash
python predict.py --data_dir eot_data/hindi --out predictions_hi.csv
```

`predict.py` works on any folder following the provided dataset structure and produces a CSV containing:

```text
turn_id,pause_index,p_eot
```

where `p_eot` is the predicted probability that the pause corresponds to an End-of-Turn.

---

## Evaluation

### English

```bash
python score.py --data_dir eot_data/english --pred predictions_en.csv
```

### Hindi

```bash
python score.py --data_dir eot_data/hindi --pred predictions_hi.csv
```

---

## Results

### English Dataset

- **AUC:** 0.958
- **Mean Response Delay:** 439 ms
- **Interrupted Turns:** 4.0%

### Hindi Dataset

- **AUC:** 0.977
- **Mean Response Delay:** 398 ms
- **Interrupted Turns:** 5.0%

### Baseline (Silence-Only)

- **Mean Response Delay:** ~1600 ms

The proposed approach significantly reduces response latency compared to the silence-only baseline while maintaining the interruption rate below the required 5% threshold.

---

## Methodology

1. Load only the audio preceding each pause (causal processing).
2. Extract handcrafted acoustic and prosodic features.
3. Train a Gradient Boosting classifier from scratch.
4. Predict the probability of an End-of-Turn (EOT).
5. Evaluate using AUC, response delay, and interrupted-turn rate.

---

## Deliverables

| File | Description |
|------|-------------|
| `predict.py` | Generates End-of-Turn predictions for unseen datasets. |
| `predictions_en.csv` | Predictions for the English dataset. |
| `predictions_hi.csv` | Predictions for the Hindi dataset. |
| `SUMMARY.html` | Solution overview, methodology, results, and human vs. AI contribution. |
| `RUNLOG.md` | Experiment history, evaluation scores, and observations from each run. |
| `NOTES.md` | Signal analysis, limitations, and future improvements. |

---

## Technologies Used

- Python
- NumPy
- Pandas
- Librosa
- Scikit-learn
- Joblib

---

## Key Features

- Real-time causal inference
- Uses only speech observed before the pause boundary
- No pretrained models or external weights
- Handcrafted acoustic feature engineering
- Lightweight Gradient Boosting classifier
- Language-independent acoustic features
- Supports both English and Hindi datasets

---

## Future Improvements

- Speaker-specific feature normalization
- Additional prosodic and temporal features
- Language-specific calibration
- Streaming inference for real-time deployment
- Exploration of lightweight sequential models

---

## Author

**Metla Gowtham Venkata Mahesh**

GitHub: https://github.com/gowthamlaptop17-cloud
