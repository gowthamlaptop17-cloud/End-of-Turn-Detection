# End-of-Turn Detection using Handcrafted Speech Features

A real-time **End-of-Turn (EOT) Detection** system that predicts whether a speaker has finished speaking or is only pausing during a conversation. The project uses **handcrafted acoustic features** extracted from the speech signal and a **Gradient Boosting classifier** trained entirely from scratch.

The system is fully **causal**, meaning it only analyzes audio available **before the pause begins**, making it suitable for real-time conversational AI applications.

---

## Overview

In spoken conversations, pauses do not always indicate that a speaker has finished talking. A voice assistant must decide whether to:

- Wait for the speaker to continue (**Hold**)
- Respond immediately (**End of Turn**)

Instead of relying on silence duration alone, this project analyzes speech prosody and acoustic characteristics before each pause to make the decision.

---

## Features

The model extracts **18 handcrafted speech features** from a 1.5-second causal window before each pause.

### Energy Features
- Energy slope
- Mean RMS energy
- Final RMS energy
- Short-term vs long-term energy ratio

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
- Speaking rate (onset density)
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
- No pretrained models
- 5-fold Group Cross Validation
- Turn-level grouping to prevent data leakage

---

## Project Structure

```
End-of-Turn-Detection/
│
├── eot_data/
│   ├── english/
│   └── hindi/
│
├── features.py
├── train.py
├── predict.py
├── score.py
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

Activate

### Linux / macOS

```bash
source env/bin/activate
```

### Windows

```bash
env\Scripts\activate
```

Install dependencies

```bash
pip install numpy pandas librosa scikit-learn joblib
```

---

## Training

Train the classifier

```bash
python train.py
```

The trained model will be saved as

```
model.joblib
```

---

## Prediction

English

```bash
python predict.py --data_dir eot_data/english --out predictions_en.csv
```

Hindi

```bash
python predict.py --data_dir eot_data/hindi --out predictions_hi.csv
```

---

## Evaluation

English

```bash
python score.py --data_dir eot_data/english --pred predictions_en.csv
```

Hindi

```bash
python score.py --data_dir eot_data/hindi --pred predictions_hi.csv
```

---

## Results

### English Dataset

- AUC: **0.958**
- Mean Response Delay: **439 ms**
- Interrupted Turns: **4.0%**

### Hindi Dataset

- AUC: **0.977**
- Mean Response Delay: **398 ms**
- Interrupted Turns: **5.0%**

The proposed approach significantly reduces response latency compared to a silence-only baseline while maintaining the required interruption constraint.

---

## Methodology

1. Load only the audio preceding each pause.
2. Extract handcrafted prosodic and spectral features.
3. Train a Gradient Boosting classifier.
4. Predict the probability of End-of-Turn.
5. Evaluate using response delay and interruption rate.

---

## Technologies Used

- Python
- NumPy
- Pandas
- Librosa
- Scikit-learn
- Joblib

---

## Key Characteristics

- Real-time causal inference
- No future audio used
- No pretrained models
- Lightweight feature engineering
- Language-independent acoustic features
- Supports both English and Hindi datasets

---

## Future Improvements

- Additional prosodic features
- Better speaker normalization
- Language-specific calibration
- Temporal ensemble models
- Real-time streaming implementation

---

## Author

**Metla Gowtham Venkata Mahesh**

GitHub: https://github.com/gowthamlaptop17-cloud
