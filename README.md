# Sign Language Recognition Using CNN, MediaPipe and LSTM

## 1. Project Overview

This project aims to develop a computer vision application for sign language recognition using deep learning and hand landmark tracking.

The system combines image-based sign classification with real-time hand tracking and temporal gesture recognition.

It provides two complementary recognition approaches:
- **CNN:** Classifies static hand sign images.
- **MediaPipe + LSTM:** Tracks hand landmarks across video frames and recognizes predefined signs from temporal sequences.

## 2. Main Features

- Static hand sign recognition from uploaded images.
- Hand landmark detection and tracking using MediaPipe.
- Video-based sign recognition.
- Webcam-based gesture recognition.
- Temporal sequence analysis using LSTM.
- Prediction visualization and confidence display.

## 3. Technologies

- Python
- PyTorch
- Torchvision
- OpenCV
- MediaPipe Tasks
- Streamlit
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## 4. Dataset

### ASL Alphabet Dataset

The image classification component uses the ASL Alphabet dataset:
- 29 classes: A–Z, `del`, `nothing`, and `space`.
- 87,000 images.
- Stratified training, validation and test splits.

### Landmark Dataset

The temporal recognition component uses a custom dataset collected with a webcam:
- Five predefined classes: A, B, C, D and E.
- 30 sequences per class.
- 30 frames per sequence.
- 21 hand landmarks per frame.
- 63 features per frame (x, y, z).

## 5. Model Architecture

### CNN

A convolutional neural network is trained to classify static hand sign images.

### Hand Tracking

MediaPipe Hand Landmarker detects 21 hand landmarks in video frames.

### LSTM

The LSTM model processes sequences of 30 frames, each containing 63 landmark features, to recognize predefined signs.

## 6. Experimental Results

### CNN Model Comparison

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| CNN Baseline | 93.14% | 92.70% |
| CNN Improved | 99.61% | 99.55% |
| ResNet18 Transfer Learning | 97.25% | 96.96% |

The improved CNN achieved the best performance among the evaluated image classification models.

### LSTM Evaluation

- Test accuracy: 95.65%
- Test sequences: 23
- Recognized classes: A, B, C, D and E

The LSTM evaluation uses a small test set collected from the custom landmark dataset. Further testing with independent users and recording sessions is required to assess generalization.

## 7. Project Structure

```text
SignLanguageRecognition/
├── app.py
├── train.py
├── train_lstm.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── raw/
│   ├── splits/
│   ├── landmarks/
│   └── videos/
├── models/
│   ├── best_cnn.pth
│   ├── lstm_landmarks.pth
│   ├── lstm_classes.json
│   └── hand_landmarker.task
├── src/
│   ├── data/
│   ├── models/
│   └── tracking/
├── experiments/
│   └── results/
├── notebooks/
├── reports/
└── demo/
```

## 8. Installation

Clone the repository:

```bash
git clone https://github.com/rymzaier1/SignLanguageRecognition.git
cd SignLanguageRecognition
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the MediaPipe hand landmark model if it is not included in the repository:

```powershell
New-Item -ItemType Directory -Force models
Invoke-WebRequest `
  -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" `
  -OutFile "models/hand_landmarker.task"
```

## 9. Run the Application

Launch the Streamlit application:

```bash
streamlit run app.py
```

## 10. Model Training

Train the CNN:

```bash
python train.py --model cnn --epochs 1 --batch_size 16
```

Train the LSTM:

```bash
python train_lstm.py
```

The image dataset and landmark sequences must be prepared before training.

## 11. Results and Visualizations

Experimental plots and evaluation files are available in:

```text
experiments/results/
```

These include:
- Class distribution.
- Sample dataset images.
- Confusion matrices.
- Training and validation learning curves.
- Model comparison metrics.

## 12. Limitations

- The temporal recognition model currently supports five predefined static alphabet signs: A, B, C, D and E.
- It does not provide continuous sign language translation.
- LSTM evaluation uses a limited custom dataset.
- Performance may vary depending on lighting, camera quality, hand position and user differences.
- Additional recordings from independent users are needed to evaluate generalization.

## 13. Future Improvements

- Expand the landmark dataset to additional signs.
- Collect recordings from multiple participants.
- Improve robustness under different lighting and camera conditions.
- Explore continuous sign recognition.
- Add sentence-level translation.

## 14. Author

**Rym ZAIER**

Engineering Degree Student – Data Science and Artificial Intelligence

GitHub: https://github.com/rymzaier1