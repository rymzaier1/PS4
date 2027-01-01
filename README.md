# Sign Language Recognition — CNN, MediaPipe and LSTM

## 1. Project overview

This project is a computer-vision prototype for recognizing a limited set of hand signs. It combines static image classification with temporal hand-landmark analysis.

Two complementary pipelines are provided:
- **CNN:** classifies a single uploaded hand-sign image.
- **MediaPipe + LSTM:** extracts 21 hand landmarks from video frames and classifies a sequence as one of five predefined signs (A, B, C, D or E).

The current Streamlit interface supports image upload and video upload. It does not currently provide direct webcam capture in the interface.

## 2. Main features

- Upload an image and predict its class with the CNN.
- Upload a video and process its frames with MediaPipe.
- Draw hand landmarks and connections on processed video frames.
- Classify landmark sequences with the LSTM.
- Display predictions, confidence information when available, and an annotated video for download.

## 3. Technologies

Python, PyTorch, Torchvision, OpenCV, MediaPipe Tasks, Streamlit, NumPy, Pandas, Matplotlib and Scikit-learn.

## 4. Datasets

### ASL Alphabet image dataset

The CNN training script expects an ImageFolder directory at:

`data/raw/asl_alphabet_train/asl_alphabet_train/<class_name>/<image_file>`

The commonly used ASL Alphabet dataset contains 29 classes (A–Z, `del`, `nothing` and `space`). Verify the downloaded archive and its class folders before training. Dataset availability and licensing must be checked at the original source.

### Custom landmark dataset

The LSTM training script expects NumPy sequence files in:

`data/landmarks/<A|B|C|D|E>/*.npy`

Each sequence must have shape `(30, 63)`: 30 frames, 21 landmarks per frame and three coordinates (x, y, z) per landmark. The report describes 30 sequences per class; update that figure if the actual collected files differ.

## 5. Architecture

1. **Static pipeline:** uploaded image → resize and normalization → CNN → predicted class.
2. **Temporal pipeline:** uploaded video → frame extraction → MediaPipe Hand Landmarker → 21 landmarks → normalization → LSTM → predicted sign.

The CNN and LSTM solve different tasks and use different datasets. The LSTM currently recognizes only the five configured classes A–E; this prototype is not a continuous sentence translator.

## 6. Experimental results

The technical report records the following previously obtained results:

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| CNN Baseline | 93.14% | 92.70% |
| CNN Improved | 99.61% | 99.55% |
| ResNet18 Transfer Learning | 97.25% | 96.96% |

The report also records 95.65% test accuracy for the LSTM on 23 test sequences.

**Important:** these are historical reported results, not results automatically reproduced by the current training script. After retraining with the corrected 70/15/15 CNN split, replace the CNN figures above with the newly generated held-out test metrics. Do not compare validation metrics with test metrics as if they were the same protocol.

## 7. Repository structure

```text
PS4/
├── app.py
├── train.py
├── train_lstm.py
├── requirements.txt
├── README.md
├── data/
├── models/
├── src/
├── experiments/
├── notebooks/
├── reports/
└── demo/
```

Only folders and artifacts actually present in the repository should be considered available. Model weights and the MediaPipe task file may need to be downloaded or generated locally.

## 8. Installation

Clone the actual repository:

```bash
git clone https://github.com/rymzaier1/PS4.git
cd PS4
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If the MediaPipe task model is not already present, create the models directory and download the official Hand Landmarker task file:

```powershell
New-Item -ItemType Directory -Force models
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -OutFile "models/hand_landmarker.task"
```

## 9. Run the application

```bash
streamlit run app.py
```

The CNN checkpoint expected by the application is `models/best_cnn.pth`. The temporal pipeline expects the LSTM checkpoint `models/lstm_landmarks.pth`, the class list `models/lstm_classes.json`, and the MediaPipe task file at the path configured in the tracking code.

## 10. Training and evaluation

Train the CNN (the corrected script creates stratified 70/15/15 train/validation/test splits):

```bash
python train.py --model cnn --epochs 10 --batch_size 32
```

The script saves the best checkpoint selected on validation Macro-F1, then evaluates it once on the held-out test set. It writes history, test metrics, a classification report and a confusion matrix under `experiments/results/`.

Train and evaluate the LSTM:

```bash
python train_lstm.py
```

Training requires the prepared image dataset and landmark sequence files. Training commands are examples; choose the epoch count and batch size according to available hardware.

## 11. Limitations and responsible evaluation

- The temporal model is limited to five configured classes.
- The LSTM dataset is small; results do not establish generalization to new people.
- Lighting, camera quality, hand orientation and occlusion can affect tracking and prediction.
- A genuinely independent video, recorded by the project team and not used during development, must be used for the final generalization demonstration.
- Obtain consent from people recorded and respect dataset licences.

## 12. Author

**Rym ZAIER**  
Engineering Degree — Data Science & Artificial Intelligence  
Repository: https://github.com/rymzaier1/PS4
