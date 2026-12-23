# Human Activity Recognition

A Python application that classifies a full image or webcam frame as **STANDING**
or **WALKING** using transfer learning with ImageNet-pretrained MobileNetV2.
It includes dataset checks, training, optional fine-tuning, evaluation, single-image
prediction, and real-time webcam inference.

> The webcam version classifies the entire frame. It assumes one person is visible
> and reasonably centered; it does not detect or track people. A single image cannot
> reliably establish whether a person is actually moving. The webcam classifier is
> frame-based, with a short probability average to reduce flicker, not a temporal
> action-recognition model.

## Project structure

```text
Human_Activity_Recognition/
├── models/
├── outputs/
├── src/
│   ├── model.py
│   ├── prepare_dataset.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict_image.py
│   └── webcam.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Technologies

- Python 3.10
- TensorFlow/Keras and MobileNetV2
- OpenCV and NumPy
- Matplotlib
- Scikit-learn

## Installation (Windows PowerShell)

Open PowerShell in the `Human_Activity_Recognition` folder. This project pins
TensorFlow 2.16.2; use 64-bit Python 3.10 (or another TensorFlow 2.16-supported
version such as 3.9-3.12). Python 3.13/3.14 is not compatible with this pinned
TensorFlow release. With Python 3.12 installed, create the environment with:

```powershell
py -3.12 --version
py -3.12 -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If the terminal's `python` already points to a compatible Python 3.9-3.12,
`python -m venv venv`
can be used instead.

If PowerShell blocks activation for this terminal, use:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
venv\Scripts\Activate.ps1
```

TensorFlow downloads ImageNet weights the first time the model is built. An
internet connection is needed for that initial download.

## Dataset

Dataset images are not included in this repository. Download the POLAR source
dataset from [Mendeley Data](https://data.mendeley.com/datasets/hvnsh7rwz7/1).
Follow its license and terms of use.

To train, add labeled images whose sole positive annotation is `stand` or `walk`
to these folders:

```text
dataset/
├── Standing/  # 4,656 images
└── Walking/   # 3,297 images
```

The project uses a `stand`/`walk` subset of POLAR. Images are full frames, not
person crops. JPG, JPEG, PNG, BMP, and GIF files are supported. The project does
not generate or substitute images. Avoid near-duplicate frames across training
and validation data; where possible, collect images from separate recording
sessions so similar frames do not end up on both sides of the split.

### Dataset citation

If you use the POLAR dataset in this project or report results based on it, cite:

> Ma, Wentao; Liang, Shuang (2021). “POLAR: Posture-level Action Recognition
> Dataset.” Mendeley Data, V1. https://doi.org/10.17632/hvnsh7rwz7.1

The imported images are a `stand`/`walk` subset of POLAR. Follow the dataset's
license and terms of use when using or redistributing them.

Check folder contents and counts:

```powershell
python src/prepare_dataset.py
```

Training resizes images to 224x224 and makes a deterministic, stratified,
file-level 80/20 train/validation split within each class using seed 42. The class
order is fixed as `Standing` (label 0) and `Walking` (label 1). Augmentation runs
only during training; validation images are not augmented.

## Model and preprocessing

The model applies random horizontal flips, rotations, and zooms during training,
maps pixel values from `[0, 255]` to `[-1, 1]` (MobileNetV2 preprocessing),
then passes images through frozen ImageNet MobileNetV2, global average pooling,
dropout (0.3), and a one-unit sigmoid output. A sigmoid probability of at least
0.5 means WALKING; lower means STANDING. The pixel rescaling layer is embedded in
the saved model so training, image prediction, and webcam inference use identical
preprocessing.

## Train

```powershell
python src/train.py
```

The default maximum is 15 epochs. Early stopping, best-model checkpointing, and
learning-rate reduction are enabled. The best model is saved to
`models\activity_model.keras`; accuracy and loss plots are written to
`outputs\accuracy_graph.png` and `outputs\loss_graph.png`.

Optional fine-tuning of the final MobileNetV2 layers is enabled with:

```powershell
python src/train.py --fine-tune
```

Fine-tuning is skipped when baseline validation accuracy is below 50%, and its
result replaces the baseline model only if validation loss improves. To change
the maximum number of epochs:

```powershell
python src/train.py --epochs 10 --fine-tune --fine-tune-epochs 3
```

Training results depend on the dataset and hardware; no accuracy is guaranteed.

## Evaluate

```powershell
python src/evaluate.py
```

Reports accuracy, precision, recall, F1-score, and class-wise precision/recall/F1
for Standing and Walking. It saves `outputs\confusion_matrix.png`. Evaluation
uses the same deterministic validation split as training.

## Predict one image

```powershell
python src/predict_image.py test.jpg
```

Optional custom model:

```powershell
python src/predict_image.py test.jpg --model models\activity_model.keras
```

Example format (the values below are illustrative):

```text
Predicted Activity: WALKING
Confidence: 94.25%
```

The reported confidence is the model's probability for the selected class, not a
calibrated guarantee.

## Webcam

```powershell
python src/webcam.py
```

If the default camera is unavailable, choose another OpenCV camera index:

```powershell
python src/webcam.py --camera 1
```

The window titled **Human Activity Recognition - Live Detection** displays the
activity, confidence, and FPS. Standing is green; walking is red. Press **Q** in
the video window to quit. The webcam and OpenCV windows are released on exit.

## Common issues

- **Missing/empty class directory:** Create both `dataset\Standing` and
  `dataset\Walking`, then add supported, real images. The loader prints the
  specific missing or empty folder.
- **No trained model:** Run `python src/train.py` after adding images.
- **Image cannot be read:** Check the file path and use a supported image format.
- **Webcam will not open:** Check Windows camera privacy permissions, close
  applications that may be using the webcam, or try `--camera 1`.
- **TensorFlow installation fails:** Use a compatible 64-bit Python 3.10
  environment and install packages from the activated virtual environment.
- **Poor or unstable results:** Check labels, dataset variety, class balance,
  near-duplicate frames, and whether the person is visible at a useful scale.
  Around 100 images per class is a small dataset and may not generalize well.

## Future enhancements

- Person detection and tracking before activity classification.
- Temporal video models that use sequences of frames to infer movement.
- Subject/session-based dataset splitting and cross-validation.
- More activities, confidence calibration, and deployment optimization.
