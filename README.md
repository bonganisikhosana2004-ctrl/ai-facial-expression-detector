# AI Facial Expression Detector

A beginner-friendly computer vision project built with Python, OpenCV and MediaPipe Face Mesh. It uses facial landmarks around the mouth to estimate whether the visible mouth shape looks smiling, serious/neutral, or downturned.

## Features

- Detects one face using a webcam.
- Tracks facial landmarks with MediaPipe Face Mesh.
- Estimates three mouth-shape categories:
  - **SMILING** — green
  - **SERIOUS** — yellow
  - **SAD** — red
- Displays a simple smile score estimate.
- Draws a large coloured expression indicator.
- Displays the camera frame rate (FPS).
- Press **Q** to close the application.

## Project preview

When the program runs, it opens a live webcam window showing the detected face landmarks, expression label, estimated smile score, and coloured indicator.

## Technologies

- Python
- OpenCV (`opencv-python`)
- MediaPipe Face Mesh

## Requirements

- Windows, macOS or Linux
- Python 3.12 recommended for the dependency versions in `requirements.txt`
- A working webcam
- Internet connection for installing the Python packages

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/ai-facial-expression-detector.git
cd ai-facial-expression-detector
```

Replace `YOUR-USERNAME` with your GitHub username.

### 2. Create a virtual environment

**Windows PowerShell:**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this in the same terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the project

```bash
python ai_smile_detector.py
```

Press **Q** while the webcam window is active to exit.

## How it works

1. OpenCV captures frames from the webcam.
2. Each frame is mirrored and converted from BGR to RGB.
3. MediaPipe Face Mesh estimates facial landmarks.
4. The program reads four landmarks around the mouth:
   - `61` and `291`: mouth corners
   - `13` and `14`: upper and lower lip
5. It calculates the relative vertical position of the mouth corners compared with the mouth centre.
6. Thresholds classify the mouth shape and select a display colour.

## Important limitations

This is an educational mouth-shape demonstration, **not a reliable emotion-recognition system**. It does not know how a person actually feels.

- `SMILING` means the mouth-corner measurement passed the smile threshold.
- `SAD` means the mouth corners appear relatively downturned.
- `SERIOUS` means the measurement fell between the two thresholds.
- Lighting, camera angle, face position, individual facial differences and movement can affect the result.
- The smile score is a rough visual estimate, not a scientifically calibrated percentage.
- A downturned mouth does not prove that someone is sad.

The project currently analyses mouth landmarks only. It does not use a trained emotion-classification model.

## Project structure

```text
ai-facial-expression-detector/
│
├── ai_smile_detector.py
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

## Future improvements

- Use more facial landmarks around the eyebrows and eyes.
- Add expression smoothing to reduce rapid status changes.
- Add configurable camera selection and detection thresholds.
- Explore a properly trained facial-expression classification model.
- Add screenshots or a short demonstration video.

## License

This project is released under the MIT License. See `LICENSE` for details.
