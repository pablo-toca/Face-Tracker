# Face Controller

Hands-free computer control using eye and face tracking.

Face Controller is an accessibility tool for people who can't comfortably use a mouse or keyboard. With just a standard webcam, it turns your gaze and facial gestures into computer input, so you can work, learn and enjoy media more comfortably.

## Features

- **Cursor control:** the mouse pointer follows your gaze.
- **Clicking:** double blink (detected with the Eye Aspect Ratio, EAR) or dwell click (hold your gaze still on a spot).
- **Facial gestures as keys:** open your mouth, raise your eyebrows or tilt your head to trigger keyboard actions.
- **Hands-free media control:** play, pause, rewind and change the volume, for example while watching YouTube.
- **No special hardware:** only a webcam is needed.

## How it works

1. OpenCV captures video from the webcam.
2. The MediaPipe Face Landmarker model detects facial landmarks in real time.
3. The program measures eye openness (EAR), gaze position, mouth opening, eyebrow height and head tilt.
4. pyautogui moves the cursor, clicks and presses keys based on those measurements.

## Requirements

- Python 3.9 or higher
- A webcam
- Python packages: `mediapipe`, `opencv-python`, `pyautogui`

## Installation

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install mediapipe opencv-python pyautogui
```

The Face Landmarker model (`face_landmarker.task`) is downloaded automatically on first run if it is not found locally. You can also download it manually from:
https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

## Usage

```bash
python face_controller.py
```

Press `q` in the preview window to quit.

## Controls

| Action | Gesture |
|---|---|
| Move cursor | Move your gaze |
| Click | Double blink or dwell (hold gaze) |
| Play / pause | *(your gesture)* |
| Rewind | *(your gesture)* |
| Volume | Head tilt |

## Tips

- Use good, even lighting on your face.
- Place the webcam at eye level and sit at a stable distance.
- Calibrate or adjust the sensitivity values in the code to fit your face and setup.

## Accessibility goal

The main objective of this project is to help people who can't use traditional computer peripherals use computers more comfortably and independently.

## Credits

This project uses the Face Landmarker model (`face_landmarker.task`) from [Google MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker), licensed under Apache 2.0.
