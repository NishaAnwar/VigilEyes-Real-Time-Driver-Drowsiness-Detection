# VigilEyes – Real-Time Driver Drowsiness Detection

A cutting-edge real-time driver drowsiness detection system using MediaPipe Face Landmarker and OpenCV. VigilEyes monitors a driver’s eyes, calculates the Eye Aspect Ratio (EAR), and triggers an alert when drowsiness is detected.

# Features

Real-time face and eye monitoring via webcam.

Detects eye closure using precise eye landmarks.

Calculates EAR (Eye Aspect Ratio) to quantify alertness.

Audio alert triggers when drowsiness is detected.

Lightweight, efficient, and works on standard CPUs.

# How It Works

Face & Eye Detection:
MediaPipe Face Landmarker identifies the face and 468 eye/face landmarks.

EAR Calculation:
The Eye Aspect Ratio (EAR) is calculated using eye landmarks:

EAR = (vertical_distance1 + vertical_distance2) / (2 * horizontal_distance)


EAR high → eyes open

EAR low → eyes closed

Drowsiness Detection:

If EAR falls below a threshold (e.g., 0.2) for consecutive frames (e.g., 20), an alert is triggered.

# Audio Alert:

A beep is played to alert the driver using Python’s built-in winsound module.

# Why MediaPipe?

VigilEyes uses MediaPipe because:

High Accuracy: Modern deep learning model optimized for facial landmark detection.

Lightweight & Fast: CPU-friendly, real-time detection.

Precise Landmarks: 468 facial landmarks allow reliable EAR calculation.

Easy Integration: Streamlined Python API for live-stream applications.

Cross-Platform: Supports Windows, Linux, and Mac.

Other methods like Dlib or Haar cascades are slower, less accurate in low light, or need extra training.

# Requirements

Python 3.10+

OpenCV

NumPy

SciPy

MediaPipe

# Install dependencies:

pip install opencv-python numpy scipy mediapipe

# Setup

Download MediaPipe Face Landmarker model:

File: face_landmarker.task

Place it in the project folder.

Run the main script:

python driver_drowsiness.py


Allow webcam access. VigilEyes will start monitoring EAR and eye landmarks in real time.

# Parameters

EAR_THRESHOLD: Minimum EAR to consider eyes open (default: 0.2).

CONSEC_FRAMES: Number of consecutive frames below threshold to trigger drowsiness alert (default: 20).

Adjust these values according to camera position, lighting, and individual behavior.



# Usage

Run the script.

Keep your face visible to the webcam.

If eyes remain closed beyond the threshold, a beep alert and on-screen warning will activate.

# Notes

Works best in well-lit environments.

Designed for real-time driver monitoring.

Uses only MediaPipe and standard Python libraries for simplicity, speed, and portability.
