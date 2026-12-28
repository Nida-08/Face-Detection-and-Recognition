
# Face Detection and Recognition System

## Project Overview
This project is a Python-based face detection and recognition system developed using OpenCV. It detects human faces through a webcam and identifies registered people.

## Features
- Detects faces using Haar Cascade.
- Registers faces using webcam images.
- Recognizes registered people.
- Displays real-time bounding boxes and identity labels.
- Labels unrecognized faces as Unknown.

## Technologies Used
- Python
- OpenCV
- NumPy
- Haar Cascade Classifier
- LBPH Face Recognizer

## Project Structure

Face-Detection-and-Recognition/
- main.py
- register_faces.py
- requirements.txt
- known_faces/
- README.md
- .gitignore

## Installation

Install Python and required libraries:

    pip install -r requirements.txt

## How to Run

### 1. Register a Face

    python register_faces.py

Enter the person's name and capture face images using SPACE.

### 2. Start Face Recognition

    python main.py

The webcam will detect and recognize registered faces.

Press ESC to close the application.

## How It Works
1. Haar Cascade detects faces in webcam frames.
2. Face images are captured and stored for registration.
3. LBPH trains on the registered face images.
4. The system compares detected faces with registered faces.
5. It displays the person's name or Unknown.

## Privacy
Only register faces with the person's permission. Registered face images are stored locally and excluded from GitHub.

## Author
Nida Khan
