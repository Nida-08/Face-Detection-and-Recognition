
# Face Detection & Recognition System

## About the Project
This project is a Python-based face detection and recognition system developed using OpenCV and the face_recognition library.

It detects human faces through a webcam, identifies registered people, and displays their names using bounding boxes.

## Features
- Real-time face detection using a webcam.
- Face detection using Haar Cascade classifiers.
- Face registration using camera capture.
- Face recognition using facial feature encodings.
- Identity labels for recognized faces.
- Unknown label for unregistered faces.

## Technologies Used
- Python
- OpenCV
- face_recognition
- NumPy

## Project Structure
Face-Detection-and-Recognition/
- main.py
- register_faces.py
- requirements.txt
- .gitignore
- known_faces/

## Installation

Install the required libraries:

pip install -r requirements.txt

## How to Run

### 1. Register a Face

Run:

python register_faces.py

Enter the person's name and press SPACE to capture the face.

### 2. Start Face Recognition

Run:

python main.py

The webcam will open and display detected faces with their identity labels.

Press Q to close the application.

## How It Works
1. The webcam captures live video.
2. Haar Cascade detects facial regions.
3. Facial feature encodings are generated.
4. The encodings are compared with registered faces.
5. The system displays the recognized person's name or Unknown.

## Privacy
Registered face images are stored locally and are not uploaded to the public repository. Only use images with permission.

## Author
Developed as a Computer Vision project using Python.
