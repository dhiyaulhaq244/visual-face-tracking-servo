# Real-Time Face Tracking and Servo Control

A computer vision-based face tracking system that detects human faces in real time and translates face position into servo motor angles using serial communication.

## Project Overview

This project integrates computer vision and embedded systems to create a real-time face tracking mechanism.

The system uses OpenCV Haar Cascade for face detection, calculates the center position of the detected face, and maps its horizontal position into a servo angle ranging from 0° to 180°.

The calculated angle is transmitted to a microcontroller through serial communication.

## Features

- Real-time face detection using Haar Cascade.
- Image preprocessing using Grayscale and CLAHE.
- Face position tracking using bounding boxes.
- Face center coordinate calculation (X, Y).
- Linear mapping from face position to servo angle (0°–180°).
- Exponential smoothing for stable servo movement.
- Serial communication using PySerial.
- Real-time monitoring dashboard.
- FPS and system status monitoring.

## Technologies

- Python
- OpenCV
- NumPy
- PySerial
- Haar Cascade Classifier

## System Architecture

1. Webcam captures video frames.
2. OpenCV processes the image.
3. Haar Cascade detects the face.
4. The center position of the face is calculated.
5. Horizontal coordinates are mapped into servo angles.
6. Exponential smoothing stabilizes the output.
7. The angle is transmitted through serial communication.
8. The microcontroller controls the servo motor.

## Installation

Clone this repository:

```bash
git clone https://github.com/YOUR_USERNAME/visual-face-tracking-servo.git
```

Navigate to the project directory:

```bash
cd visual-face-tracking-servo
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Configuration

Before running the program, configure the following parameters in the Python source code:

```python
SERIAL_PORT = "COM10"
BAUD_RATE = 9600
NIM = "YOUR_STUDENT_ID"
```

Make sure the serial port matches your microcontroller connection.

## How to Run

```bash
python src/face_tracking_servo.py
```

Press `Q` to close the application.

## Dashboard Monitoring

The dashboard displays:

- Face detection status.
- Face center coordinates.
- Linear mapping angle.
- Servo output angle.
- Camera frame rate (FPS).
- Serial connection status.

## Project Demonstration

### Dashboard Interface

![Left Dashboard](assets/Screenshot%20left.png)

![Right Dashboard](assets/Screenshot%20right.png)

### Video Demonstration

[Watch Project Demonstration](assets/demonstration_video.mp4)


## Project Category

Computer Vision | Embedded Systems | Robotics

## Author

Haqi

Electrical Engineering Student

GitHub: https://github.com/dhiyaulhaq244