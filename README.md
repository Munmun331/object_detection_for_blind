# Smart Cane Assistant (Object Detection for Visually Impaired)

## 📌 Overview
Smart Cane Assistant is a real-time object detection system designed to assist visually impaired individuals. It uses a webcam to detect nearby objects and provides audio alerts when obstacles are too close.

## 🚀 Features
- Real-time object detection using OpenCV
- Voice alerts using text-to-speech (pyttsx3)
- Detects 20 object classes (MobileNet-SSD)
- Lightweight and beginner-friendly
- No hardware required (software-only simulation)

## 🛠️ Technologies Used
- Python
- OpenCV (cv2)
- MobileNet-SSD (Deep Learning model)
- pyttsx3 (Text-to-Speech)

## 📂 Project Structure
.
├── canemodel.py
├── MobileNetSSD_deploy.prototxt
├── MobileNetSSD_deploy.caffemodel
└── README.md

## ⚙️ Installation

### 1. Clone the repository
git clone https://github.com/your-username/smart-cane-assistant.git
cd smart-cane-assistant

### 2. Install dependencies
pip install opencv-python pyttsx3 numpy

### 3. Download Model Files
Download:
- MobileNetSSD_deploy.prototxt
- MobileNetSSD_deploy.caffemodel

Place them in the project folder.

## ▶️ Run the Project
python canemodel.py

## 🎯 How It Works
- Captures live video from webcam
- Detects objects using MobileNet-SSD
- Estimates closeness based on object size
- Provides audio alert if object is too close

## ⚠️ Notes
- Ensure webcam access is enabled
- Close other apps using camera
- If camera doesn’t open, change index:
  cap = cv2.VideoCapture(1)

## 🚀 Future Improvements
- Direction detection (Left/Right/Center)
- Distance estimation using depth models
- Upgrade to YOLOv8 for better accuracy
- Hardware integration with Raspberry Pi

## 👨‍💻 Author
Munmun Garg(www.linkedin.com/in/munmun-garg-442159290)
