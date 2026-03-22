import cv2
import pyttsx3
import time
import numpy as np
import threading

# ------------------------------
# Global settings
# ------------------------------
last_speak_time = 0
interval = 3  # seconds between alerts

def speak(text):
    """Speak text in a non-blocking thread every interval seconds"""
    global last_speak_time
    now = time.time()
    if now - last_speak_time >= interval:
        def _speak():
            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()
            engine.stop()
        threading.Thread(target=_speak, daemon=True).start()
        last_speak_time = now

# ------------------------------
# Load pre-trained MobileNetSSD
# ------------------------------
PROTO = r"C:\Users\kgarg\Downloads\MobileNetSSD_deploy.prototxt.txt"
MODEL = r"C:\Users\kgarg\Downloads\MobileNetSSD_deploy (1).caffemodel"

net = cv2.dnn.readNetFromCaffe(PROTO, MODEL)

# Object classes
CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat",
           "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
           "dog", "horse", "motorbike", "person", "pottedplant",
           "sheep", "sofa", "train", "tvmonitor"]

# ------------------------------
# Start video stream
# ------------------------------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    (h, w) = frame.shape[:2]

    # ------------------------------
    # Define ROI (phone screen area)
    # ------------------------------
    roi_x1, roi_y1 = int(w*0.3), int(h*0.2)   # top-left corner
    roi_x2, roi_y2 = int(w*0.7), int(h*0.8)   # bottom-right corner
    roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]

    # Draw ROI rectangle
    cv2.rectangle(frame, (roi_x1, roi_y1), (roi_x2, roi_y2), (255, 0, 0), 2)

    # ------------------------------
    # Object detection inside ROI
    # ------------------------------
    blob = cv2.dnn.blobFromImage(cv2.resize(roi, (300, 300)),
                                 0.007843, (300, 300), 127.5)
    net.setInput(blob)
    detections = net.forward()

    danger_detected = False
    alert_message = "Safe now, path is clear."

    # Loop through detections
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]

        if confidence > 0.5:  # threshold
            idx = int(detections[0, 0, i, 1])
            label = CLASSES[idx]  # include all 20 classes

            # Bounding box
            box = detections[0, 0, i, 3:7] * np.array([roi.shape[1], roi.shape[0], roi.shape[1], roi.shape[0]])
            (startX, startY, endX, endY) = box.astype("int")

            # Adjust coordinates back to full frame
            startX += roi_x1
            endX += roi_x1
            startY += roi_y1
            endY += roi_y1

            # Draw bounding box + label
            cv2.rectangle(frame, (startX, startY), (endX, endY),
                          (0, 255, 0), 2)
            y = startY - 15 if startY - 15 > 15 else startY + 15
            cv2.putText(frame, f"{label} {confidence*100:.2f}%",
                        (startX, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Danger condition
            if endY - startY > h / 3:
                danger_detected = True
                alert_message = f"Warning! {label} too close!"
                speak(alert_message)

    # ------------------------------
    # Overlay + Speak
    # ------------------------------
    color = (0, 0, 255) if danger_detected else (0, 255, 0)
    cv2.putText(frame, alert_message, (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    if not danger_detected:
        speak(alert_message)

    # Show video
    cv2.imshow("Cane Assistant (Phone ROI)", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
