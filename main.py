import cv2
import numpy as np
import pandas as pd
from collections import defaultdict
from tkinter import Tk
from tkinter.filedialog import askopenfilename

# Function to choose video source
def choose_video_source():
    print("Choose video source:")
    print("1. Live webcam feed")
    print("2. Local video file")
    choice = input("Enter choice (1 or 2): ")
    return int(choice)

# Function to select local video file using a file dialog
def select_video_file():
    # Tkinter root window (hidden)
    root = Tk()
    root.withdraw()  # Hide the root window
    video_path = askopenfilename(title="Select Video File", filetypes=(("MP4 Files", "*.mp4"), ("All Files", "*.*")))
    return video_path

# Load YOLO model
yolo_net = cv2.dnn.readNet("yolov4.weights", "yolov4.cfg")
layer_names = yolo_net.getLayerNames()
output_layers = [layer_names[i - 1] for i in yolo_net.getUnconnectedOutLayers().flatten()]  # Corrected variable name

# Load COCO class names
with open("coco.names", "r") as f:
    classes = [line.strip() for line in f.readlines()]

# Choose video source (Live cam feed or Local video)
video_source_choice = choose_video_source()

if video_source_choice == 1:
    # Initialize video capture for webcam
    cap = cv2.VideoCapture(0)  # For live webcam feed
    if not cap.isOpened():
        print("Error: Unable to open camera.")
        exit()
    print("Camera successfully opened.")
elif video_source_choice == 2:
    # Initialize video capture for local video file
    video_path = select_video_file()
    if not video_path:
        print("Error: No video file selected.")
        exit()
    cap = cv2.VideoCapture(video_path)  # For local video
    if not cap.isOpened():
        print("Error: Unable to open video file.")
        exit()
else:
    print("Invalid choice! Exiting...")
    exit()

vehicle_count = defaultdict(int)
unique_vehicles = set()

# Function to classify and count vehicles
def classify_vehicle(class_id, center_x, center_y):
    vehicle_types = {"car", "truck", "motorbike", "bus"}
    class_name = classes[class_id]
    # Use center coordinates to create unique keys for objects
    obj_id = f"{center_x}-{center_y}"
    if class_name in vehicle_types and obj_id not in unique_vehicles:
        unique_vehicles.add(obj_id)
        vehicle_count[class_name] += 1

# Initialize object tracking with MOSSE (available in default OpenCV)
tracker = cv2.TrackerKCF_create()

frame_count = 0
frame_skip = 5  # Process every 5th frame to speed up

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    # Skip frames based on the frame_skip variable
    if frame_count % frame_skip != 0:
        frame_count += 1
        continue

    height, width, _ = frame.shape

    # Preprocess frame
    blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
    yolo_net.setInput(blob)
    detections = yolo_net.forward(output_layers)

    boxes = []
    confidences = []
    class_ids = []

    # Extract detected objects
    for output in detections:
        for detection in output:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.5:
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)

                x = int(center_x - w / 2)
                y = int(center_y - h / 2)

                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    # Non-maximum suppression to reduce duplicates
    indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

    # Check if the indexes tuple contains valid values
    if len(indexes) > 0:
        indexes = indexes.flatten()  # Flatten the array for easy iteration
        for i in indexes:
            x, y, w, h = boxes[i]
            class_id = class_ids[i]
            label = f"{classes[class_id]}"
            center_x = x + w // 2
            center_y = y + h // 2

            # Classify vehicles
            classify_vehicle(class_id, center_x, center_y)

            # Draw bounding boxes
            color = (0, 255, 0)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    frame_count += 1

    # Display the video
    cv2.imshow("Video", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("Exiting video stream.")
        break

# Release resources
cap.release()
cv2.destroyAllWindows()

# Output summary
vehicle_summary = pd.DataFrame(list(vehicle_count.items()), columns=["Vehicle Type", "Count"])
print(vehicle_summary)
