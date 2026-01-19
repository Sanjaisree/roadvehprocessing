import cv2
import numpy as np
from tkinter import Tk
from tkinter.filedialog import askopenfilename

# Load YOLOv4
net = cv2.dnn.readNet("yolov4.weights", "yolov4.cfg")
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

with open("coco.names", "r") as f:
    classes = [line.strip() for line in f.readlines()]

layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]

# Choose input source
print("Select input source:")
print("1 - Webcam")
print("2 - Choose video file")
choice = input("Enter 1 or 2: ")

if choice == '1':
    cap = cv2.VideoCapture(0)
else:
    Tk().withdraw()
    file_path = askopenfilename(filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv")])
    if not file_path:
        print("No file selected. Exiting.")
        exit()
    cap = cv2.VideoCapture(file_path)

if not cap.isOpened():
    print("Error: Could not open video source.")
    exit()

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

zone_offset = 0  # vertical shift for zones

def create_zones(offset):
    # Define polygonal zones with vertical offset
    red = np.array([
        [frame_width * 0.2, frame_height * 0.95 + offset],
        [frame_width * 0.4, frame_height * 0.75 + offset],
        [frame_width * 0.6, frame_height * 0.75 + offset],
        [frame_width * 0.8, frame_height * 0.95 + offset]
    ], np.int32)

    yellow = np.array([
        [frame_width * 0.15, frame_height * 0.85 + offset],
        [frame_width * 0.35, frame_height * 0.65 + offset],
        [frame_width * 0.65, frame_height * 0.65 + offset],
        [frame_width * 0.85, frame_height * 0.85 + offset]
    ], np.int32)

    green = np.array([
        [frame_width * 0.1, frame_height * 0.75 + offset],
        [frame_width * 0.3, frame_height * 0.55 + offset],
        [frame_width * 0.7, frame_height * 0.55 + offset],
        [frame_width * 0.9, frame_height * 0.75 + offset]
    ], np.int32)

    return red, yellow, green

while True:
    ret, frame = cap.read()
    if not ret:
        break

    red_zone, yellow_zone, green_zone = create_zones(zone_offset)

    blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (416, 416), swapRB=True, crop=False)
    net.setInput(blob)
    outputs = net.forward(output_layers)

    boxes, confidences, class_ids = [], [], []

    for output in outputs:
        for detection in output:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.5 and classes[class_id] in ["car", "truck", "bus", "motorbike"]:
                center_x = int(detection[0] * frame.shape[1])
                center_y = int(detection[1] * frame.shape[0])
                w = int(detection[2] * frame.shape[1])
                h = int(detection[3] * frame.shape[0])
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)

                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

    if len(indices) > 0:
        for i in indices.flatten():
            x, y, w, h = boxes[i]
            label = classes[class_ids[i]]
            confidence = confidences[i]

            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), 2)
            cv2.putText(frame, f"{label}: {confidence:.2f}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            center_x = x + w // 2
            bottom_y = y + h
            obj_point = (center_x, bottom_y)

            if cv2.pointPolygonTest(red_zone, obj_point, False) >= 0:
                cv2.putText(frame, "Apply Braking", (x, y - 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 0, 255), 3)
            elif cv2.pointPolygonTest(yellow_zone, obj_point, False) >= 0:
                cv2.putText(frame, "Be Caution", (x, y - 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 255, 255), 3)
            elif cv2.pointPolygonTest(green_zone, obj_point, False) >= 0:
                cv2.putText(frame, "Safe Zone", (x, y - 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 255, 0), 2)

    # Draw zones
    cv2.polylines(frame, [green_zone], isClosed=True, color=(0, 255, 0), thickness=2)
    cv2.polylines(frame, [yellow_zone], isClosed=True, color=(0, 255, 255), thickness=2)
    cv2.polylines(frame, [red_zone], isClosed=True, color=(0, 0, 255), thickness=2)

    cv2.imshow("ADAS with YOLOv4", frame)
    key = cv2.waitKey(1) & 0xFF

    # ESC to exit, W to move zones up, S to move zones down
    if key == 27:
        break
    elif key == ord('w'):
        zone_offset -= 10
    elif key == ord('s'):
        zone_offset += 10

cap.release()
cv2.destroyAllWindows()
