# app.py
from flask import Flask, render_template, Response, redirect, url_for
import cv2
import imutils
import numpy as np
import time
import math

app = Flask(__name__)

WEBCAM_INDEX = 0
YOLO_CONF_THRESHOLD = 0.6      
YOLO_NMS_THRESHOLD = 0.4  #non-max suppression
MIN_BOX_AREA = 500             
TEMP_CONFIRM_FRAMES = 2        
MAX_LOST_FRAMES = 10       #Object disappear ayithe enni frames varaku wait cheyyali 
MATCH_DIST_THRESHOLD = 80      


net = cv2.dnn.readNet("yolov.weights", "yolov.cfg")
with open("coco.names", "r") as f:
    classes = [line.strip() for line in f.readlines()]

layer_names = net.getLayerNames()
outs_idx = net.getUnconnectedOutLayers()
output_layers = []
for i in outs_idx:
    try:
        output_layers.append(layer_names[int(i) - 1])
    except:
        output_layers.append(layer_names[int(i[0]) - 1])

colors = np.random.uniform(0, 255, size=(len(classes), 3))


USEFUL_CLASSES = {
    "bottle", "cup", "bowl", "fork", "knife", "spoon",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake",
    "book", "wine glass", "vase", "scissors", "toothbrush",
    "laptop", "cell phone", "microwave", "oven", "toaster",
    "refrigerator", "remote", "keyboard", "mouse", "hair drier",
    "pottedplant", "chair", "sofa"
}


LABEL_CATEGORY = {
    "bottle": "Plastic/Metal/Glass", "cup": "Plastic/Paper", "bowl": "Plastic",
    "fork": "Plastic/Metal", "knife": "Metal", "spoon": "Plastic/Metal",
    "toothbrush": "Plastic",
    "banana": "Organic", "apple": "Organic", "sandwich": "Organic",
    "orange": "Organic", "broccoli": "Organic", "carrot": "Organic",
    "hot dog": "Organic", "pizza": "Organic", "donut": "Organic", "cake": "Organic",
    "book": "Paper", "wine glass": "Glass", "vase": "Glass",
    "scissors": "Metal",
    "laptop": "E-waste", "cell phone": "E-waste", "microwave": "E-waste",
    "oven": "E-waste", "toaster": "E-waste", "refrigerator": "E-waste",
    "remote": "E-waste", "keyboard": "E-waste", "mouse": "E-waste",
    "hair drier": "E-waste",
    "pottedplant": "Mixed", "chair": "Bulky", "sofa": "Bulky"
}


ITEM_COUNTS = {}   
streaming = False


next_track_id = 0
tracks = {}  


temp_candidates = []



def centroid_of_box(box):
    x, y, w, h = box
    return (int(x + w/2), int(y + h/2))

def dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def find_matching_track(label, centroid):
     
    best_id = None
    best_dist = MATCH_DIST_THRESHOLD + 1
    for tid, t in tracks.items():
        if t['label'].lower() != label.lower():
            continue
        d = dist(centroid, t['centroid'])
        if d < best_dist:
            best_dist = d
            best_id = tid
    return best_id if best_dist <= MATCH_DIST_THRESHOLD else None


def generate_frames():
    global streaming, ITEM_COUNTS, next_track_id, tracks, temp_candidates

    
    ITEM_COUNTS = {}
    next_track_id = 0
    tracks = {}
    temp_candidates = []
    frame_idx = 0

    cam = cv2.VideoCapture(WEBCAM_INDEX)
    if not cam.isOpened():
        print("ERROR: Cannot open camera")
        return

    while streaming:
        ret, frame = cam.read()
        if not ret:
            break
        frame_idx += 1

        img = imutils.resize(frame, width=900)
        height, width = img.shape[:2]

       
        blob = cv2.dnn.blobFromImage(img, 0.00392, (416, 416), (0,0,0), swapRB=True, crop=False)
        net.setInput(blob)
        outs = net.forward(output_layers)

        boxes = []
        confidences = []
        class_ids = []

        
        for out in outs:
            for detection in out:
                scores = detection[5:]
                if scores.size == 0:
                    continue
                class_id = int(np.argmax(scores))
                confidence = float(scores[class_id])

                if confidence < YOLO_CONF_THRESHOLD:
                    continue

               
                cx = int(detection[0] * width)
                cy = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                x = int(cx - w/2)
                y = int(cy - h/2)

                
                if w*h < MIN_BOX_AREA:
                    continue

                boxes.append([x, y, w, h])
                confidences.append(confidence)
                class_ids.append(class_id)

        
        if len(boxes) > 0:
            indexes = cv2.dnn.NMSBoxes(boxes, confidences, YOLO_CONF_THRESHOLD, YOLO_NMS_THRESHOLD)
            
            if isinstance(indexes, (list, tuple, np.ndarray)):
                if len(indexes) and isinstance(indexes[0], (list, np.ndarray)):
                    indexes = [int(i[0]) for i in indexes]
                else:
                    try:
                        indexes = [int(i) for i in indexes]
                    except:
                        indexes = list(indexes)
        else:
            indexes = []

        
        detections = []
        for i in range(len(boxes)):
            if i not in indexes:
                continue
            label = classes[class_ids[i]].lower()
          
            if label not in (u.lower() for u in USEFUL_CLASSES):
                continue
            box = boxes[i]
            c = centroid_of_box(box)
            detections.append({'label': label, 'box': box, 'centroid': c, 'conf': confidences[i]})

      
        matched_detection_indices = set()
        for d_idx, d in enumerate(detections):
            match_id = find_matching_track(d['label'], d['centroid'])
            if match_id is not None:
                
                tracks[match_id]['centroid'] = d['centroid']
                tracks[match_id]['last_seen'] = frame_idx
                tracks[match_id]['lost'] = 0
                matched_detection_indices.add(d_idx)

        
        still_unmatched = []
        for d_idx, d in enumerate(detections):
            if d_idx in matched_detection_indices:
                continue
            matched_temp = None
            for t in temp_candidates:
                if t['label'] == d['label'] and dist(t['centroid'], d['centroid']) < MATCH_DIST_THRESHOLD:
                    matched_temp = t
                    break
            if matched_temp:
                matched_temp['centroid'] = d['centroid']
                matched_temp['seen'] += 1
            else:
                
                temp_candidates.append({'label': d['label'], 'centroid': d['centroid'], 'seen': 1})
            still_unmatched.append(d_idx)

        
        promoted = []
        for t in list(temp_candidates):
            if t['seen'] >= TEMP_CONFIRM_FRAMES:
                
                tid = next_track_id
                next_track_id += 1
                tracks[tid] = {'label': t['label'], 'centroid': t['centroid'], 'last_seen': frame_idx, 'lost': 0}
                ITEM_COUNTS[t['label']] = ITEM_COUNTS.get(t['label'], 0) + 1
                promoted.append(t)
        
        temp_candidates = [t for t in temp_candidates if t not in promoted]

        
        to_delete = []
        for tid, tr in tracks.items():
            if tr['last_seen'] != frame_idx:
                tr['lost'] += 1
            if tr['lost'] > MAX_LOST_FRAMES:
                to_delete.append(tid)
        for tid in to_delete:
            del tracks[tid]

        
        for tid, tr in tracks.items():
            
            cx, cy = tr['centroid']
            label = tr['label']
            
            try:
                cid = classes.index(label) if label in classes else 0
            except:
                cid = 0
            color = tuple(map(int, colors[cid]))
            cv2.circle(img, (cx, cy), 6, color, -1)
            cv2.putText(img, f"{label}", (cx+8, cy-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        
        for d in detections:
            x, y, w, h = d['box']
            cid = classes.index(d['label']) if d['label'] in classes else 0
            color = tuple(map(int, colors[cid]))
            cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)
            cv2.putText(img, f"{d['label']} {d['conf']:.2f}", (x, y-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        
        panel_x = width - 300
        cv2.rectangle(img, (panel_x, 0), (width, height), (0,0,0), -1)
        cv2.putText(img, "DETECTED ITEMS", (panel_x + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
        y_offset = 70
        for lbl, cnt in ITEM_COUNTS.items():
            cat = LABEL_CATEGORY.get(lbl, "Unknown")
            cv2.putText(img, f"{lbl} | {cnt} | {cat}", (panel_x + 10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)
            y_offset += 25

        
        ret, buffer = cv2.imencode('.jpg', img)
        if not ret:
            continue
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cam.release()



@app.route("/")
def home():
    return render_template("home.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/detect")
def detect():
    return render_template("detect.html")


@app.route("/start")
def start():
    global streaming
    streaming = True
    return redirect(url_for("detect"))


@app.route("/stop")
def stop():
    global streaming
    streaming = False
    return redirect(url_for("detect"))


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == "__main__":
    app.run()
