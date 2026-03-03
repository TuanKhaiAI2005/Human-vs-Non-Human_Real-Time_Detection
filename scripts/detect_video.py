import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageTk
import numpy as np
import os
from datetime import datetime
import time
import tkinter as tk
from tkinter import scrolledtext

# =========================================================
# CONFIG
# =========================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
model_path = "../model/lan5.pth"
buffer_len = 5
iou_threshold = 0.3
frame_width, frame_height = 640, 480

os.makedirs("video", exist_ok=True)
log_filepath = os.path.join("video", "log.txt")


# MODEL

num_classes = 2
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()



display_classes = {
    0: "human",
    1: "not_human"
}

transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor(),
])

# CAMERA + LOG SYSTEM

cap = None
camera_open = False
fgbg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
box_buffer = []
logs = []

# Anti-spam log for UI and file
last_logged_label = None
last_log_time = 0
log_cooldown = 5  # seconds

# =========================================================
# VIDEO RECORDING (MP4)
# =========================================================
video_writer = None
recording = False
fps = 20.0
min_record_seconds = 5.0
record_grace_seconds = 5.0

last_human_seen_time = 0.0
current_record_start = 0.0
current_video_filename = None

# Codec mp4v -> tạo file .mp4 ổn định
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

def append_log_file(line: str):
    """Append a line to the shared log file (video/log.txt)"""
    try:
        with open(log_filepath, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception as e:
        print("Lỗi ghi log file:", e)

def format_now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def create_video_writer():
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join("video", f"human_{now}.mp4")
    writer = cv2.VideoWriter(filename, fourcc, fps, (frame_width, frame_height))
    print(f"▶ Bắt đầu ghi: {filename}")
    return writer, filename

def stop_video_writer_and_log():
    global video_writer, recording, current_record_start, current_video_filename
    if video_writer is not None:
        video_writer.release()
        saved_name = current_video_filename
        print("■ Dừng ghi:", saved_name)
        # Log to file
        log_line = f"{format_now()} - VIDEO SAVED: {os.path.basename(saved_name)}"
        append_log_file(log_line)
        try:
            txt_log.insert(tk.END, log_line + "\n")
            txt_log.yview(tk.END)
        except Exception:
            pass

    video_writer = None
    recording = False
    current_record_start = 0.0
    current_video_filename = None


# PREDICTION FUNCTION

def predict_label(roi):
    try:
        img = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
        tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(tensor)
            prob = output.softmax(dim=1)
            conf, pred = prob.max(1)

        return display_classes[pred.item()], conf.item()

    except Exception:
        return "not_human", 0.0


# IOU FUNCTION

def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)

    boxAArea = (boxA[2]-boxA[0])*(boxA[3]-boxA[1])
    boxBArea = (boxB[2]-boxB[0])*(boxB[3]-boxB[1])

    return interArea / (boxAArea + boxBArea - interArea + 1e-6)


# CAMERA TOGGLE

def toggle_camera():
    global camera_open, cap
    if camera_open:
        camera_open = False
        if cap:
            cap.release()
        cap = None
        btn_cam.config(text="Open Camera")
    else:
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)
        camera_open = True
        btn_cam.config(text="Close Camera")


# FRAME UPDATE LOOP

def update_frame():
    global box_buffer, last_logged_label, last_log_time
    global video_writer, recording, last_human_seen_time, current_record_start, current_video_filename

    frame_display = np.ones((frame_height, frame_width, 3), dtype=np.uint8)*60

    if camera_open and cap is not None:
        ret, frame = cap.read()
        if ret:
            frame = cv2.resize(frame, (frame_width, frame_height))

            # Motion detection
            fgmask = fgbg.apply(frame)
            fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel)
            fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_DILATE, kernel, iterations=2)
            _, thresh = cv2.threshold(fgmask, 244, 255, cv2.THRESH_BINARY)

            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            xs, ys, x2s, y2s = [], [], [], []
            motion_present = False
            for cnt in contours:
                if cv2.contourArea(cnt) < 1500:
                    continue
                x, y, w, h = cv2.boundingRect(cnt)
                xs.append(x); ys.append(y)
                x2s.append(x+w); y2s.append(y+h)
                motion_present = True

            frame_boxes = []
            if xs:
                x1, y1, x2, y2 = min(xs), min(ys), max(x2s), max(y2s)
                # Ensure ROI is valid
                if x2 > x1 and y2 > y1:
                    roi = frame[y1:y2, x1:x2]
                    label, conf_val = predict_label(roi)
                    frame_boxes.append(([x1, y1, x2, y2], label, conf_val))

            # Smooth box buffer
            new_buffer = []
            for box, label, conf in frame_boxes:
                matched = False
                for pbox, plabel, pconf in box_buffer:
                    if iou(box, pbox) > iou_threshold:
                        avg = [(box[i]+pbox[i])//2 for i in range(4)]
                        new_buffer.append((avg, label, conf))
                        matched = True
                        break
                if not matched:
                    new_buffer.append((box, label, conf))

            box_buffer = new_buffer[-buffer_len:]

            # Draw frame
            now_str = datetime.now().strftime("%H:%M:%S")
            cv2.putText(frame, now_str, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,(0,255,255),2)

            for box, label, conf in box_buffer:
                x1,y1,x2,y2 = box
                color = (0,255,0) if label=="human" else (0,0,255)
                cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                cv2.putText(frame, f"{label} {conf:.2f}", (x1,y1-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


            # SMART LOG (anti-spam) -> log UI + file (detection)

            if frame_boxes:
                _, label, conf = frame_boxes[0]
                now_ts = time.time()
                # chỉ log khi nhãn đổi hoặc sau thời gian cooldown
                if (label != last_logged_label) or (now_ts - last_log_time > log_cooldown):
                    log_msg = f"{format_now()} - {label.upper()} DETECTED (conf={conf:.2f})"
                    logs.append(log_msg)
                    try:
                        txt_log.insert(tk.END, log_msg + "\n")
                        txt_log.yview(tk.END)
                    except Exception:
                        pass
                    append_log_file(log_msg)

                    last_logged_label = label
                    last_log_time = now_ts


                # RECORD MANAGEMENT

                # We require motion_present AND label == "human" to start/consider human seen
                if label == "human" and motion_present:
                    last_human_seen_time = now_ts
                    # start recording if not already
                    if not recording:
                        video_writer, current_video_filename = create_video_writer()
                        recording = True
                        current_record_start = now_ts
                # else: do nothing here; stopping is handled below

            # If no detection in this frame, we still may be recording; we check grace timeout below.

            # If recording, write frames and check stop condition
            if recording and video_writer is not None:
                video_writer.write(frame)  # write original sized frame
                now_ts = time.time()
                elapsed_since_start = now_ts - current_record_start
                elapsed_since_seen = now_ts - last_human_seen_time

                # Only stop if we've recorded at least min_record_seconds AND human hasn't been seen for record_grace_seconds
                if elapsed_since_start >= min_record_seconds and (now_ts - last_human_seen_time) > record_grace_seconds:
                    stop_video_writer_and_log()

            frame_display = frame

    else:
        cv2.putText(frame_display, "CAMERA TAT",
                    (frame_width//2 - 80, frame_height//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0,(255,255,255),2)

    # Push to UI
    img = Image.fromarray(cv2.cvtColor(frame_display, cv2.COLOR_BGR2RGB))
    imgtk = ImageTk.PhotoImage(image=img)
    lbl_video.imgtk = imgtk
    lbl_video.configure(image=imgtk)

    root.after(30, update_frame)


# TKINTER UI

root = tk.Tk()
root.title("Human Detection UI")

lbl_title = tk.Label(root,
                     text="person or not ?",
                     font=("Arial",14), fg="black")
lbl_title.grid(row=0, column=0, columnspan=2, pady=5)

lbl_video = tk.Label(root)
lbl_video.grid(row=1, column=0, padx=10, pady=10)

txt_log = scrolledtext.ScrolledText(root, width=40, height=30)
txt_log.grid(row=1, column=1, padx=10, pady=10)

btn_cam = tk.Button(root, text="Open Camera", width=15, command=toggle_camera)
btn_cam.grid(row=2, column=0, padx=10, pady=5, sticky='w')

# Start UI loop
root.after(30, update_frame)
try:
    root.mainloop()
finally:
    # Cleanup on exit
    if cap:
        cap.release()
    if video_writer:
        # If still recording when exiting, close and log
        video_writer.release()
        saved_name = current_video_filename
        log_line = f"{format_now()} - VIDEO SAVED: {os.path.basename(saved_name)}"
        append_log_file(log_line)
    cv2.destroyAllWindows()
