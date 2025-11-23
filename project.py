import cv2
import numpy as np
import os
from datetime import datetime
already_marked = set 

def mark_attendance(name):
    global already_marked
    today = datetime.now().strftime("%Y-%m-%d")
    key = f"{name}_{today}"

    if key not in already_marked:
        with open("attendance.csv","a",newline="", encoding="utf-8") as f:
            now = datetime.now()
            f.write(f"{name},{today},{now.strftime('%h:%m:%s')}\n")
        print(f"ATTENDANCE MARKED -> {name}({today})")
        already_marked.add(key)

dataset_path = "dataset"
os.makedirs(dataset_path, exist_ok=True)

recognizer = cv2.face.LBPHFaceRecognizer_create()
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# ——— TRAIN FUNCTION (called ONLY when you press 'r') ———
def train_model():
    faces = []
    labels = []
    name_dict = {}
    label_id = 0

    print("Starting training...")
    for person_name in os.listdir(dataset_path):
        person_path = os.path.join(dataset_path, person_name)
        if not os.path.isdir(person_path):
            continue
        name_dict[label_id] = person_name
        for img_file in os.listdir(person_path):
            img_path = os.path.join(person_path, img_file)
            img = cv2.imread(img_path, 0)
            if img is not None:
                faces.append(img)
                labels.append(label_id)
        label_id += 1

    if len(faces) == 0:
        print("No images found! Register someone first.")
        return {}

    recognizer.train(faces, np.array(labels))
    recognizer.save("trainer.yml")
    print(f"TRAINING COMPLETED SUCCESSFULLY! Recognized: {list(name_dict.values())}")
    return name_dict

# ——— MARK ATTENDANCE ———
def mark_attendance(name):
    with open("attendance.csv", "a", newline="") as f:
        now = datetime.now()
        f.write(f"{name},{now.strftime('%Y-%m-%d')},{now.strftime('%H:%M:%S')}\n")
    print(f"Attendance marked: {name}")

# ——— MAIN VARIABLES ———
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
mode = "capture"        # capture or recognition
current_name = ""
count = 0
names = {}              # name dictionary
last_tick = 0
trained = False         # to avoid reading trainer.yml every frame

print("Press 'c' → Register | 'r' → Train & Recognize | 'q' → Quit")

while True:
    ret, frame = camera.read()
    if not ret: break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(100,100))

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 5)
        cv2.putText(frame, "FACE DETECTED", (x,y-10), cv2.FONT_HERSHEY_DUPLEX, 1, (0,255,0), 3)

        # AUTO CAPTURE
        if mode == "capture" and current_name and count < 30:
            now = cv2.getTickCount()
            if now - last_tick > 0.5 * cv2.getTickFrequency():   # every 0.5 sec
                path = os.path.join(dataset_path, current_name)
                os.makedirs(path, exist_ok=True)
                cv2.imwrite(f"{path}/{count}.jpg", gray[y:y+h, x:x+w])
                count += 1
                last_tick = now
                print(f"Captured {count}/30 → {current_name}")
                if count >= 30:
                    print("30 images done! Press 'r' to train")
                    current_name = ""
                    count = 0

        # RECOGNITION (only after training)
        if mode == "recognition" and trained and os.path.exists("trainer.yml"):
            recognizer.read("trainer.yml")
            id, confidence = recognizer.predict(gray[y:y+h, x:x+w])
            if confidence < 70:
                name = names.get(id, "Unknown")
                cv2.putText(frame, name, (x,y-10), cv2.FONT_HERSHEY_DUPLEX, 1.5, (0,255,255), 4)
                mark_attendance(name)
            else:
                cv2.putText(frame, "Unknown", (x,y-10), cv2.FONT_HERSHEY_DUPLEX, 1.5, (255,0,0), 4)

    cv2.imshow("Smart Attendance - FINAL 100% WORKING", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break
    if key == ord('c'):
        current_name = input("Enter name: ")
        count = 0
        last_tick = cv2.getTickCount()
        print(f"Auto-capturing {current_name}...")
    if key == ord('r'):
        names = train_model()
        trained = True
        mode = "recognition"

camera.release()
cv2.destroyAllWindows()
