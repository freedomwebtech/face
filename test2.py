from mtcnn import MTCNN
import cv2
import face_recognition
import os
import numpy as np
import cvzone
import time

# ---------------- LOAD MTCNN ----------------
detector = MTCNN()

# ---------------- KNOWN FACES ----------------
KNOWN_DIR = "known_faces"
os.makedirs(KNOWN_DIR, exist_ok=True)

known_encodings = []
known_names = []

def load_known_faces():
    known_encodings.clear()
    known_names.clear()
    for file in os.listdir(KNOWN_DIR):
        img = face_recognition.load_image_file(os.path.join(KNOWN_DIR, file))
        enc = face_recognition.face_encodings(img)
        if len(enc) > 0:
            known_encodings.append(enc[0])
            known_names.append(os.path.splitext(file)[0])

load_known_faces()
print("Loaded faces:", known_names)

# ---------------- OPEN VIDEO ----------------
cap = cv2.VideoCapture("vid1.mp4")
frame_count = 0
unknown_id = 0
saved_recent = {}

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    if frame_count % 2 != 0:
        continue

    frame = cv2.resize(frame, (1020, 500))
    faces = detector.detect_faces(frame)

    for f in faces:
        x, y, w, h = f['box']
        x, y = max(0, x), max(0, y)

        face_img = frame[y:y+h, x:x+w]
        rgb_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)

        name = "Unknown"

        encs = face_recognition.face_encodings(rgb_face)
        if len(encs) > 0 and len(known_encodings) > 0:
            matches = face_recognition.compare_faces(known_encodings, encs[0], tolerance=0.5)
            face_dist = face_recognition.face_distance(known_encodings, encs[0])
            best = np.argmin(face_dist)
            if matches[best]:
                name = known_names[best]

        # -------- SAVE UNKNOWN FACE ----------
        if name == "Unknown" and len(encs) > 0:
            now = time.time()

            # avoid saving same face many times
            if "last" not in saved_recent or now - saved_recent["last"] > 5:
                unknown_id += 1
                filename = f"person_{unknown_id}.jpg"
                path = os.path.join(KNOWN_DIR, filename)
                cv2.imwrite(path, face_img)
                print("Saved new face:", filename)

                saved_recent["last"] = now

                # reload database
                load_known_faces()

        # -------- DRAW --------
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        cvzone.putTextRect(frame, name, (x+5, y-8), 1, 1)

    cv2.imshow("Smart Face Recognition", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
