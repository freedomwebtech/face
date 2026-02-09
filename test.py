from mtcnn import MTCNN
import cv2
import face_recognition
import os
import numpy as np
import cvzone
# ---------------- LOAD MTCNN ----------------
detector = MTCNN()

# ---------------- LOAD KNOWN FACES ----------------
KNOWN_DIR = "known_faces"
known_encodings = []
known_names = []

for file in os.listdir(KNOWN_DIR):
    img = face_recognition.load_image_file(os.path.join(KNOWN_DIR, file))
    enc = face_recognition.face_encodings(img)
    if len(enc) > 0:
        known_encodings.append(enc[0])
        known_names.append(os.path.splitext(file)[0])

print("Loaded faces:", known_names)

# ---------------- OPEN VIDEO ----------------
cap = cv2.VideoCapture("vid1.mp4")
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    if frame_count % 2 != 0:
        continue   # skip alternate frames for speed

    frame = cv2.resize(frame, (1020, 500))

    # ----------- FACE DETECTION -----------
    faces = detector.detect_faces(frame)

    for f in faces:
        x, y, w, h = f['box']

        # Fix negative coordinates
        x, y = max(0, x), max(0, y)

        face_img = frame[y:y+h, x:x+w]
        rgb_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)

        name = "Unknown"

        # ----------- FACE RECOGNITION -----------
        encs = face_recognition.face_encodings(rgb_face)
        if len(encs) > 0:
            matches = face_recognition.compare_faces(known_encodings, encs[0], tolerance=0.5)
            face_dist = face_recognition.face_distance(known_encodings, encs[0])

            if len(face_dist) > 0:
                best = np.argmin(face_dist)
                if matches[best]:
                    name = known_names[best]

        # ----------- DRAW RESULT -----------
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        #cv2.rectangle(frame, (x,y-30), (x+w,y), (0,255,0), -1)
        cvzone.putTextRect(frame,f'{name}',(x+5,y-8),1,1)
    

    cv2.imshow("MTCNN + Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
