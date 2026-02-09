from mtcnn import MTCNN
import cv2
import os
import time

detector = MTCNN()
os.makedirs("crop", exist_ok=True)

cap = cv2.VideoCapture("vid2.mp4")
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    if frame_count % 3 != 0:
        continue

    frame = cv2.resize(frame, (1020, 500))
    faces = detector.detect_faces(frame)

    for f in faces:
        x, y, w, h = f['box']
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        # Fix negative values
        x = max(0, x)
        y = max(0, y)

        # Crop using x,y,w,h
        face_crop = frame[y:y+h, x:x+w]

        ## Skip small or empty crops
        #if face_crop.size == 0 or face_crop.shape[0] < 60 or face_crop.shape[1] < 60:
        #    continue

        # Save image
        filename = f"crop/face_{int(time.time()*1000)}.jpg"
        cv2.imwrite(filename, face_crop)

        # Draw box
       # cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

    cv2.imshow("Face Crop", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
