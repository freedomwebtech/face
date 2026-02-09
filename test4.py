import cv2
from ultralytics import YOLO
import cvzone
import numpy as np
from mtcnn import MTCNN
import os
import face_recognition


# Load YOLOv8 model
model = YOLO('yolo26s.pt')
names = model.names
detector = MTCNN()

# Open video
cap = cv2.VideoCapture('vid1.mp4')  # Or use 0 for webcam
cv2.namedWindow("RGB")

# Track frames
frame_count = 0

# Track which person IDs have already been saved
saved_track_ids = set()

# Create crop folder if it doesn't exist
crop_folder = "crop"
os.makedirs(crop_folder, exist_ok=True)

# Dictionary to store known face encodings and their names
known_face_encodings = []
known_face_names = []

# Load existing faces from crop folder
def load_known_faces():
    """Load all faces from the crop folder and create encodings"""
    global known_face_encodings, known_face_names
    
    print("Loading known faces from crop folder...")
    for filename in os.listdir(crop_folder):
        if filename.endswith(('.jpg', '.jpeg', '.png')):
            filepath = os.path.join(crop_folder, filename)
            try:
                # Load image
                image = face_recognition.load_image_file(filepath)
                # Get face encoding
                encodings = face_recognition.face_encodings(image)
                
                if len(encodings) > 0:
                    known_face_encodings.append(encodings[0])
                    # Extract name from filename (e.g., "person_5_face.jpg" -> "person_5")
                    name = filename.replace('_face.jpg', '').replace('_face.png', '').replace('_face.jpeg', '')
                    known_face_names.append(name)
                    print(f"Loaded: {name}")
            except Exception as e:
                print(f"Error loading {filename}: {e}")
    
    print(f"Total known faces loaded: {len(known_face_encodings)}")

# Load known faces at startup
load_known_faces()

# Mouse callback (debug)
def RGB(event, x, y, flags, param):
    if event == cv2.EVENT_MOUSEMOVE:
        print(f"Mouse moved to: [{x}, {y}]")

cv2.setMouseCallback("RGB", RGB)
area = [(116, 499), (66, 588), (360, 595), (368, 471)]

# Dictionary to map track_id to recognized person name
track_id_to_person = {}

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    if frame_count % 2 != 0:
        continue  # Skip alternate frames for performance

    frame = cv2.resize(frame, (1020, 600))
    results = model.track(frame, persist=True, classes=[0])  # person class
    
    if results[0].boxes.id is not None:
        ids = results[0].boxes.id.cpu().numpy().astype(int)
        boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
        class_ids = results[0].boxes.cls.int().cpu().tolist()

        for box, track_id, class_id in zip(boxes, ids, class_ids):
            x1, y1, x2, y2 = box
            name = names[class_id]
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            
            # Check if person is in the defined area
            result = cv2.pointPolygonTest(np.array(area, np.int32), (int(x1), int(y2)), False)
            
            if result >= 0:
                # Draw bounding box for the person
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Crop the person region from the frame
                person_crop = frame[y1:y2, x1:x2]
                
                # Detect faces in the cropped person region
                faces = detector.detect_faces(person_crop)
                
                recognized_name = None
                
                # Check if this track_id already has a recognized person assigned
                if track_id in track_id_to_person:
                    recognized_name = track_id_to_person[track_id]
                
                if len(faces) > 0:
                    # Get the first (most confident) face
                    f = faces[0]
                    x, y, w, h = f['box']
                    
                    # Ensure coordinates are within bounds
                    x = max(0, x)
                    y = max(0, y)
                    w = min(w, person_crop.shape[1] - x)
                    h = min(h, person_crop.shape[0] - y)
                    
                    # Crop the face from the person region
                    face_crop = person_crop[y:y+h, x:x+w]
                    
                    if face_crop.size > 0:  # Check if crop is valid
                        # Convert BGR to RGB for face_recognition
                        rgb_face = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
                        
                        # Only do face recognition if we haven't already identified this track_id
                        if recognized_name is None:
                            # Get face encoding for the detected face
                            try:
                                face_encodings = face_recognition.face_encodings(rgb_face)
                                
                                if len(face_encodings) > 0:
                                    face_encoding = face_encodings[0]
                                    
                                    # Compare with known faces
                                    if len(known_face_encodings) > 0:
                                        matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.6)
                                        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
                                        
                                        if len(face_distances) > 0:
                                            best_match_index = np.argmin(face_distances)
                                            
                                            if matches[best_match_index]:
                                                recognized_name = known_face_names[best_match_index]
                                                track_id_to_person[track_id] = recognized_name
                                                print(f"Recognized: {recognized_name} for track_id {track_id} (Distance: {face_distances[best_match_index]:.2f})")
                                    
                                    # Save new face if not recognized and not already saved
                                    if recognized_name is None and track_id not in saved_track_ids:
                                        person_name = f"person_{track_id}"
                                        face_filename = os.path.join(crop_folder, f"{person_name}_face.jpg")
                                        cv2.imwrite(face_filename, face_crop)
                                        print(f"Saved NEW face for track_id {track_id}: {face_filename}")
                                        
                                        # Add to known faces
                                        known_face_encodings.append(face_encoding)
                                        known_face_names.append(person_name)
                                        
                                        # Map this track_id to the new person
                                        track_id_to_person[track_id] = person_name
                                        recognized_name = person_name
                                        
                                        # Mark this track_id as saved
                                        saved_track_ids.add(track_id)
                                        
                            except Exception as e:
                                print(f"Error in face recognition: {e}")
                        
                        # Draw face rectangle on the main frame (for visualization)
                        face_x1 = x1 + x
                        face_y1 = y1 + y
                        face_x2 = face_x1 + w
                        face_y2 = face_y1 + h
                        
                        if recognized_name:
                            # Green rectangle for recognized face
                            cv2.rectangle(frame, (face_x1, face_y1), (face_x2, face_y2), (0, 255, 0), 2)
                            cvzone.putTextRect(frame, f'{recognized_name}', (x1, y1 - 10), scale=1.2, thickness=2, colorR=(0, 255, 0))
                        else:
                            # Blue rectangle for unrecognized face
                            cv2.rectangle(frame, (face_x1, face_y1), (face_x2, face_y2), (255, 0, 0), 2)
                            cvzone.putTextRect(frame, f'ID:{track_id} (Processing...)', (x1, y1 - 10), scale=1, thickness=1, colorR=(255, 0, 0))

    # Draw the area polygon
    cv2.polylines(frame, [np.array(area, np.int32)], True, (0, 0, 255), 2)
    
    # Show video
    cv2.imshow("RGB", frame)

    # Break on ESC
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

print(f"\nTotal unique persons detected: {len(saved_track_ids)}")
print(f"Saved track IDs: {saved_track_ids}")
print(f"Total known faces: {len(known_face_names)}")
print(f"Track ID to Person mapping: {track_id_to_person}")