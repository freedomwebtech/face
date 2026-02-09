from mtcnn import MTCNN
import cv2
import os
import time
import face_recognition
import numpy as np

detector = MTCNN()
os.makedirs("crop", exist_ok=True)

# Dictionary to store known face encodings and their names
known_face_encodings = []
known_face_names = []

# Counter for unique persons
person_counter = 0

# Dictionary to track which person has been processed (to avoid re-cropping)
processed_persons = {}  # {person_name: True}

# Load existing faces from crop folder
def load_known_faces():
    """Load all faces from the crop folder and create encodings"""
    global known_face_encodings, known_face_names, person_counter, processed_persons
    
    print("Loading known faces from crop folder...")
    for filename in os.listdir("crop"):
        if filename.endswith(('.jpg', '.jpeg', '.png')):
            filepath = os.path.join("crop", filename)
            try:
                # Load image
                image = face_recognition.load_image_file(filepath)
                # Get face encoding with more accuracy
                encodings = face_recognition.face_encodings(image, num_jitters=10, model='large')
                
                if len(encodings) > 0:
                    known_face_encodings.append(encodings[0])
                    # Extract name from filename
                    name = filename.replace('.jpg', '').replace('.png', '').replace('.jpeg', '')
                    known_face_names.append(name)
                    processed_persons[name] = True  # Mark as already processed
                    print(f"Loaded: {name}")
                    
                    # Update person counter if it's a person_X file
                    if name.startswith('person_'):
                        try:
                            num = int(name.split('_')[1])
                            person_counter = max(person_counter, num)
                        except:
                            pass
            except Exception as e:
                print(f"Error loading {filename}: {e}")
    
    person_counter += 1  # Start from next number
    print(f"Total known faces loaded: {len(known_face_encodings)}")
    print(f"Next person ID will be: {person_counter}\n")

# Load known faces at startup
load_known_faces()

cap = cv2.VideoCapture("vid2.mp4")
frame_count = 0

# Zoom factor for face detection (2.0 = 2x bigger area)
ZOOM_FACTOR = 2.0

# Face recognition settings for higher accuracy
FACE_RECOGNITION_TOLERANCE = 0.4  # Lower = stricter matching (default is 0.6)
MTCNN_CONFIDENCE_THRESHOLD = 0.95  # Only detect faces with 95%+ confidence
MIN_FACE_SIZE = 80  # Minimum face size in pixels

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
        # Check MTCNN confidence threshold
        confidence = f['confidence']
        if confidence < MTCNN_CONFIDENCE_THRESHOLD:
            print(f"⚠ Face skipped - Low confidence: {confidence:.2f}")
            continue
        
        x, y, w, h = f['box']
        
        # Skip small faces
        if w < MIN_FACE_SIZE or h < MIN_FACE_SIZE:
            print(f"⚠ Face skipped - Too small: {w}x{h}")
            continue
        
        # Calculate center of the face
        center_x = x + w // 2
        center_y = y + h // 2
        
        # Calculate new zoomed dimensions
        new_w = int(w * ZOOM_FACTOR)
        new_h = int(h * ZOOM_FACTOR)
        
        # Calculate new top-left corner (centered on face)
        x_zoom = center_x - new_w // 2
        y_zoom = center_y - new_h // 2
        
        # Fix negative values and ensure within frame bounds
        x_zoom = max(0, x_zoom)
        y_zoom = max(0, y_zoom)
        
        # Adjust width and height to stay within frame
        if x_zoom + new_w > frame.shape[1]:
            new_w = frame.shape[1] - x_zoom
        if y_zoom + new_h > frame.shape[0]:
            new_h = frame.shape[0] - y_zoom
        
        # Crop using zoomed coordinates
        face_crop = frame[y_zoom:y_zoom+new_h, x_zoom:x_zoom+new_w]
        
        # Skip small or empty crops
        if face_crop.size == 0 or face_crop.shape[0] < 60 or face_crop.shape[1] < 60:
            continue
        
        # Convert BGR to RGB for face_recognition
        rgb_face = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        
        try:
            # Get face encoding with higher accuracy
            # num_jitters=10 for more accurate encoding (default is 1)
            # model='large' for better accuracy (default is 'small')
            face_encodings = face_recognition.face_encodings(rgb_face, num_jitters=10, model='large')
            
            if len(face_encodings) > 0:
                face_encoding = face_encodings[0]
                recognized_name = None
                best_distance = 1.0
                
                # Compare with known faces
                if len(known_face_encodings) > 0:
                    matches = face_recognition.compare_faces(
                        known_face_encodings, 
                        face_encoding, 
                        tolerance=FACE_RECOGNITION_TOLERANCE
                    )
                    face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
                    
                    if len(face_distances) > 0:
                        best_match_index = np.argmin(face_distances)
                        best_distance = face_distances[best_match_index]
                        
                        if matches[best_match_index]:
                            recognized_name = known_face_names[best_match_index]
                            match_percentage = (1 - best_distance) * 100
                            
                            # Check if already processed
                            if recognized_name in processed_persons:
                                print(f"⏭ Skipped: {recognized_name} (Already saved)")
                            else:
                                print(f"✓ Recognized: {recognized_name} (Distance: {best_distance:.3f}, Match: {match_percentage:.1f}%)")
                                processed_persons[recognized_name] = True
                
                # Save new face if not recognized AND not already processed
                if recognized_name is None:
                    person_name = f"person_{person_counter}"
                    
                    # Check if this person was already saved
                    if person_name not in processed_persons:
                        filename = f"crop/{person_name}.jpg"
                        cv2.imwrite(filename, face_crop)
                        print(f"★ Saved NEW face: {person_name} (MTCNN confidence: {confidence:.2f})")
                        
                        # Add to known faces
                        known_face_encodings.append(face_encoding)
                        known_face_names.append(person_name)
                        recognized_name = person_name
                        
                        # Mark as processed
                        processed_persons[person_name] = True
                        
                        person_counter += 1
                    else:
                        recognized_name = person_name
                        print(f"⏭ Skipped: {person_name} (Already processed)")
                
                # Only display if we have a recognized name
                if recognized_name:
                    # Draw green box on original face detection
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    
                    # Draw zoomed area in blue (to visualize zoom area)
                    cv2.rectangle(frame, (x_zoom, y_zoom), (x_zoom+new_w, y_zoom+new_h), (255, 0, 0), 1)
                    
                    # Put text with confidence
                    match_percentage = (1 - best_distance) * 100
                    label = f"{recognized_name} ({match_percentage:.0f}%)"
                    
                    # Add checkmark if already processed
                    if recognized_name in processed_persons:
                        label = f"{recognized_name}"
                    
                    cv2.putText(frame, label, (x, y-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    
                    # Show MTCNN confidence
                    cv2.putText(frame, f"Det: {confidence:.2f}", (x, y+h+20), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
        except Exception as e:
            print(f"Error in face recognition: {e}")
            # Draw red box on error
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
    
    cv2.imshow("Face Crop", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()

print(f"\n=== Summary ===")
print(f"Total unique persons: {len(known_face_names)}")
print(f"Processed persons: {list(processed_persons.keys())}")
print(f"Known faces: {known_face_names}")