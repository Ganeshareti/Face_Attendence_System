import cv2
import numpy as np
import csv

from datetime import datetime
from deepface import DeepFace
import os

# 1. Setup Camera & Cascade
video_capture = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# 2. Load Reference Images & Encode
# --- FIX STARTS HERE ---
# We removed ImageDataGenerator. Just use the direct path string.
photo_folder = r"D:\face_attendence_system\photos" 
# -----------------------

known_face_encodings = []
known_face_names = []

print("Starting to load faces... this will take time.")

# LOOP THROUGH EVERY FILE IN THE FOLDER
if os.path.exists(photo_folder):
    for filename in os.listdir(photo_folder):
        # Check for standard image formats
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            image_path = os.path.join(photo_folder, filename)
            name = os.path.splitext(filename)[0].replace('_', ' ')
            
            try:
                # Get the embedding
                # DeepFace loads the image from the path automatically
                embedding = DeepFace.represent(
                    img_path=image_path, 
                    model_name="VGG-Face", 
                    enforce_detection=False
                )[0]["embedding"]
                
                known_face_encodings.append(embedding)
                known_face_names.append(name)
                print(f"Loaded: {name}")
            except Exception as e:
                print(f"Skipping {filename}: {e}")
else:
    print(f"Error: Folder {photo_folder} not found. Please check the path.")

students = known_face_names.copy()

# 3. Setup CSV File
now = datetime.now()
current_date = now.strftime("%Y-%m-%d")

f = open(f"{current_date}.csv", 'w+', newline='')
csv_writer = csv.writer(f)

print("System Ready. Press 'q' to exit.")

while True:
    ret, frame = video_capture.read()
    if not ret:
        break

    # Convert to grayscale for Haar Cascade detection (faster)
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 4. Detect Faces using Haar Cascade
    faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=4)

    for (x, y, w, h) in faces:
        # Draw rectangle around face
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Crop the face area to send to DeepFace
        face_roi = frame[y:y+h, x:x+w]

        try:
            # 5. Recognize Face (Get Embedding)
            results = DeepFace.represent(img_path=face_roi, model_name="VGG-Face", enforce_detection=False)
            
            if results:
                current_encoding = results[0]["embedding"]

                # Compare with known faces using Cosine Similarity
                distances = []
                for known_enc in known_face_encodings:
                    a = np.array(current_encoding)
                    b = np.array(known_enc)
                    # Calculate Cosine Distance
                    dist = 1 - (np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
                    distances.append(dist)

                if distances:
                    min_distance = min(distances)
                    best_match_index = np.argmin(distances)

                    # Threshold for VGG-Face
                    if min_distance < 0.40:
                        name = known_face_names[best_match_index]
                        
                        # Display name
                        cv2.putText(frame, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

                        # Mark Attendance
                        if name in students:
                            students.remove(name)
                            print(f"Marked Present: {name}")
                            current_time = datetime.now().strftime("%H-%M-%S")
                            csv_writer.writerow([name, current_time])
                    else:
                        cv2.putText(frame, "Unknown", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        except Exception as e:
            pass

    cv2.imshow("Attendance System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()
f.close()