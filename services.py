# services.py
import io
import time
import uuid
import cv2
import numpy as np
from PIL import Image
from fastapi import UploadFile, HTTPException
from imgbeddings import imgbeddings
from deepface import DeepFace
import mediapipe as mp

from database import db, bucket, chroma_collection

# --- Globals and Constants ---
# Load models once at startup for efficiency
ibed = imgbeddings() # Create an INSTANCE of the class

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=10, min_detection_confidence=0.5)
SIMILARITY_THRESHOLD = 0.75


# --- Original Face Management Logic (Unchanged) ---
async def add_face_logic(name: str, file: UploadFile):
    """
    Processes an uploaded image to add a new face to the database.
    """
    try:
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
        embeddings = ibed.to_embeddings(image)

        if len(embeddings) == 0:
            raise HTTPException(status_code=400, detail="No face detected.")
        if len(embeddings) > 1:
            raise HTTPException(status_code=400, detail="Multiple faces detected.")

        embedding = embeddings[0].tolist()
        user_id = str(uuid.uuid4())

        filename = f"faces/{name}_{int(time.time())}.jpg"
        blob = bucket.blob(filename)
        blob.upload_from_string(image_data, content_type=file.content_type)
        blob.make_public()
        image_url = blob.public_url

        db.collection("persons_mediapipe").document(user_id).set({
            "user_id": user_id,
            "name": name,
            "image_url": image_url
        })

        chroma_collection.add(
            embeddings=[embedding],
            metadatas=[{"user_id": user_id, "name": name}],
            ids=[user_id]
        )
        return {"status": "success", "message": "Face added successfully.", "user_id": user_id, "name": name}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An internal error occurred: {e}")

# --- New Video Processing Logic ---
# services.py

# ... (keep all the imports and the add_face_logic function as they are) ...

# --- New Video Processing Logic (Corrected Version) ---
async def process_video_and_log_emotions_logic(file: UploadFile):
    """
    Processes a video file to recognize faces and log their emotions frame by frame.
    """
    try:
        video_data = await file.read()
        with open("temp_video.mp4", "wb") as f:
            f.write(video_data)

        cap = cv2.VideoCapture("temp_video.mp4")
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not open video file.")

        frames_processed = 0
        emotion_logs_count = 0
        identified_person_ids = set()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frames_processed += 1
            if frames_processed % 5 != 0:
                continue

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mesh_results = face_mesh.process(rgb_frame)

            if not mesh_results.multi_face_landmarks:
                continue

            # --- CHANGE IS HERE: Create two lists ---
            face_crop_images = [] # For PIL Images (for imgbeddings)
            face_crop_arrays = [] # For NumPy arrays (for deepface)

            for face_landmarks in mesh_results.multi_face_landmarks:
                h, w, _ = frame.shape
                x_min, y_min, x_max, y_max = w, h, 0, 0
                for landmark in face_landmarks.landmark:
                    x, y = int(landmark.x * w), int(landmark.y * h)
                    if x < x_min: x_min = x
                    if x > x_max: x_max = x
                    if y < y_min: y_min = y
                    if y > y_max: y_max = y
                
                padding = 20
                face_crop_array = rgb_frame[max(0, y_min-padding):min(h, y_max+padding), max(0, x_min-padding):min(w, x_max+padding)]
                
                # --- CHANGE IS HERE: Populate both lists ---
                face_crop_arrays.append(face_crop_array)
                face_crop_images.append(Image.fromarray(face_crop_array))
            
            if not face_crop_images: # Check if any faces were actually cropped
                continue

            # --- CHANGE IS HERE: Use the correct list for each library ---
            embeddings = ibed.to_embeddings(face_crop_images).tolist()
            
            emotion_analyses = DeepFace.analyze(
                img_path=face_crop_arrays, 
                actions=['emotion'], 
                enforce_detection=False,
                silent=True
            )

            query_results = chroma_collection.query(query_embeddings=embeddings, n_results=1)
            
            distances = query_results.get('distances', [])
            metadatas = query_results.get('metadatas', [])

            for i in range(len(face_crop_images)): # Loop through the results
                if not distances[i]: continue

                distance = distances[i][0]
                similarity = 1 - (distance ** 2) / 2

                if similarity >= SIMILARITY_THRESHOLD:
                    user_id = metadatas[i][0]["user_id"]
                    name = metadatas[i][0]["name"]
                    dominant_emotion = emotion_analyses[i]['dominant_emotion']
                    emotion_scores = emotion_analyses[i]['emotion']
                    
                    identified_person_ids.add(name)

                    log_entry = {
                        "timestamp": time.time(),
                        "dominant_emotion": dominant_emotion,
                        "emotion_scores": emotion_scores,
                        "frame_number": frames_processed
                    }
                    db.collection("persons_mediapipe").document(user_id).collection("emotion_logs").add(log_entry)
                    emotion_logs_count += 1
        
        cap.release()
        return {
            "status": "success",
            "message": "Video processed and emotions logged.",
            "total_frames_processed": frames_processed,
            "unique_persons_identified": list(identified_person_ids),
            "emotion_logs_count": emotion_logs_count
        }

    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        raise HTTPException(status_code=500, detail=f"An internal error occurred: {e}")