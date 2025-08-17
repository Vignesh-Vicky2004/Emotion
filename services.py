# services.py
import io
import time
import uuid
from PIL import Image
from fastapi import UploadFile, HTTPException
from imgbeddings import imgbeddings

from database import db, bucket, chroma_collection

# Load the embedding model once at startup
ibed = imgbeddings()
# Set a threshold for recognizing a face
SIMILARITY_THRESHOLD = 0.75


async def add_face_logic(name: str, file: UploadFile):
    """
    Processes an uploaded image to add a new face to the database.
    Validates that exactly one face is present in the image.
    """
    try:
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data)).convert("RGB")

        # Generate embeddings. The model can detect multiple faces.
        embeddings = ibed.to_embeddings(image)

        # For adding a new person, we must ensure there's only one face.
        if len(embeddings) == 0:
            raise HTTPException(status_code=400, detail="No face detected in the image.")
        if len(embeddings) > 1:
            raise HTTPException(status_code=400, detail="Multiple faces detected. Please upload an image with only one face.")

        embedding = embeddings[0].tolist()
        user_id = str(uuid.uuid4())

        # 1. Upload image to Firebase Storage
        filename = f"faces/{name}_{int(time.time())}.jpg"
        blob = bucket.blob(filename)
        blob.upload_from_string(image_data, content_type=file.content_type)
        blob.make_public()
        image_url = blob.public_url

        # 2. Save metadata to Firestore
        db.collection("persons_mediapipe").document(user_id).set({
            "user_id": user_id,
            "name": name,
            "image_url": image_url
            # We don't store the embedding here anymore, it's in ChromaDB
        })

        # 3. Add the embedding to ChromaDB for fast searching
        chroma_collection.add(
            embeddings=[embedding],
            metadatas=[{"user_id": user_id, "name": name}],
            ids=[user_id]
        )

        return {
            "status": "success",
            "message": "Face added successfully.",
            "user_id": user_id,
            "name": name
        }

    except HTTPException as http_exc:
        raise http_exc # Re-raise HTTPException to be handled by FastAPI
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        raise HTTPException(status_code=500, detail=f"An internal error occurred: {e}")


async def recognize_faces_logic(file: UploadFile):
    """
    Processes an uploaded image to recognize all faces within it.
    """
    try:
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data)).convert("RGB")

        # Get embeddings for all faces detected in the image
        embeddings = ibed.to_embeddings(image).tolist()

        if not embeddings:
            return {"count_detected": 0, "results": []}

        # Query ChromaDB to find the nearest neighbors for ALL detected faces in one go
        query_results = chroma_collection.query(
            query_embeddings=embeddings,
            n_results=1  # We only want the top 1 match for each face
        )

        recognition_results = []
        distances = query_results.get('distances', [[]])
        metadatas = query_results.get('metadatas', [[]])

        # Process results for each detected face
        for i in range(len(embeddings)):
            if not distances[i]: # Check if any match was found
                 recognition_results.append({
                    "match": False,
                    "similarity": 0.0
                })
                 continue
                 
            distance = distances[i][0]
            # Convert L2 distance from ChromaDB to cosine similarity (1 - distance^2 / 2)
            # This formula is for normalized vectors, which imgbeddings provides.
            similarity = 1 - (distance ** 2) / 2
            
            if similarity >= SIMILARITY_THRESHOLD:
                user_metadata = metadatas[i][0]
                recognition_results.append({
                    "match": True,
                    "user_id": user_metadata["user_id"],
                    "name": user_metadata["name"],
                    "similarity": similarity
                })
            else:
                recognition_results.append({
                    "match": False,
                    "similarity": similarity
                })
        
        return {"count_detected": len(embeddings), "results": recognition_results}

    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        raise HTTPException(status_code=500, detail=f"An internal error occurred: {e}")