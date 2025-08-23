# main.py
from fastapi import FastAPI, File, UploadFile, Form
import uvicorn

from services import add_face_logic, process_video_and_log_emotions_logic
from models import AddFaceResponse, ProcessVideoResponse

app = FastAPI(
    title="Face Recognition & Emotion API",
    description="An API for adding faces, and processing videos to recognize faces and log their emotions over time.",
    version="2.0.0"
)

@app.post("/add-face/", response_model=AddFaceResponse)
async def add_face_endpoint(
    name: str = Form(...),
    file: UploadFile = File(...)
):
    """
    Add a new face to the recognition database from a single image.
    The image should contain exactly one face.
    """
    result = await add_face_logic(name, file)
    return result

@app.post("/process-video/", response_model=ProcessVideoResponse)
async def process_video_endpoint(file: UploadFile = File(...)):
    """
    Process a video file to recognize known faces and log their emotions.
    - Takes a video file (e.g., MP4).
    - For each frame, detects faces, recognizes them, and analyzes their emotions.
    - Stores emotion data with a timestamp in Firebase under the recognized person's record.
    """
    result = await process_video_and_log_emotions_logic(file)
    return result

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)