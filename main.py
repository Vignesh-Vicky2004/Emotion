# main.py
from fastapi import FastAPI, File, UploadFile, Form
import uvicorn

from services import add_face_logic, recognize_faces_logic
from models import AddFaceResponse, RecognizeFacesResponse

app = FastAPI(
    title="Face Recognition API",
    description="A scalable API for adding and recognizing faces using FastAPI, Firebase, and ChromaDB.",
    version="1.0.0"
)

@app.post("/add-face/", response_model=AddFaceResponse)
async def add_face_endpoint(
    name: str = Form(...),
    file: UploadFile = File(...)
):
    """
    Add a new face to the recognition database.
    - Requires a name and an image file.
    - The image should contain exactly one face.
    """
    result = await add_face_logic(name, file)
    return result

@app.post("/recognize/", response_model=RecognizeFacesResponse)
async def recognize_endpoint(file: UploadFile = File(...)):
    """
    Recognize all faces in an uploaded image.
    - Takes an image file that can contain one or more faces.
    - Returns a list of matches with similarity scores.
    """
    result = await recognize_faces_logic(file)
    return result

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)