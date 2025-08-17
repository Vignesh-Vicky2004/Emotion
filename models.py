# models.py
from pydantic import BaseModel
from typing import List, Optional

class AddFaceResponse(BaseModel):
    status: str
    message: str
    user_id: str
    name: str

class RecognitionResult(BaseModel):
    match: bool
    user_id: Optional[str] = None
    name: Optional[str] = None
    similarity: float

class RecognizeFacesResponse(BaseModel):
    count_detected: int
    results: List[RecognitionResult]