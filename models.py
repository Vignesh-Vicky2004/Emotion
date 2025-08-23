# models.py
from pydantic import BaseModel
from typing import List, Optional, Dict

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

# --- New Models for Video Processing ---

class EmotionLogEntry(BaseModel):
    user_id: str
    name: str
    dominant_emotion: str
    timestamp: float

class ProcessVideoResponse(BaseModel):
    status: str
    message: str
    total_frames_processed: int
    unique_persons_identified: List[str]
    emotion_logs_count: int