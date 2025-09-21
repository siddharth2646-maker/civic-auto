from fastapi import APIRouter
from pydantic import BaseModel
from transformers import pipeline

router = APIRouter()

# Load models once
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

class Complaint(BaseModel):
    description: str

@router.post("/analyze_complaint")
def analyze_complaint(complaint: Complaint):
    text = complaint.description

    # Step 1: Summarize the complaint
    summary = summarizer(text, max_length=50, min_length=15, do_sample=False)[0]['summary_text']

    # Step 2: Zero-shot classification for department assignment
    candidate_labels = [
        "Waste Management",
        "Roads and Potholes",
        "Water Supply",
        "Streetlights and Electricity",
        "Drainage and Sewage",
        "Public Parks",
        "Building Safety",
        "Noise Pollution",
        "Encroachment",
        "Other"
    ]

    classification = classifier(summary, candidate_labels)
    department = classification['labels'][0]
    confidence = classification['scores'][0]

    # Return both summary and assigned department
    return {
        "original_description": text,
        "summary": summary,
        "assigned_department": department,
        "confidence_score": confidence
    }
