# image_model.py
from fastapi import APIRouter, File, UploadFile, HTTPException
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
from io import BytesIO
import torch

router = APIRouter()

# Load CLIP model (works for both image & text embeddings)
MODEL_ID = "openai/clip-vit-base-patch32"
clip_model = CLIPModel.from_pretrained(MODEL_ID)
clip_processor = CLIPProcessor.from_pretrained(MODEL_ID)

# Candidate departments (same as text model!)
CANDIDATE_LABELS = [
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

@router.post("/analyze_image")
async def analyze_image(file: UploadFile = File(...)):
    """
    Accept an uploaded image and classify into same departments as text model.
    """
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty file")

    try:
        img = Image.open(BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")

    # Prepare inputs
    inputs = clip_processor(
        text=CANDIDATE_LABELS,
        images=img,
        return_tensors="pt",
        padding=True
    )

    # Run model
    with torch.no_grad():
        outputs = clip_model(**inputs)
        logits_per_image = outputs.logits_per_image
        probs = logits_per_image.softmax(dim=1).cpu().numpy()[0]

    # Pick best department
    best_idx = probs.argmax()
    assigned_department = CANDIDATE_LABELS[best_idx]
    confidence = float(probs[best_idx])

    return {
        "assigned_department": assigned_department,
        "confidence_score": confidence,
        "all_scores": dict(zip(CANDIDATE_LABELS, [float(p) for p in probs]))
    }
