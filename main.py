
# main.py (snippet)
from fastapi import FastAPI
from text_model import router as text_router
from image_model import router as image_router

app = FastAPI(title="Civic Issue Reporting API")
app.include_router(text_router)
app.include_router(image_router)

@app.get("/")
def root():
    return {"message": "Civic Issue API is running 🚀"}
