"""
app.py - FastAPI backend for MuseAI
"""

import os
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from music_model import generate_music, build_prompt

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="MuseAI - AI Music Generator")

# ── CORS — allows browser JS to call the API ──────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Static files & templates ──────────────────────────────────
MUSIC_DIR = "generated_music"
os.makedirs(MUSIC_DIR, exist_ok=True)

app.mount("/static",           StaticFiles(directory="static"),        name="static")
app.mount("/generated_music",  StaticFiles(directory=MUSIC_DIR),       name="generated_music")
templates = Jinja2Templates(directory="templates")


# ── Request / Response models ─────────────────────────────────
class MusicRequest(BaseModel):
    mood:     str = Field(..., example="happy")
    genre:    str = Field(..., example="lo-fi")
    tempo:    int = Field(..., ge=40, le=200, example=90)
    duration: int = Field(15, ge=5, le=30)


class MusicResponse(BaseModel):
    filename:  str
    audio_url: str
    prompt:    str
    message:   str


# ── HTML page routes ──────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/generate", response_class=HTMLResponse)
async def generate_page(request: Request):
    return templates.TemplateResponse("generate.html", {"request": request})

@app.get("/features", response_class=HTMLResponse)
async def features_page(request: Request):
    return templates.TemplateResponse("features.html", {"request": request})

@app.get("/about", response_class=HTMLResponse)
async def about_page(request: Request):
    return templates.TemplateResponse("about.html", {"request": request})

@app.get("/contact", response_class=HTMLResponse)
async def contact_page(request: Request):
    return templates.TemplateResponse("contact.html", {"request": request})


# ── Health check — test this first ───────────────────────────
@app.get("/health")
async def health():
    return {"status": "ok", "message": "MuseAI backend is running"}


# ── Music generation API ──────────────────────────────────────
@app.post("/generate-music")
async def api_generate_music(req: MusicRequest):
    logger.info(f"▶ Request received: {req.dict()}")
    try:
        filename = generate_music(
            mood=req.mood,
            genre=req.genre,
            tempo=req.tempo,
            duration=req.duration,
            output_dir=MUSIC_DIR,
        )
    except Exception as e:
        logger.error(f"Generation error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

    prompt = build_prompt(req.mood, req.genre, req.tempo)
    return MusicResponse(
        filename=filename,
        audio_url=f"/generated_music/{filename}",
        prompt=prompt,
        message="Music generated successfully!",
    )


# ── Download ──────────────────────────────────────────────────
@app.get("/download/{filename}")
async def download_music(filename: str):
    filepath = Path(MUSIC_DIR) / filename
    if not filepath.exists():
        raise HTTPException(status_code=404, detail="File not found.")
    return FileResponse(
        path=str(filepath),
        media_type="audio/wav",
        filename=filename,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ── Entry point ───────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=5000, reload=False)