"""
music_model.py
--------------
MusicGen music generation — works on Windows without C++ Build Tools.

BACKEND AUTO-DETECTION ORDER:
  1. audiocraft  → best quality (needs: install_windows.bat)
  2. transformers → always works via standard pip install

Neither backend requires 'av', 'pesq', or any C++ compilation.
"""

import os
import time
import uuid
import logging
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Detect available backend ──────────────────────────────────────────────────
_BACKEND = None
_model    = None
_processor = None

def _detect_backend():
    global _BACKEND
    if _BACKEND is not None:
        return _BACKEND
    try:
        # Try audiocraft first (higher quality)
        import audiocraft  # noqa: F401
        _BACKEND = "audiocraft"
        logger.info("✅ Backend: audiocraft")
    except ImportError:
        try:
            # Fall back to transformers (always pip-installable)
            import transformers  # noqa: F401
            _BACKEND = "transformers"
            logger.info("✅ Backend: transformers (audiocraft not found)")
            logger.info("   For audiocraft on Windows run: install_windows.bat")
        except ImportError:
            raise RuntimeError(
                "No music backend found!\n"
                "Run ONE of these:\n"
                "  pip install transformers sentencepiece\n"
                "  OR  install_windows.bat  (for audiocraft)"
            )
    return _BACKEND


# ── Model loading ─────────────────────────────────────────────────────────────

def get_model():
    """Load and cache MusicGen model. Called lazily on first generation."""
    global _model, _processor
    if _model is not None:
        return _model

    backend = _detect_backend()
    logger.info("⏳ Loading MusicGen model — first run may take 1-2 minutes...")

    if backend == "audiocraft":
        _load_audiocraft()
    else:
        _load_transformers()

    logger.info("✅ Model ready.")
    return _model


def _load_audiocraft():
    global _model
    from audiocraft.models import MusicGen
    _model = MusicGen.get_pretrained("facebook/musicgen-small")


def _load_transformers():
    global _model, _processor
    import torch
    from transformers import AutoProcessor, MusicgenForConditionalGeneration

    name = "facebook/musicgen-small"
    _processor = AutoProcessor.from_pretrained(name)
    _model = MusicgenForConditionalGeneration.from_pretrained(name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _model = _model.to(device)
    logger.info(f"   Running on: {device}")


# ── Prompt builder ────────────────────────────────────────────────────────────

def build_prompt(mood: str, genre: str, tempo: int) -> str:
    """
    Convert user selections into a rich text prompt for MusicGen.

    Example:
      mood='happy', genre='lo-fi', tempo=90
      → "Generate a happy lo-fi instrumental music track at 90 BPM,
         uplifting, cheerful, bright in character,
         with vinyl crackle, soft beats and mellow chords. No vocals."
    """
    mood_map = {
        "happy":     "uplifting, cheerful, bright",
        "sad":       "melancholic, slow, emotional",
        "energetic": "fast-paced, driving, powerful",
        "calm":      "peaceful, soft, relaxing",
        "romantic":  "warm, gentle, tender",
        "angry":     "intense, heavy, aggressive",
        "focused":   "minimal, steady, concentration-enhancing",
        "dreamy":    "ethereal, floating, ambient",
    }
    genre_map = {
        "lo-fi":      "with vinyl crackle, soft beats and mellow chords",
        "classical":  "with orchestral instruments, strings and piano",
        "jazz":       "with smooth jazz chords, bass and brushed drums",
        "electronic": "with synthesizers, electronic beats and arpeggios",
        "ambient":    "with long atmospheric pads and reverb-drenched tones",
        "rock":       "with electric guitar, drums and bass",
        "hip-hop":    "with boom-bap beats, bass lines and sampled chords",
        "cinematic":  "with sweeping orchestral layers and emotional swells",
    }

    mood_desc  = mood_map.get(mood.lower(),  mood)
    genre_desc = genre_map.get(genre.lower(), genre)

    prompt = (
        f"Generate a {mood} {genre} instrumental music track at {tempo} BPM, "
        f"{mood_desc} in character, {genre_desc}. "
        f"No vocals. Pure instrumental."
    )
    logger.info(f"Prompt → {prompt}")
    return prompt


# ── Main generation entry point ───────────────────────────────────────────────

def generate_music(
    mood: str,
    genre: str,
    tempo: int,
    duration: int = 15,
    output_dir: str = "generated_music",
) -> str:
    """
    Generate music and save as WAV.

    Returns the filename (not full path) of the saved file.
    """
    os.makedirs(output_dir, exist_ok=True)
    prompt   = build_prompt(mood, genre, tempo)
    backend  = _detect_backend()
    get_model()  # ensure model is loaded

    logger.info(f"🎵 Generating: mood={mood}, genre={genre}, tempo={tempo}, duration={duration}s")
    t0 = time.time()

    if backend == "audiocraft":
        audio, sr = _gen_audiocraft(prompt, duration)
    else:
        audio, sr = _gen_transformers(prompt, duration)

    logger.info(f"✅ Done in {time.time()-t0:.1f}s")

    # Save WAV — no C++ / av / ffmpeg needed for .wav
    import soundfile as sf
    filename = f"music_{uuid.uuid4().hex[:8]}.wav"
    filepath = os.path.join(output_dir, filename)
    sf.write(filepath, audio, sr)
    logger.info(f"💾 Saved: {filepath}")
    return filename


# ── Backend implementations ───────────────────────────────────────────────────

def _gen_audiocraft(prompt: str, duration: int):
    import torch
    model = _model
    model.set_generation_params(
        duration=duration,
        temperature=1.0,
        top_k=250,
        top_p=0.0,
        cfg_coef=3.0,
    )
    with torch.no_grad():
        wav = model.generate([prompt])  # [1, ch, samples]
    audio = wav[0].squeeze().cpu().numpy()
    return audio, model.sample_rate     # 32000 Hz


def _gen_transformers(prompt: str, duration: int):
    """
    Pure-Python HuggingFace path — zero C++ dependencies.
    Works on any Windows machine with just:
        pip install transformers sentencepiece torch soundfile
    """
    import torch
    model     = _model
    processor = _processor
    device    = next(model.parameters()).device

    inputs = processor(text=[prompt], padding=True, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # frame_rate ≈ 50 tok/s for musicgen-small
    frame_rate     = model.config.audio_encoder.frame_rate
    max_new_tokens = int(duration * frame_rate)

    with torch.no_grad():
        audio_values = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            guidance_scale=3.0,
        )

    audio = audio_values[0, 0].cpu().float().numpy()

    # Normalise to avoid clipping
    peak = np.abs(audio).max()
    if peak > 0:
        audio = audio / peak * 0.95

    sr = model.config.audio_encoder.sampling_rate  # 32000 Hz
    return audio, sr