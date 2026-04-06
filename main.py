import torch
import logging
import os
import sys
import subprocess
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from transformers import AutoProcessor, AutoModel, pipeline

# ── Logging Configuration ──────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("SeamlessAPI")

# ── Constants & Config ──────────────────────────────────────────────────────
# Defaulting to hf-seamless-m4t-medium as it fits most standard RAM (8GB-16GB)
# For high-end GPUs or 32GB+ RAM, use "facebook/seamless-m4t-v2-large"
MODEL_ID = os.getenv("MODEL_ID", "facebook/hf-seamless-m4t-medium")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# torch_dtype: float16 on GPU (saves 50% RAM), float32 on CPU
TORCH_DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

# ── Model Manager ──────────────────────────────────────────────────────────
class ModelManager:
    """Manages the lifecycle and inference of SeamlessM4T models."""
    def __init__(self):
        self.processor = None
        self.model = None
        self.asr_pipe = None

    def load(self):
        if self.model is not None:
            return

        logger.info(f"🚀 Initializing model: {MODEL_ID} on {DEVICE} ({TORCH_DTYPE})")
        try:
            self.processor = AutoProcessor.from_pretrained(MODEL_ID)
            self.model = AutoModel.from_pretrained(
                MODEL_ID,
                torch_dtype=TORCH_DTYPE,
                low_cpu_mem_usage=True
            ).to(DEVICE)
            self.model.eval()

            # Initialize a pipeline for ASR/Transcription tasks to handle audio preprocessing
            self.asr_pipe = pipeline(
                "automatic-speech-recognition",
                model=self.model,
                tokenizer=self.processor.tokenizer,
                feature_extractor=self.processor.feature_extractor,
                device=0 if DEVICE == "cuda" else -1
            )
            logger.info(f"✅ Model {MODEL_ID} successfully loaded and ready.")
        except Exception as e:
            logger.error(f"❌ Failed to load model: {e}", exc_info=True)
            raise RuntimeError(f"Model loading failed: {e}")

    def generate_text(self, text: str, src_lang: str, tgt_lang: str):
        self.load()
        inputs = self.processor(text=text, src_lang=src_lang, return_tensors="pt").to(DEVICE)
        
        with torch.no_grad():
            outputs = self.model.generate(**inputs, tgt_lang=tgt_lang, generate_speech=False)
        
        # Handle tuple output from older/v1 models
        tokens = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
        return self.processor.decode(tokens[0].tolist(), skip_special_tokens=True)

    def transcribe_audio(self, audio_path: str, tgt_lang: str = "eng"):
        self.load()
        import torchaudio
        
        # Load and preprocess audio
        audio, orig_freq = torchaudio.load(audio_path)
        if orig_freq != 16000:
            import torchaudio.transforms as T
            audio = T.Resample(orig_freq, 16000)(audio)

        # Process audio features
        inputs = self.processor(audios=audio, sampling_rate=16000, return_tensors="pt").to(DEVICE)

        # Step 1: Generate Translation/Transcription directly from audio
        with torch.no_grad():
            outputs = self.model.generate(**inputs, tgt_lang=tgt_lang, generate_speech=False)
        
        tokens = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
        translation = self.processor.decode(tokens[0].tolist(), skip_special_tokens=True)
        
        return translation, translation # Simplified for S2TT

manager = ModelManager()

# ── API Schemas ─────────────────────────────────────────────────────────────
class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1)
    src_lang: str = "eng"
    tgt_lang: str = "fra"

class SpeechRequest(BaseModel):
    audio_path: str
    tgt_lang: str = "fra"

# ── FastAPI Lifecycle ────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Eager loading on startup
    try:
        manager.load()
    except Exception as e:
        logger.warning(f"Startup loading failed (will retry on usage): {e}")
    yield

app = FastAPI(
    title="SeamlessM4T Translation API",
    version="2.1.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Language Mapper ──────────────────────────────────────────────────────────
# Maps friendly names to BCP-47 codes required by SeamlessM4T
LANG_MAP = {
    "Afrikaans": "afr", "Albanian": "sq",  "Amharic": "amh",  "Arabic": "arb",
    "Armenian":  "hye", "Azerbaijani": "az","Basque":  "eu",   "Belarusian": "be",
    "Bengali":   "ben", "Bosnian":  "bs",  "Bulgarian":"bg",   "Catalan": "cat",
    "Chinese (Simplified)":  "cmn",
    "Chinese (Traditional)": "yue",
    "Croatian":  "hrv", "Czech":    "ces", "Danish":  "dan",   "Dutch":   "nld",
    "English":   "eng", "Estonian": "est", "Finnish": "fin",   "French":  "fra",
    "Galician":  "gl",  "Georgian": "kat", "German":  "deu",   "Greek":   "ell",
    "Gujarati":  "guj", "Haitian Creole":"hat","Hausa":"hau",  "Hebrew":  "heb",
    "Hindi":     "hin", "Hungarian":"hun", "Icelandic":"isl",  "Igbo":    "ibo",
    "Indonesian":"ind", "Irish":    "ga",  "Italian": "ita",   "Japanese":"jpn",
    "Javanese":  "jav", "Kannada":  "kan", "Kazakh":  "kaz",   "Khmer":   "khm",
    "Korean":    "kor", "Kurdish":  "kur", "Lao":     "lao",   "Latvian": "lav",
    "Lithuanian":"lit", "Macedonian":"mkd","Malagasy":"mlg",   "Malay":   "zsm",
    "Malayalam": "mal", "Maltese":  "mlt", "Maori":   "mri",   "Marathi": "mar",
    "Mongolian": "mn",  "Nepali":   "npi", "Norwegian":"nor",  "Pashto":  "pbt",
    "Persian":   "pes", "Polish":   "pol", "Portuguese":"por", "Punjabi": "pan",
    "Romanian":  "ron", "Russian":  "rus", "Samoan":  "sm",    "Serbian": "srp",
    "Sinhala":   "sin", "Slovak":   "slk", "Slovenian":"sl",   "Somali":  "som",
    "Spanish":   "spa", "Swahili":  "swh", "Swedish": "swe",   "Tagalog": "tgl",
    "Tajik":     "tgk", "Tamil":    "tam", "Telugu":  "tel",   "Thai":    "tha",
    "Turkish":   "tur", "Ukrainian":"ukr", "Urdu":    "urd",   "Uzbek":   "uzb",
    "Vietnamese":"vie", "Welsh":    "cym", "Yoruba":  "yor",   "Zulu":    "zul",
}

def get_lang_code(lang: str) -> str:
    if lang == "Auto Detect":
        return "eng" # SeamlessM4T v1/v2 usually defaults to English for LID or expects specific tokens
    return LANG_MAP.get(lang, lang) # Fallback to input if not in map

# ── Routes ───────────────────────────────────────────────────────────────────
@app.get("/")
async def serve_home():
    # Priority: static/index.html -> index.html
    paths = ["static/index.html", "index.html"]
    for p in paths:
        if os.path.exists(p):
            return FileResponse(p)
    return JSONResponse({"error": "UI files not found. Ensure index.html is in the root."}, status_code=404)

@app.get("/health")
async def health_check():
    return {
        "status": "ready" if manager.model else "initializing",
        "model": MODEL_ID,
        "device": DEVICE
    }

@app.post("/translate")
async def api_translate(req: TranslateRequest):
    try:
        src = get_lang_code(req.src_lang)
        tgt = get_lang_code(req.tgt_lang)
        
        result = manager.generate_text(req.text, src, tgt)
        return {
            "translation": result,
            "src_lang": req.src_lang,
            "tgt_lang": req.tgt_lang,
            "model": MODEL_ID
        }
    except Exception as e:
        logger.error(f"Translation Error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/transcribe")
async def api_transcribe(req: SpeechRequest):
    if not os.path.exists(req.audio_path):
        raise HTTPException(status_code=404, detail="Audio file not found")
    try:
        tgt = get_lang_code(req.tgt_lang)
        transcript, translation = manager.transcribe_audio(req.audio_path, tgt)
        return {
            "transcript": transcript,
            "translation": translation or transcript,
            "tgt_lang": req.tgt_lang,
            "model": MODEL_ID
        }
    except Exception as e:
        logger.error(f"Transcription Error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/languages")
async def list_langs():
    return {"languages": sorted(list(LANG_MAP.keys()))}

# ── Static Files ─────────────────────────────────────────────────────────────
if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    import uvicorn
    # Optional: Automatically create static folder if it doesn't exist
    if not os.path.exists("static") and os.path.exists("index.html"):
         logger.info("Tip: You can organize your files by moving index.html into a 'static/' folder.")
    
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)