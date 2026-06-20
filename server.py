from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import os
import json
import asyncio
import base64
import re
from dotenv import load_dotenv
from contextlib import asynccontextmanager

# Load environment variables from .env file if present
load_dotenv()

# Global variables for models and engines
stt_model = None
llm_orchestrator = None
tts_engine = None
detector = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global stt_model, llm_orchestrator, tts_engine, detector
    print("\n🚀 Starting Eager Pre-Loading of Models before application starts...")
    
    # 1. Load and warm up GPU-accelerated STT (Whisper or Seamless)
    stt_provider = os.getenv("STT_PROVIDER", "whisper").lower().strip()
    if stt_provider == "seamless":
        print("Using ai4bharat/indic-seamless STT...")
        from stt_seamless import SeamlessSpeechToText
        stt_model = SeamlessSpeechToText(model_id="ai4bharat/indic-seamless")
    else:
        print("Using MLX Whisper STT...")
        from stt import SpeechToText
        stt_model = SpeechToText(model_id="mlx-community/whisper-large-v3-turbo")
    
    # 2. Load and initialize LLM Provider Client
    from llm import LLMProvider
    llm_orchestrator = LLMProvider()
    llm_orchestrator.initialize_client()
    
    # 3. Load and warm up Indic-TTS engine (now Edge-TTS based, no pre-loading/warming up required)
    from tts import TextToSpeech
    tts_engine = TextToSpeech()
    
    # 4. Load Lingua Language Detector
    print("Loading Lingua Language Detector...")
    from lingua import LanguageDetectorBuilder, Language
    
    # Restrict to strictly our supported languages to prevent misclassification
    # into unsupported languages (like Persian / fa) which breaks TTS.
    languages = [
        Language.ENGLISH, 
        Language.HINDI, 
        Language.TAMIL, 
        Language.TELUGU, 
        Language.BENGALI, 
        Language.MARATHI, 
        Language.GUJARATI
    ]
    detector = LanguageDetectorBuilder.from_languages(*languages).build()
    
    print("✅ All engines loaded successfully and ready to serve conversation turns!\n")
    yield

app = FastAPI(lifespan=lifespan)

# Add CORS middleware for production deployment readiness
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict this in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def get_stt_model():
    return stt_model

# ------------------------
# STATIC FILES
# ------------------------

@app.get("/")
async def root():
    return FileResponse("static/index.html")

app.mount("/static", StaticFiles(directory="static"), name="static")

# ------------------------
# Streaming TTS Handler
# ------------------------

class StreamingTTSHandler:
    def __init__(self, websocket: WebSocket, language="en"):
        self.ws = websocket
        self.language = language
        self.buffer = ""
        self.sentence_pattern = re.compile(r'([^.!?,\n\u0964\u0965]+[.!?,\n\u0964\u0965]+)')
        self.queue = asyncio.Queue()
        self.tts_task = asyncio.create_task(self._process_queue())

    async def _process_queue(self):
        # A simple regex to strip out common emojis and emoticon characters
        emoji_pattern = re.compile(r'[\U00010000-\U0010ffff]|\u263a|\u2639|[\u2700-\u27bf]')

        while True:
            item = await self.queue.get()
            if item is None:  # Stop signal
                break
                
            sentence, emotion, intensity = item
            
            # Remove emojis before synthesizing
            sentence_stripped = emoji_pattern.sub('', sentence).strip()
            
            if not sentence_stripped:
                self.queue.task_done()
                continue
            
            print(f"Synthesizing sentence ({self.language}) [Emotion: {emotion}, Intensity: {intensity}]: '{sentence_stripped}'")
            audio_b64 = await tts_engine.generate_speech_edge(
                sentence_stripped,
                self.language,
                emotion=emotion,
                intensity=intensity
            )
            audio_format = "mp3"
                
            if audio_b64:
                print(f"Sending audio chunk for: '{sentence_stripped}'")
                print("AUDIO SENT:", sentence_stripped)
                await self.ws.send_json({
                    "type": "audio_chunk",
                    "audio": audio_b64,
                    "text": sentence_stripped,
                    "format": audio_format
                })
            self.queue.task_done()

    async def handle_chunk(self, text_chunk: str, emotion: str = "neutral", intensity: int = 5):
        self.buffer += text_chunk
        while True:
            match = self.sentence_pattern.search(self.buffer)
            if not match:
                break
            sentence = match.group(1)
            self.buffer = self.buffer[match.end():]
            self.queue.put_nowait((sentence, emotion, intensity))

    async def finalize(self, emotion: str = "neutral", intensity: int = 5):
        remaining = self.buffer.strip()
        if remaining:
            self.queue.put_nowait((remaining, emotion, intensity))
        self.buffer = ""
        self.queue.put_nowait(None)  # Signal to stop the TTS task
        await self.tts_task  # Wait for all TTS generation to finish

# ------------------------
# WEBSOCKET
# ------------------------

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):

    await ws.accept()
    session_id = str(id(ws))

    print(f"Client connected, session_id: {session_id}")

    try:

        while True:

            data = await ws.receive_text()

            payload = json.loads(data)
            payload_type = payload.get("type", "text")

            user_text = ""
            language = "en"

            if payload_type == "audio":
                audio_b64 = payload.get("audio")
                if not audio_b64:
                    continue
                
                # Decode base64 audio in-memory
                audio_bytes = base64.b64decode(audio_b64)
                
                try:
                    # Run GPU-accelerated MLX transcription in a thread pool to avoid blocking the main event loop
                    stt_result = await asyncio.to_thread(
                        get_stt_model().transcribe, 
                        audio_bytes
                    )
                    user_text = stt_result["text"].strip()
                    language = stt_result["language"]
                    print(f"STT Result: '{user_text}' (Whisper language: {language})")
                    
                    # Whisper heavily biases towards Urdu script for spoken Hindustani. 
                    # If it outputs Urdu, we instantly re-transcribe and force the language to Hindi.
                    # This guarantees the LLM receives Devanagari text, forcing it to reply in Devanagari.
                    if language == "ur":
                        print("Detected Urdu script! Re-transcribing explicitly as Hindi to enforce Devanagari...")
                        stt_result = await asyncio.to_thread(
                            get_stt_model().transcribe, 
                            audio_bytes,
                            language="hi"
                        )
                        user_text = stt_result["text"].strip()
                        language = "hi"
                        print(f"Forced Hindi STT Result: '{user_text}'")
                except Exception as e:
                    print(f"STT Error: {e}")
                    await ws.send_json({
                        "type": "error",
                        "text": f"STT error: {str(e)}"
                    })
                    continue
                
                if not user_text:
                    continue

                # Send the transcription back to the client
                await ws.send_json({
                    "type": "transcription",
                    "text": user_text
                })
            else:
                user_text = payload.get("text", "").strip()
                if not user_text:
                    continue

            # Detect language using Lingua for highest quality Indian language mapping
            if detector and user_text:
                lang = detector.detect_language_of(user_text)
                if lang:
                    language = lang.iso_code_639_1.name.lower()
                    print(f"Lingua language detection: {language}")

      

            print(f"\nUSER: {user_text}")

            # Send status update
            await ws.send_json({
                "type": "status",
                "status": "thinking"
            })

            try:
                full_reply = []
                last_emotion = "neutral"
                last_intensity = 5
                tts_handler = StreamingTTSHandler(ws, language=language)

                # Fetch response streaming generator directly from the LLM Provider
                async for chunk_data in llm_orchestrator.get_response_stream(user_text, session_id, language=language):
                    text_chunk = chunk_data["text"]
                    emotion = chunk_data["emotion"]
                    intensity = chunk_data["intensity"]
                    last_emotion = emotion
                    last_intensity = intensity
                    
                    full_reply.append(text_chunk)
                    await ws.send_json({
                        "type": "chunk",
                        "text": text_chunk
                    })
                    await tts_handler.handle_chunk(text_chunk, emotion=emotion, intensity=intensity)
                
                # Finalize remaining text in TTS handler
                await tts_handler.finalize(emotion=last_emotion, intensity=last_intensity)

                reply = "".join(full_reply)
                print(f"BOT [{last_emotion} (Intensity: {last_intensity})]: {reply}")

                await ws.send_json({
                    "type": "done",
                    "text": reply,
                    "audio": None
                })

            except Exception as e:
                print(f"Streaming error: {e}")
                await ws.send_json({
                    "type": "error",
                    "text": f"Error: {str(e)}"
                })

    except WebSocketDisconnect:

        print("Client disconnected")

# ------------------------
# HEALTH CHECK
# ------------------------

@app.get("/health")
async def health():
    return {"status": "ok"}
