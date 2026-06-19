from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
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

@asynccontextmanager
async def lifespan(app: FastAPI):
    global stt_model, llm_orchestrator, tts_engine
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
        stt_model = SpeechToText(model_id="mlx-community/whisper-small-mlx-q4")
    
    # 2. Load and initialize LLM Provider Client
    from llm import LLMProvider
    llm_orchestrator = LLMProvider()
    llm_orchestrator.initialize_client()
    
    # 3. Load and warm up Indic-TTS engine
    from tts import TextToSpeech
    tts_engine = TextToSpeech()
    tts_engine.load_model()
    
    print("✅ All engines loaded successfully and ready to serve conversation turns!\n")
    yield

app = FastAPI(lifespan=lifespan)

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
    def __init__(self, websocket: WebSocket):
        self.ws = websocket
        self.buffer = ""
        self.sentence_pattern = re.compile(r'([^.!?,\n\u0964\u0965]+[.!?,\n\u0964\u0965]+)')
        self.queue = asyncio.Queue()
        self.tts_task = asyncio.create_task(self._process_queue())

    async def _process_queue(self):
        # A simple regex to strip out common emojis and emoticon characters
        emoji_pattern = re.compile(r'[\U00010000-\U0010ffff]|\u263a|\u2639|[\u2700-\u27bf]')

        while True:
            sentence = await self.queue.get()
            if sentence is None:  # Stop signal
                break
            
            # Remove emojis before synthesizing
            sentence_stripped = emoji_pattern.sub('', sentence).strip()
            
            if not sentence_stripped:
                self.queue.task_done()
                continue
            
            audio_format = "wav"
            if tts_engine.is_hindi(sentence_stripped):
                print(f"Synthesizing Hindi sentence: '{sentence_stripped}'")
                audio_b64 = await asyncio.to_thread(tts_engine.generate_speech, sentence_stripped)
            else:
                print(f"Synthesizing non-Hindi sentence: '{sentence_stripped}'")
                audio_b64 = await tts_engine.generate_speech_edge(sentence_stripped)
                audio_format = "mp3"
                
            if audio_b64:
                print(f"Sending audio chunk for: '{sentence_stripped}'")
                print("AUDIO SENT:", sentence_stripped)
                await self.ws.send_json({
                    "type": "audio_chunk",
                    "audio": audio_b64,
                    "format": audio_format
                })
            self.queue.task_done()

    async def handle_chunk(self, text_chunk: str):
        self.buffer += text_chunk
        while True:
            match = self.sentence_pattern.search(self.buffer)
            if not match:
                break
            sentence = match.group(1)
            self.buffer = self.buffer[match.end():]
            self.queue.put_nowait(sentence)

    async def finalize(self):
        remaining = self.buffer.strip()
        if remaining:
            self.queue.put_nowait(remaining)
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

            if payload_type == "audio":
                audio_b64 = payload.get("audio")
                if not audio_b64:
                    continue
                
                # Decode base64 audio in-memory
                audio_bytes = base64.b64decode(audio_b64)
                
                try:
                    # Run GPU-accelerated MLX transcription in a thread pool to avoid blocking the main event loop
                    user_text = await asyncio.to_thread(
                        get_stt_model().transcribe, 
                        audio_bytes, 
                        language="hi" # Force Hindi/English recognition specifically
                    )
                    user_text = user_text.strip()
                    print(f"STT Result: '{user_text}'")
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

            print(f"\nUSER: {user_text}")

            # Send status update
            await ws.send_json({
                "type": "status",
                "status": "thinking"
            })

            try:
                full_reply = []
                tts_handler = StreamingTTSHandler(ws)

                # Fetch response streaming generator directly from the LLM Provider
                async for text_chunk in llm_orchestrator.get_response_stream(user_text, session_id):
                    full_reply.append(text_chunk)
                    await ws.send_json({
                        "type": "chunk",
                        "text": text_chunk
                    })
                    await tts_handler.handle_chunk(text_chunk)
                
                # Finalize remaining text in TTS handler
                await tts_handler.finalize()

                reply = "".join(full_reply)
                print(f"BOT : {reply}")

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
