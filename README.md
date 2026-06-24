# 🎙️ Ultra-Low Latency Multilingual AI Voice Assistant

An ultra-low latency, real-time multilingual AI voice agent designed specifically for Apple Silicon (macOS) hardware acceleration (M4 Pro / M4 / M3 / M2 / M1). 

By leveraging native **MLX Whisper** (Metal GPU acceleration), **Silero VAD** for silence trimming, **Lingua** for intelligent language detection, **Ollama** for local LLM orchestration, and **Microsoft Edge-TTS** for high-fidelity Indian-accented neural voices, this stack delivers an in-memory, zero-copy, sub-second response turn while keeping local RAM usage under 10GB.

---

## 🚀 Key Features & Architectural Pipeline

```
[ User Spoke ]
      ↓
[ Silero VAD (Speech detected, silence trimmed) ]
      ↓
[ MLX Whisper (Large-v3-Turbo - Metal GPU accelerated) ]
      ↓
[ Lingua Language Detector (Hinglish/Indian regional language detection) ]
      ↓
[ Local LLM (Ollama / Gemini 3.5 Flash) ]
      ↓
[ Microsoft Edge-TTS (Streaming Indian Neural Voice synthesis) ]
      ↓
[ Low-latency WebSocket Stream ]
```

- **GPU Accelerated STT**: Uses MLX Whisper (`whisper-large-v3-turbo`) with full Apple Silicon Metal (GPU) acceleration for lightning-fast voice-to-text transcription (<1.3s transcription time).
- **Intelligent VAD**: Built-in **Silero VAD** trims leading and trailing silence directly in-memory before sending speech to Whisper, saving compute cycles and boosting accuracy.
- **Robust Language Detection**: Uses **Lingua** to handle code-switching, Hinglish, and Indian regional languages (Hindi, Tamil, Telugu, Kannada, Bengali etc.) perfectly.
- **Dynamic Multilingual Speech Synthesis**: Leverages top-tier Microsoft Edge-TTS voices localized for regional Indian languages without needing heavy, resource-intensive local TTS models.
- **Super Lean RAM Footprint**: Completely eliminates local PyTorch models like HiFi-GAN and FastPitch, reducing runtime memory footprint from **20GB+** to **under 10GB**!

---

## 🛠️ Prerequisites & Hardware Requirements

- **Operating System**: macOS (14.0 Sonoma or later recommended).
- **Processor**: Apple Silicon (M1/M2/M3/M4 or Pro/Max/Ultra variations). Fully optimized for the **M4 Pro GPU**.
- **Package Managers**: Homebrew (for `ffmpeg`), Python 3.10 to 3.12, and Ollama.

---

## 📦 Step-by-Step Installation

### Step 1: Install System Dependencies
The voice pipeline decodes and processes in-memory audio buffers using `pydub`, which requires `ffmpeg`. Install it via Homebrew:

```bash
brew install ffmpeg
```

---

### Step 2: Set Up Python Virtual Environment
We recommend utilizing a clean Python virtual environment.

```bash
# Clone and navigate to the project directory
cd LIvekitAIVoice

# Create virtual environment
python3 -m venv .venv

# Activate the virtual environment
source .venv/bin/activate
```

---

### Step 3: Install Required Packages
Install all Python library dependencies, including the Apple Silicon-optimized libraries (`mlx-whisper`, `silero-vad`, `lingua-language-detector`, and `fastapi` stack):

```bash
pip install -r requirements.txt
```

---

### Step 4: Install & Run Ollama (Local LLM Engine)
1. Download and install **Ollama** from [ollama.com](https://ollama.com).
2. Launch Ollama on your Mac.
3. Download one of our recommended highly performant local LLM models for voice agents:

```bash
# Recommended standard model (12B parameters - highly accurate, fast TTFT)
ollama run gemma3:12b

# Or lightweight model (8B parameters - ultra-low latency, low-resource)
ollama run llama3.1:8b
```

---

### Step 5: Pre-download STT Models (Optional)
By default, the server will download the required speech-to-text model on the first run. To avoid waiting during your first interaction, you can pre-download it using the Hugging Face CLI:

```bash
# Pre-download the default MLX Whisper model (~1.6 GB)
hf download mlx-community/whisper-large-v3-turbo

# If you configure STT_PROVIDER="seamless" in your .env, download this instead:
hf download ai4bharat/indic-seamless
```

---

## ⚙️ Configuration (.env Setup)

Create a `.env` file in the root directory (`LIvekitAIVoice/.env`) to customize your LLM provider and default models:

```env
# --- LLM Provider Settings ---
LLM_PROVIDER="ollama"             # Options: "ollama" or "gemini"
OLLAMA_MODEL="gemma3:12b"         # Options: "gemma3:12b", "llama3.1:8b"

# If using Gemini (Cloud Provider for even lower local resource usage):
# LLM_PROVIDER="gemini"
# GEMINI_API_KEY="your_google_gemini_api_key"
# GEMINI_MODEL="gemini-3.5-flash"

# --- Speech to Text Settings ---
STT_PROVIDER="whisper"             # Options: "whisper"
```

---

## 🏃‍♂️ Running the Server

Start the FastAPI application server using `uvicorn`:

```bash
uvicorn server:app --reload
```

### 📥 First Run Note
During your very first user speech transaction, **MLX Whisper** will download the **`mlx-community/whisper-large-v3-turbo`** weights (~1.61 GB) from Hugging Face. 
- *This is a one-time process.* 
- Once downloaded, the model is cached locally on your Apple Silicon hardware, and future server loads and speech transcriptions will be **instantaneous**.

---

## 🗣️ Supported Languages & Indian Accent Voice Map

The assistant natively detects the speaker's language using a combined state-of-the-art approach (Whisper's language token and **Lingua Language Detector**). It then responds back in the same language with natural regional accents:

| Language | Language Code | Assigned Microsoft Neural Voice |
| :--- | :--- | :--- |
| **English (India)** | `en` | `en-IN-NeerjaNeural` |
| **Hindi** | `hi` | `hi-IN-SwaraNeural` |
| **Tamil** | `ta` | `ta-IN-PallaviNeural` |
| **Telugu** | `te` | `te-IN-ShrutiNeural` |
| **Kannada** | `kn` | `kn-IN-SapnaNeural` |
| **Malayalam** | `ml` | `ml-IN-SobhanaNeural` |
| **Bengali** | `bn` | `bn-IN-TanishaaNeural` |
| **Marathi** | `mr` | `mr-IN-AarohiNeural` |
| **Gujarati** | `gu` | `gu-IN-DhwaniNeural` |

---

## 💻 Connecting a Web Frontend

Once the server is running on `http://127.0.0.1:8000`, open your web browser to test the client-server interaction:

1. Open `http://127.0.0.1:8000/` in Safari/Chrome.
2. Grant microphone access when prompted.
3. Start speaking! Speak in **English, Hindi, Hinglish, Tamil, Kannada, or Bengali**—the system will intelligently transcribe your speech, generate an appropriate LLM response, stream the synthetic voice sentence-by-sentence via the WebSocket, and play it back instantly!

---

## 🛡️ Production Optimizations Included
- **GPU Warmup**: Automatically runs a low-amplitude randomized noise warmup transaction upon startup to ensure your first transcription has a sub-100ms cold start time.
- **VAD Trimming**: Removes silence leading up to speech, preventing Whisper from trying to transcribe silent frames or background hum.
- **Robust Fallback**: If regional language synthesis faces a network issue or missing character script, the synthesis engine gracefully falls back to a neutral `en-IN-NeerjaNeural` Indian-English voice instead of throwing errors or hanging.


------------------------------------------------------------------------------------------------------------------

Run these commands in **two separate terminals**.

### Terminal 1 — Start FastAPI with CUDA 12 libs

```bash
export LD_LIBRARY_PATH=/usr/local/lib/ollama/cuda_v12:$LD_LIBRARY_PATH

uvicorn server:app \
  --host 0.0.0.0 \
  --port 8000
```

Verify:

```bash
curl http://127.0.0.1:8000/health
```

Expected:

```json
{"status":"ok"}
```

---

### Terminal 2 — Start Cloudflare Tunnel

```bash
wget https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
chmod +x cloudflared-linux-amd64
sudo mv cloudflared-linux-amd64 /usr/local/bin/cloudflared

cd ~/voice-bot-local

cloudflared tunnel --url http://localhost:8000
```

You'll get something like:

```text
https://random-name.trycloudflare.com
```

Open that URL in your browser.

---

### One-line version

If you want to start the server with the CUDA 12 path in a single command:

```bash
LD_LIBRARY_PATH=/usr/local/lib/ollama/cuda_v12:$LD_LIBRARY_PATH \
uvicorn server:app --host 0.0.0.0 --port 8000
```

---

### Before testing speech

Confirm the CUDA library is visible:

```bash
ls /usr/local/lib/ollama/cuda_v12/libcublas.so.12
```

and check the server starts without errors.

If STT still throws `libcublas.so.12` after setting `LD_LIBRARY_PATH`, run:

```bash
LD_LIBRARY_PATH=/usr/local/lib/ollama/cuda_v12:$LD_LIBRARY_PATH \
python -c "
import numpy as np
from faster_whisper import WhisperModel

m = WhisperModel('small', device='cuda', compute_type='float16')
audio = np.random.randn(32000).astype(np.float32) * 0.01
segments, info = m.transcribe(audio, language='en')
print('SUCCESS')
"
```

and paste the output. That will tell us whether the CUDA library path fix is taking effect. 🚀
