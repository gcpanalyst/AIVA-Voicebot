# 🚀 Quick Start

## 1. Install Ollama

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Verify:

```bash
ollama --version
```

---

## 2. Pull a Model

Recommended:

```bash
ollama pull coreworxlab/caal-ministral:latest
```

Or lightweight:

```bash
ollama pull llama3.1:8b
```

---

## 3. Create `.env`

```env
LLM_PROVIDER=ollama
OLLAMA_MODEL=gemma3:12b

STT_PROVIDER=whisper
```

---

## 4. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 5. Set CUDA Library Path (Linux + NVIDIA Only)

```bash
export LD_LIBRARY_PATH=/usr/local/lib/ollama/cuda_v12:$LD_LIBRARY_PATH
```

Skip this step on Apple Silicon Macs.

---

## 6. Start the Server

```bash
uvicorn server:app \
  --host 0.0.0.0 \
  --port 8000
```

Or:

```bash
LD_LIBRARY_PATH=/usr/local/lib/ollama/cuda_v12:$LD_LIBRARY_PATH \
uvicorn server:app --host 0.0.0.0 --port 8000
```

---

## 7. Verify

```bash
curl http://127.0.0.1:8000/health
```

Expected:

```json
{"status":"ok"}
```

---

## 8. Optional: Expose Public URL

Install Cloudflare Tunnel:

```bash
wget https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64

chmod +x cloudflared-linux-amd64

sudo mv cloudflared-linux-amd64 /usr/local/bin/cloudflared
```

Start tunnel:

```bash
cloudflared tunnel --url http://localhost:8000
```

You will receive:

```text
https://xxxx.trycloudflare.com
```

Open that URL in your browser.

---

# Architecture

```text
User Speech
    ↓
Silero VAD
    ↓
MLX Whisper
    ↓
Language Detection
    ↓
Ollama / Gemini
    ↓
Edge-TTS
    ↓
WebSocket Audio Stream
```
