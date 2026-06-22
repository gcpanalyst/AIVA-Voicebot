import os
import time
import io
import numpy as np
import torch
import pydub
import static_ffmpeg
from faster_whisper import WhisperModel
import silero_vad
import threading
import os
import traceback

cuda_paths = [
    "/usr/local/cuda/lib64",
    "/usr/lib/x86_64-linux-gnu",
]

for p in cuda_paths:
    if os.path.exists(p):
        os.environ["LD_LIBRARY_PATH"] = (
            p + ":" + os.environ.get("LD_LIBRARY_PATH", "")
        )
# Resolve and bind portable FFmpeg to PATH for pydub in-memory decoding
static_ffmpeg.add_paths()
import shutil
pydub.AudioSegment.converter = shutil.which("ffmpeg")

class SpeechToText:
    def __init__(self):
        start_time = time.time()

        self._lock = threading.Lock()

        print("Loading Faster-Whisper on NVIDIA L4...")

        self.vad_model = silero_vad.load_silero_vad(onnx=True)

        self.model = WhisperModel(
            "small",
            device="cuda",
            compute_type="float16"
        )
        warmup_audio = np.zeros(16000, dtype=np.float32)

        try:
            segments, _ = self.model.transcribe(
                warmup_audio,
                beam_size=1
            )
            list(segments)
        except:
            pass

        print(
            f"✅ Faster-Whisper + Silero loaded in "
            f"{time.time() - start_time:.2f}s"
        )
    def transcribe(self, audio_bytes, language=None):
        """
        Transcribe audio directly in-memory from bytes utilizing MLX & Silero VAD on M4 Pro.
        """
        start_time = time.time()
        
        try:
            # Decode the audio bytes completely in-memory using pydub
            audio_seg = pydub.AudioSegment.from_file(io.BytesIO(audio_bytes))
            
            # Convert to 16000Hz mono float32 for Silero VAD and Whisper requirements
            audio_seg = audio_seg.set_frame_rate(16000).set_channels(1)
            samples = np.array(audio_seg.get_array_of_samples()).astype(np.float32)
        except Exception as e:
            print(f"STT: Audio decoding failed: {e}")
            return {"text": "", "language": "en"}
        
        # Normalize to [-1.0, 1.0] range
        max_val = 1 << (8 * audio_seg.sample_width - 1)
        samples = samples / max_val
        
        # Ensure we construct float32 tensor (explicitly cast torch.from_numpy to float)
        samples_tensor = torch.from_numpy(samples).float()
        
        try:
            # Check if voice is present using Silero VAD first
            speech_timestamps = silero_vad.get_speech_timestamps(
                samples_tensor,
                self.vad_model,
                threshold=0.3,
                sampling_rate=16000
            )
            
            if not speech_timestamps:
                print(f"STT: No active voice detected by VAD (Latency: {time.time() - start_time:.3f}s)")
                return {
                    "text": "",
                    "language": "en"
                }
                
            print("VAD speech detected. Transcribing with Faster-Whisper...")
            
            # Add padding to VAD timestamps to prevent clipping the first/last words (0.2s = 3200 samples)
            padding = 3200
            start = max(0, speech_timestamps[0]["start"] - padding)
            end = min(len(samples), speech_timestamps[-1]["end"] + padding)
            samples = samples[start:end]
            samples = samples.astype(np.float32)
            
            # Use threading Lock to ensure GPU inference is thread-safe across multiple concurrent WebSocket clients
            with self._lock:
                # Run M4 Pro GPU accelerated MLX Whisper transcription
                print("=" * 50)
                print("dtype:", samples.dtype)
                print("shape:", samples.shape)
                print("min:", np.min(samples))
                print("max:", np.max(samples))
                print("nan:", np.isnan(samples).any())
                print("inf:", np.isinf(samples).any())
                print("contiguous:", samples.flags["C_CONTIGUOUS"])

                samples = np.ascontiguousarray(samples, dtype=np.float32)
                segments, info = self.model.transcribe(
                    samples,
                    language="en",   # test
                    beam_size=1,
                    vad_filter=False,
                    condition_on_previous_text=False
                )

            text = "".join(segment.text for segment in segments).strip()
            language_detected = info.language
            
            # Filter out common Whisper hallucination artifacts
            hallucinations = ["Thank you.", "Thank you", "Ammen", "Subtitles by", "Ammen.", "Thank you for watching"]
            if text in hallucinations or len(text.replace(".", "").strip()) <= 1:
                text = ""

            duration = time.time() - start_time
            print(f"✅ Transcribed in {duration:.3f}s | Result: '{text}'")
            return {
                "text": text,
                "language": language_detected
            }
            
        except Exception as e:
            traceback.print_exc()
            return {"text": "", "language": "en"}


if __name__ == "__main__":
    stt = SpeechToText()
    
    # Simple test with real file loaded into memory bytes
    if os.path.exists("sample.wav"):
        with open("sample.wav", "rb") as f:
            data = f.read()
        print("Test transcription result:", stt.transcribe(data, language="hi"))