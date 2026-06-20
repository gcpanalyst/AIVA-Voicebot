import os
import time
import io
import numpy as np
import torch
import torchaudio
import pydub
import static_ffmpeg
import mlx_whisper
import silero_vad

# Resolve and bind portable FFmpeg to PATH for pydub in-memory decoding
static_ffmpeg.add_paths()
import shutil
pydub.AudioSegment.converter = shutil.which("ffmpeg")

class SpeechToText:
    def __init__(self, model_id="mlx-community/whisper-large-v3-turbo"):
        """
        Extremely Fast Apple Silicon MLX Whisper with Native hardware acceleration
        """
        self.model_id = model_id
        print(f"Loading MLX Whisper model '{self.model_id}' on Apple Silicon (M4 Pro GPU)...")
        start_time = time.time()
        
        # Warm up MLX model instantly on startup using empty/silent frames
        self.vad_model = silero_vad.load_silero_vad(onnx=True)
        
        # Warmup transcription in-memory to speed up the first real spoken transcription turn (<100ms)
        warmup_audio = np.random.randn(16000).astype(np.float32) * 0.001
        mlx_whisper.transcribe(warmup_audio, path_or_hf_repo=self.model_id)
        
        print(f"✅ MLX Whisper and VAD warmed up and loaded in {time.time() - start_time:.2f}s")

    def transcribe(self, audio_bytes, language=None):
        """
        Transcribe audio directly in-memory from bytes utilizing MLX & Silero VAD on M4 Pro.
        """
        start_time = time.time()
        
        # Decode the audio bytes completely in-memory using pydub
        audio_seg = pydub.AudioSegment.from_file(io.BytesIO(audio_bytes))
        
        # Convert to 16000Hz mono float32 for Silero VAD and Whisper requirements
        audio_seg = audio_seg.set_frame_rate(16000).set_channels(1)
        samples = np.array(audio_seg.get_array_of_samples()).astype(np.float32)
        
        # Normalize to [-1.0, 1.0] range
        max_val = 1 << (8 * audio_seg.sample_width - 1)
        samples = samples / max_val
        
        # Ensure we construct float32 tensor (explicitly cast torch.from_numpy to float)
        # By default, torch might convert double numpy array or float data to double (Float64),
        # whereas Silero ONNX exclusively requires Float32 (float) tensors.
        samples_tensor = torch.from_numpy(samples).float()
        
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
            
        print(f"VAD speech detected. Transcribing with MLX Whisper...")
        
        start = speech_timestamps[0]["start"]
        end = speech_timestamps[-1]["end"]
        samples = samples[start:end]
        
        # Run M4 Pro GPU accelerated MLX Whisper transcription
        result = mlx_whisper.transcribe(
            samples,
            path_or_hf_repo=self.model_id,
            language=language,
            condition_on_previous_text=False,
            no_speech_threshold=0.4
        )
        
        text = result.get("text", "").strip()
        language_detected = result.get("language", "en")
        
        duration = time.time() - start_time
        print(f"✅ Transcribed in {duration:.3f}s | Result: '{text}'")
        return {
            "text": text,
            "language": language_detected
        }


if __name__ == "__main__":
    stt = SpeechToText()
    
    # Simple test with real file loaded into memory bytes
    if os.path.exists("sample.wav"):
        with open("sample.wav", "rb") as f:
            data = f.read()
        print("Test transcription result:", stt.transcribe(data, language="hi"))