import os
import json
import base64
import io
import wave
import numpy as np
import asyncio
import edge_tts
from TTS.utils.synthesizer import Synthesizer

class TextToSpeech:
    def __init__(self):
        """
        AI4Bharat Indic-TTS FastPitch & HiFi-GAN Synthesizer optimized for Apple Silicon.
        """
        self.synthesizer = None
        self.model_path = "models/indic_tts/hi/hi/fastpitch/best_model_patched.pth"
        self.config_path = "models/indic_tts/hi/hi/fastpitch/config.json"
        self.vocoder_path = "models/indic_tts/hi/hi/hifigan/best_model.pth"
        self.vocoder_config_path = "models/indic_tts/hi/hi/hifigan/config.json"

    def load_model(self):
        if self.synthesizer is None:
            try:
                print("Loading Indic-TTS FastPitch & HiFi-GAN models...")
                if os.path.exists(self.model_path) and os.path.exists(self.vocoder_path):
                    self.synthesizer = Synthesizer(
                        tts_checkpoint=self.model_path,
                        tts_config_path=self.config_path,
                        vocoder_checkpoint=self.vocoder_path,
                        vocoder_config=self.vocoder_config_path,
                        use_cuda=False
                    )
                    # Warmup for sub-second latency
                    self.synthesizer.tts("नमस्ते")
                    print("✅ Indic-TTS loaded and warmed up successfully.")
                else:
                    print("Warning: Indic-TTS model files not found.")
            except Exception as e:
                print(f"Error loading Indic-TTS: {e}")
        return self.synthesizer

    async def generate_speech_edge(self, text):
        """Fallback to Edge-TTS for non-Hindi text"""
        try:
            # We'll use a standard English voice by default
            # Edge-TTS actually auto-adjusts nicely, but here is a default.
            communicate = edge_tts.Communicate(text, "en-US-AriaNeural")
            audio_data = b""
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    audio_data += chunk["data"]
            if audio_data:
                return base64.b64encode(audio_data).decode("utf-8")
            return None
        except Exception as e:
            print(f"Edge-TTS error: {e}")
            return None

    def generate_speech(self, text):
        synthesizer = self.load_model()
        if not synthesizer:
            return None
            
        try:
            # Generate waveform array
            wav_array = synthesizer.tts(text)
            
            # Convert raw audio float array to 16-bit PCM bytes
            audio_norm = np.array(wav_array)
            audio_norm = np.clip(audio_norm, -1, 1)
            audio_int16 = (audio_norm * 32767).astype(np.int16)
            
            sample_rate = synthesizer.output_sample_rate
            
            wav_buf = io.BytesIO()
            with wave.open(wav_buf, "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(sample_rate)
                wav_file.writeframes(audio_int16.tobytes())
                
            return base64.b64encode(wav_buf.getvalue()).decode("utf-8")
        except Exception as e:
            print(f"Error synthesizing speech: {e}")
            return None

    def is_hindi(self, text):
        # Detect Devanagari characters (U+0900 to U+097F)
        for char in text:
            if "\u0900" <= char <= "\u097f":
                return True
        return False
