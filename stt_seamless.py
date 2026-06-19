import os
import time
import io
import numpy as np
import torch
import pydub
import static_ffmpeg
import shutil
from transformers import SeamlessM4Tv2ForSpeechToText, SeamlessM4TTokenizer, SeamlessM4TFeatureExtractor
import silero_vad

# Resolve and bind portable FFmpeg to PATH for pydub in-memory decoding
static_ffmpeg.add_paths()
pydub.AudioSegment.converter = shutil.which("ffmpeg")

class SeamlessSpeechToText:
    def __init__(self, model_id="ai4bharat/indic-seamless"):
        """
        Indic-Seamless STT using AI4Bharat SeamlessM4T-v2
        """
        self.model_id = model_id
        self.device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading Indic-Seamless model '{self.model_id}' on {self.device}...")
        start_time = time.time()
        
        self.model = SeamlessM4Tv2ForSpeechToText.from_pretrained(self.model_id).to(self.device)
        self.processor = SeamlessM4TFeatureExtractor.from_pretrained(self.model_id)
        self.tokenizer = SeamlessM4TTokenizer.from_pretrained(self.model_id)
        
        # Warm up VAD
        self.vad_model = silero_vad.load_silero_vad(onnx=True)
        
        # Warm up transcription
        silent_audio = np.zeros(16000, dtype=np.float32)
        audio_inputs = self.processor(silent_audio, sampling_rate=16000, return_tensors="pt").to(self.device)
        self.model.generate(**audio_inputs, tgt_lang="hin")
        
        print(f"✅ Indic-Seamless and VAD warmed up and loaded in {time.time() - start_time:.2f}s")

    def transcribe(self, audio_bytes, language=None):
        start_time = time.time()
        
        # Decode the audio bytes completely in-memory using pydub
        audio_seg = pydub.AudioSegment.from_file(io.BytesIO(audio_bytes))
        
        # Convert to 16000Hz mono float32
        audio_seg = audio_seg.set_frame_rate(16000).set_channels(1)
        samples = np.array(audio_seg.get_array_of_samples()).astype(np.float32)
        
        # Normalize to [-1.0, 1.0] range
        max_val = 1 << (8 * audio_seg.sample_width - 1)
        samples = samples / max_val
        
        # Check if voice is present using Silero VAD
        samples_tensor = torch.from_numpy(samples).float()
        speech_timestamps = silero_vad.get_speech_timestamps(
            samples_tensor,
            self.vad_model,
            threshold=0.4,
            sampling_rate=16000
        )
        
        if not speech_timestamps:
            print(f"STT: No active voice detected by VAD (Latency: {time.time() - start_time:.3f}s)")
            return ""
            
        print(f"VAD speech detected. Transcribing with Indic-Seamless...")
        
        audio_inputs = self.processor(samples, sampling_rate=16000, return_tensors="pt").to(self.device)
        
        tgt_lang = "hin"  # Default to Hindi if not specified, since it's Indic Seamless
        if language == "en":
            tgt_lang = "eng"
        elif language == "hi":
            tgt_lang = "hin"
            
        text_out = self.model.generate(**audio_inputs, tgt_lang=tgt_lang)[0].cpu().numpy().squeeze()
        text = self.tokenizer.decode(text_out, clean_up_tokenization_spaces=True, skip_special_tokens=True).strip()
        
        duration = time.time() - start_time
        print(f"✅ Transcribed in {duration:.3f}s | Result: '{text}'")
        return text

if __name__ == "__main__":
    stt = SeamlessSpeechToText()
    
    if os.path.exists("sample.wav"):
        with open("sample.wav", "rb") as f:
            data = f.read()
        print("Test transcription result:", stt.transcribe(data, language="hi"))