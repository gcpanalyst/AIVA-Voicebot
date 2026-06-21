import base64
import edge_tts
import re

VOICE_MAP = {
    # English
    "en": "en-IN-NeerjaExpressiveNeural",

    # Hindi
    "hi": "hi-IN-SwaraNeural",

    # Tamil
    "ta": "ta-IN-PallaviNeural",

    # Telugu
    "te": "te-IN-ShrutiNeural",

    # Kannada
    "kn": "kn-IN-SapnaNeural",

    # Malayalam
    "ml": "ml-IN-SobhanaNeural",

    # Bengali
    "bn": "bn-IN-TanishaaNeural",

    # Marathi
    "mr": "mr-IN-AarohiNeural",

    # Gujarati
    "gu": "gu-IN-DhwaniNeural",

    # Urdu
    "ur": "ur-IN-GulNeural",

    # Odia/Oriya (not available)
    "or": "hi-IN-SwaraNeural",

    # Assamese (not available)
    "as": "bn-IN-TanishaaNeural",

    # Sanskrit (not available)
    "sa": "hi-IN-SwaraNeural",

    # Nepali
    "ne": "ne-NP-HemkalaNeural",

    # Konkani (not available)
    "kok": "mr-IN-AarohiNeural",

    # Sindhi (not available)
    "sd": "ur-IN-GulNeural",

    # Kashmiri (not available)
    "ks": "ur-IN-GulNeural",

    # Dogri (not available)
    "doi": "hi-IN-SwaraNeural",

    # Maithili (not available)
    "mai": "hi-IN-SwaraNeural",

    # Manipuri (not available)
    "mni": "bn-IN-TanishaaNeural",

    # Bodo (not available)
    "brx": "bn-IN-TanishaaNeural",

    # Santali (not available)
    "sat": "hi-IN-SwaraNeural"
}

EMOTION_SETTINGS = {
    "friendly":   {"rate": "+5%",  "pitch": "+2Hz"},
    "excited":    {"rate": "+20%", "pitch": "+8Hz"},
    "empathetic": {"rate": "-10%", "pitch": "-2Hz"},
    "serious":    {"rate": "-5%",  "pitch": "-4Hz"},
    "curious":    {"rate": "+3%",  "pitch": "+4Hz"},
    "happy":      {"rate": "+12%", "pitch": "+6Hz"},
    "sad":        {"rate": "-15%", "pitch": "-5Hz"},
    "reassuring": {"rate": "-8%",  "pitch": "+1Hz"},
    "playful":    {"rate": "+15%", "pitch": "+7Hz"},
    "confident":  {"rate": "+2%",  "pitch": "-1Hz"},
    "thinking":   {"rate": "-12%", "pitch": "0Hz"},
    "surprised":  {"rate": "+18%", "pitch": "+10Hz"},
    "neutral":    {"rate": "+0%",  "pitch": "+0Hz"}
}

def apply_intensity(value_str, intensity):
    """
    Scale the rate or pitch based on intensity (1-10 scale).
    If intensity is 5, no scaling is applied.
    """
    try:
        # Intensity 5 = 1.0 multiplier
        # Intensity 10 = 1.5x multiplier
        # Intensity 1 = 0.5x multiplier
        multiplier = 0.5 + (intensity / 10.0) 
        
        if value_str.endswith("%"):
            val = float(value_str[:-1])
            return f"{val * multiplier:+.0f}%"
        elif value_str.endswith("Hz"):
            val = float(value_str[:-2])
            return f"{val * multiplier:+.0f}Hz"
    except:
        pass
    return value_str

class TextToSpeech:
    def __init__(self):
        """
        TextToSpeech optimized to use Edge-TTS Indian voices for various languages with dynamic emotion mapping.
        """
        pass

    async def generate_speech_edge(self, text, language="en", emotion="neutral", intensity=5):
        """Generate speech using Edge-TTS Indian voices based on detected language and requested emotion"""
        try:
            # Auto-detect script in text to override mismatched languages
            # E.g. User spoke Hinglish (Lingua detected 'en') but LLM replied in Devanagari
            # Hindi / Marathi / Sanskrit / Nepali
            if re.search(r'[\u0900-\u097F]', text):
                language = "hi"

            # Bengali / Assamese
            elif re.search(r'[\u0980-\u09FF]', text):
                language = "bn"

            # Gurmukhi (Punjabi)
            elif re.search(r'[\u0A00-\u0A7F]', text):
                print("Punjabi detected. Edge-TTS does not support Gurmukhi. Using Hindi fallback.")
                language = "hi"

            # Gujarati
            elif re.search(r'[\u0A80-\u0AFF]', text):
                language = "gu"

            # Odia
            elif re.search(r'[\u0B00-\u0B7F]', text):
                language = "or"

            # Tamil
            elif re.search(r'[\u0B80-\u0BFF]', text):
                language = "ta"

            # Telugu
            elif re.search(r'[\u0C00-\u0C7F]', text):
                language = "te"

            # Kannada
            elif re.search(r'[\u0C80-\u0CFF]', text):
                language = "kn"

            # Malayalam
            elif re.search(r'[\u0D00-\u0D7F]', text):
                language = "ml"

            SUPPORTED_LANGS = {
                "en", "hi", "ta", "te", "kn",
                "ml", "bn", "mr", "gu", "ur", "ne"
            }

            if language not in SUPPORTED_LANGS:
                print(f"Unsupported language {language}, falling back to Hindi")
                language = "hi"

            voice = VOICE_MAP.get(language, "en-IN-NeerjaExpressiveNeural")
            settings = EMOTION_SETTINGS.get(emotion, EMOTION_SETTINGS["neutral"])
            
            rate = apply_intensity(settings["rate"], intensity)
            pitch = apply_intensity(settings["pitch"], intensity)
            print("=" * 80)
            print(f"LANGUAGE: {language}")
            print(f"VOICE: {voice}")
            print(f"RATE: {rate}")
            print(f"PITCH: {pitch}")
            print(f"TEXT: {repr(text)}")
            print("=" * 80)
            communicate = edge_tts.Communicate(
                text, 
                voice,
                rate=rate,
                pitch=pitch
            )
            audio_data = b""
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    audio_data += chunk["data"]
            if audio_data:
                return base64.b64encode(audio_data).decode("utf-8")
            
            # Fallback within try if no audio data is returned
            if language != "en":
                print(f"Edge-TTS: No audio received for voice {voice}, trying en-IN fallback...")
                fallback_communicate = edge_tts.Communicate(
                    text, 
                    "en-IN-NeerjaExpressiveNeural",
                    rate=rate,
                    pitch=pitch
                )
                audio_data = b""
                async for chunk in fallback_communicate.stream():
                    if chunk["type"] == "audio":
                        audio_data += chunk["data"]
                if audio_data:
                    return base64.b64encode(audio_data).decode("utf-8")
            return None
        except Exception as e:
            print(f"Edge-TTS error for {language} with voice {VOICE_MAP.get(language, 'unknown')}: {e}")
            if language != "en":
                try:
                    print("Attempting robust fallback to en-IN-NeerjaExpressiveNeural...")
                    settings = EMOTION_SETTINGS.get(emotion, EMOTION_SETTINGS["neutral"])
                    rate = apply_intensity(settings["rate"], intensity)
                    pitch = apply_intensity(settings["pitch"], intensity)
                    fallback_communicate = edge_tts.Communicate(
                        text, 
                        "en-IN-NeerjaExpressiveNeural",
                        rate=rate,
                        pitch=pitch
                    )
                    audio_data = b""
                    async for chunk in fallback_communicate.stream():
                        if chunk["type"] == "audio":
                            audio_data += chunk["data"]
                    if audio_data:
                        return base64.b64encode(audio_data).decode("utf-8")
                except Exception as fe:
                    print(f"Fallback voice failed as well: {fe}")
            return None
