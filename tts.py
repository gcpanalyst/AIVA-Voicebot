import os
import base64
import aiohttp
import asyncio


class TextToSpeech:
    """
    Sarvam AI Cloud TTS
    Returns base64 encoded audio compatible with your existing websocket pipeline.
    """

    def __init__(self):
        self.api_key = os.getenv("SARVAM_API_KEY")

        self.language_map = {
            "en": "en-IN",
            "hi": "hi-IN",
            "ta": "ta-IN",
            "te": "te-IN",
            "kn": "kn-IN",
            "ml": "ml-IN",
            "bn": "bn-IN",
            "gu": "gu-IN",
            "mr": "mr-IN",
            "ur": "hi-IN",
            "ne": "hi-IN",
            "or": "hi-IN",
            "as": "bn-IN"
        }

    async def generate_speech(
        self,
        text: str,
        language: str = "en",
        speaker: str = "anushka"
    ):
        """
        Generate speech using Sarvam AI Cloud TTS

        Args:
            text: Text to synthesize
            language: ISO language code (en, hi, ta, te, kn, ml, bn, gu, mr)
            speaker: Voice name

        Returns:
            Base64 encoded WAV audio string
        """

        if not text or not text.strip():
            return None

        if not self.api_key:
            print("SARVAM_API_KEY not found")
            return None

        lang_code = self.language_map.get(language, "en-IN")

        payload = {
            "inputs": [text],
            "target_language_code": lang_code,
            "speaker": speaker
        }

        headers = {
            "api-subscription-key": self.api_key,
            "Content-Type": "application/json"
        }

        try:
            print("=" * 80)
            print("SARVAM TTS")
            print(f"LANGUAGE : {lang_code}")
            print(f"SPEAKER  : {speaker}")
            print(f"TEXT     : {text[:200]}")
            print("=" * 80)

            async with aiohttp.ClientSession() as session:
                async with session.post(
                    "https://api.sarvam.ai/text-to-speech",
                    json=payload,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=60)
                ) as response:

                    if response.status != 200:
                        error_text = await response.text()
                        print(f"Sarvam API Error ({response.status})")
                        print(error_text)
                        return None

                    result = await response.json()

                    if not result.get("audios"):
                        print("No audio returned from Sarvam")
                        return None

                    return result["audios"][0]

        except asyncio.TimeoutError:
            print("Sarvam request timed out")
            return None

        except Exception as e:
            print(f"Sarvam TTS Error: {e}")
            return None