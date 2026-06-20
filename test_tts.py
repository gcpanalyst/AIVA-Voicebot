import asyncio
from tts import TextToSpeech

async def test():
    tts = TextToSpeech()
    res = await tts.generate_speech_edge("Hello there!", emotion="friendly", intensity=7)
    print("Success:", bool(res))

asyncio.run(test())
