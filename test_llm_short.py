import asyncio
from dotenv import load_dotenv
load_dotenv()
from llm import LLMProvider

async def test():
    p = LLMProvider()
    # Mock the client stream to yield something short without a tag
    class MockStream:
        async def __aiter__(self):
            class MockChunk:
                text = "Hi!"
            yield MockChunk()
    
    p.provider = "gemini"
    p.client = True # bypass check
    p.gemini_model_name = "mock"
    # We can't mock client.aio easily, but we can see the logic in llm.py
    
