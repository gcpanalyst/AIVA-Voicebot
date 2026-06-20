import asyncio
from dotenv import load_dotenv
load_dotenv()
from llm import LLMProvider

async def test():
    p = LLMProvider()
    async for x in p.get_response_stream("Hello!"):
        print(x)

asyncio.run(test())
