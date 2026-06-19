import os
from google import genai
import ollama

class LLMProvider:
    def __init__(self):
        """
        LLM Orchestrator supporting cloud Gemini and local Ollama.
        """
        self.provider = os.getenv("LLM_PROVIDER", "gemini").lower().strip()
        self.gemini_model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash").strip()
        self.ollama_model_name = os.getenv("OLLAMA_MODEL", "llama3:latest").strip()
        self.client = None
        self.conversations = {}

    def get_history(self, session_id):
        if session_id not in self.conversations:
            self.conversations[session_id] = []
        return self.conversations[session_id]

    def add_to_history(self, session_id, role, text):
        if session_id is None:
            return
        history = self.get_history(session_id)
        history.append({"role": role, "content": text})
        # Keep last 20 messages
        if len(history) > 20:
            self.conversations[session_id] = history[-20:]

    def initialize_client(self):
        if self.provider == "gemini" and self.client is None:
            try:
                api_key = os.getenv("GEMINI_API_KEY")
                if api_key:
                    self.client = genai.Client(api_key=api_key)
                else:
                    self.client = genai.Client()
                print(f"Initialized Google GenAI Gemini client successfully using model: {self.gemini_model_name}")
            except Exception as e:
                print(f"Warning: Gemini client could not be initialized: {e}")
        elif self.provider == "ollama":
            print(f"Configured to use local Ollama model: {self.ollama_model_name}")

    async def get_response_stream(self, user_text, session_id=None):
        self.initialize_client()
        
        system_prompt = (
            "You are a concise, helpful, and friendly voice assistant. "
            "VERY IMPORTANT: You MUST reply in the EXACT SAME language as the user's LATEST message. "
            "If the user just spoke English, reply in English. If the user just spoke Hindi, reply in Hindi. "
            "Do not carry over the language from the previous conversation turns. "
            "Keep your responses short, ideally 1-2 sentences."
        )
        
        if session_id:
            self.add_to_history(session_id, "user", user_text)
            history = self.get_history(session_id)
        else:
            history = [{"role": "user", "content": user_text}]
            
        full_reply = []

        if self.provider == "gemini":
            if not self.client:
                raise ValueError("Gemini API client is not initialized. Please check your API key.")
                
            formatted_history = "\n".join([f"{msg['role'].capitalize()}: {msg['content']}" for msg in history[:-1]])
            gemini_prompt = f"{system_prompt}\n\nConversation History:\n{formatted_history}\n\nUser: {user_text}\nAssistant:"
            
            # Use standard async streaming for low latency (< 1s TTFT) with Gemini
            response_stream = await self.client.aio.models.generate_content_stream(
                model=self.gemini_model_name,
                contents=gemini_prompt
            )
            async for chunk in response_stream:
                if chunk.text:
                    full_reply.append(chunk.text)
                    yield chunk.text
        else:
            # Ollama streaming
            async_client = ollama.AsyncClient()
            messages = [{"role": "system", "content": system_prompt}]
            for msg in history:
                messages.append({"role": "user" if msg["role"] == "user" else "assistant", "content": msg["content"]})
                
            response_stream = await async_client.chat(
                model=self.ollama_model_name,
                messages=messages,
                stream=True
            )
            async for chunk in response_stream:
                text_chunk = chunk['message']['content']
                if text_chunk:
                    full_reply.append(text_chunk)
                    yield text_chunk

        if session_id and full_reply:
            self.add_to_history(session_id, "assistant", "".join(full_reply))
