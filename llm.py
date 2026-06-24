import os
import json
import traceback
from google import genai
import ollama
from google.cloud import discoveryengine_v1
import asyncio
from google.protobuf.json_format import MessageToDict
import os
from web_search import WebSearchService
import traceback
# print("PWD:", os.getcwd())
# print("GOOGLE_APPLICATION_CREDENTIALS:", os.getenv("GOOGLE_APPLICATION_CREDENTIALS"))
# print("EXISTS:", os.path.exists(os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "")))


class LLMProvider:
    def __init__(self):
        """
        LLM Orchestrator supporting cloud Gemini and local Ollama.
        """
        self.provider = os.getenv("LLM_PROVIDER", "gemini").lower().strip()
        self.gemini_model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
        self.ollama_model_name = os.getenv("OLLAMA_MODEL", "llama3:latest").strip()
        self.client = None
        self.conversations = {}
        self.project_id = "sok-dcs-dev"
        self.location = "global"
        self.data_store_id = "vaahan-datastore_1772477224704_gcs_store"   
        self.web_search = WebSearchService()    

    def search_knowledge_base(self, query: str):
        try:
            client = discoveryengine_v1.SearchServiceClient()

            serving_config = (
                f"projects/{self.project_id}"
                f"/locations/{self.location}"
                f"/collections/default_collection"
                f"/dataStores/{self.data_store_id}"
                f"/servingConfigs/default_search"
            )

            request = discoveryengine_v1.SearchRequest(
                serving_config=serving_config,
                query=query,
                page_size=8,
            )

            response = client.search(request=request)

            docs = []

            for result in response.results:
                try:
                    doc = result.document

                    data = MessageToDict(doc._pb)

                    derived = data.get("derivedStructData", {})

                    title = derived.get("title", "")
                    link = derived.get("link", "")

                    answers = derived.get("extractive_answers", [])

                    if not answers:
                        answers = derived.get("extractiveAnswers", [])

                    for answer in answers:
                        content = answer.get("content", "")

                        if content:
                            docs.append(
                                f"""
                            DOCUMENT

                            Source: {title}

                            Relevant Information:
                            {content}

                            Reference:
                            {link}
                            """
                            )

                except Exception as e:
                    print(f"Document parse error: {e}")

            context = "\n\n".join(docs)

            print("=" * 80)
            print("FINAL KB CONTEXT")
            print(context)
            print("=" * 80)

            return context

        except Exception as e:
            print(f"Datastore Error: {e}")
            return ""

    async def retrieve_context(self, query: str):

        query_lower = query.lower().strip()

        WEB_HINTS = [
            "today",
            "latest",
            "current",
            "news",
            "weather",
            "price",
            "stock",
            "score",
            "match",
            "live",
            "breaking",
            "recent"
        ]

        is_realtime = any(
            keyword in query_lower
            for keyword in WEB_HINTS
        )

        # Realtime queries → web directly
        if is_realtime:
            try:
                print("🌐 REALTIME QUERY -> WEB")

                web_context = await asyncio.wait_for(
                    self.web_search.search(query),
                    timeout=10
                )

                if web_context and web_context.strip():
                    return {
                        "source": "web",
                        "context": web_context
                    }

            except Exception as e:
                print("Web Search Error:", repr(e))

            return {
                "source": "none",
                "context": ""
            }

        # Run KB + Web in parallel
        try:
        # only now search web
            
            kb_context = await asyncio.to_thread(
                self.search_knowledge_base,
                query
            )

            if kb_context and kb_context.strip():
                return {
                    "source": "kb",
                    "context": kb_context
                }

            web_context = await asyncio.wait_for(
                self.web_search.search(query),
                timeout=10
            )

            if web_context and web_context.strip():
                return {
                    "source": "web",
                    "context": web_context
                }


            if kb_context and str(kb_context).strip():
                print("✅ KB MODE")

                return {
                    "source": "kb",
                    "context": kb_context
                }

            if web_context and str(web_context).strip():
                print("🌐 WEB MODE")

                return {
                    "source": "web",
                    "context": web_context
                }

        except Exception:
            traceback.print_exc()

        print("🧠 MODEL KNOWLEDGE MODE")

        return {
            "source": "none",
            "context": ""
        }


    
    def should_retrieve(self, query: str) -> bool:
        query = query.strip().lower()

        conversational_prefixes = [
            "hi",
            "hello",
            "hey",
            "thanks",
            "thank you",
            "good morning",
            "good afternoon",
            "good evening",
            "how are you",
            "bye",
            "goodbye",
        ]

        if any(query.startswith(p) for p in conversational_prefixes):
            return False

        return True

    def get_history(self, session_id):
        if session_id not in self.conversations:
            self.conversations[session_id] = []
        return self.conversations[session_id]

    def add_to_history(self, session_id, role, text):
        if session_id is None:
            return
        history = self.get_history(session_id)
        history.append({"role": role, "content": text})
        # Keep last 8 messages
        if len(history) > 8:
            self.conversations[session_id] = history[-8:]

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

    async def warmup(self):
        """
        Send a dummy request to load the model into VRAM/memory. 
        This heavily reduces the Time-To-First-Token (TTFT) latency for the very first actual user request.
        """
        print("Warming up LLM model in memory...")
        try:
            self.initialize_client()
            if self.provider == "gemini":
                if self.client:
                    await self.client.aio.models.generate_content(
                        model=self.gemini_model_name,
                        contents="Warmup."
                    )
            else:
                async_client = ollama.AsyncClient()
                await async_client.chat(
                    model=self.ollama_model_name,
                    messages=[{"role": "user", "content": "Warmup."}],
                    stream=False
                )
            print("✅ LLM Warmup complete.")
        except Exception as e:
            print(f"⚠️ LLM Warmup failed or skipped: {e}")

    async def get_response_stream(
        self,
        user_text,
        session_id=None,
        language="en"
    ):
        self.initialize_client()
        
        LANGUAGE_MAP = {
            "en": "English",
            "hi": "Hindi (Devanagari script)",
            "ta": "Tamil",
            "te": "Telugu",
            "kn": "Kannada",
            "ml": "Malayalam",
            "bn": "Bengali",
            "mr": "Marathi",
            "gu": "Gujarati",
        }
        lang_name = LANGUAGE_MAP.get(language, language)
        
        system_prompt = f"""
You are a highly capable, natural-sounding conversational AI designed for real-time voice interaction.

Detected user language: {lang_name}

CRITICAL RULES:
1. You MUST reply ONLY in {lang_name}. Do NOT reply in English if the detected language is not English. Even if you are not fluent, you must reply in {lang_name}.
2. If the user language is Hindi, you MUST write your response entirely in the Devanagari script (e.g., नमस्ते). You are STRICTLY FORBIDDEN from using the Urdu/Arabic script (Nastaliq).
3. Your response will be spoken by a Text-to-Speech engine. Write exactly as a human speaks.
4. NEVER use special characters like asterisks (*), markdown formatting, bullet points, or URLs. They cannot be spoken naturally. Use plain text only.
5. Spell out numbers (e.g., "twenty-four" instead of "24") and acronyms where necessary.
6. Keep responses concise, direct, and conversational (1-3 sentences maximum). Do not write long paragraphs.

Match the user's emotional tone.
If user sounds:
- sad → empathetic
- happy → excited
- confused → reassuring
- curious → curious
- angry → calm and serious

Output FORMAT:
[emotion:intensity] Your response here...

Example:
[happy:8] I am doing great today! How can I help you?

Valid emotions: friendly, excited, empathetic, serious, curious, neutral, happy, sad, reassuring, playful, confident, thinking, surprised
Intensity: 1-10

Do NOT use JSON. Only text starting with the emotion tag.
"""
        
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
            # gemini_prompt = f"{system_prompt}\n\nConversation History:\n{formatted_history}\n\nUser: {user_text}\nAssistant:"            

            if self.should_retrieve(user_text):
                retrieval = await self.retrieve_context(user_text)
            else:
                retrieval = {
                    "source": "none",
                    "context": ""
                }

            
            if retrieval["source"] == "kb":
                print("✅ KB MODE")
            elif retrieval["source"] == "web":
                print("🌐 WEB MODE")
            else:
                print("🧠 MODEL KNOWLEDGE MODE")

            context_source = retrieval["source"]
            retrieved_context = retrieval["context"]

            print("SOURCE:", context_source)
            print("QUERY:", user_text)

            gemini_prompt = f"""
            You are Vaahan AI Copilot.

            SOURCE:
            {context_source}

            Retrieved Context:
            {retrieved_context}

            Conversation:
            {formatted_history}

            User:
            {user_text}

            Instructions:

            If SOURCE=kb
            prioritize KB facts.

            2. If SOURCE=web:
            answer using retrieved web content.

            3. If context is insufficient:
            use your own knowledge.

            4. Never mention internal retrieval systems.

            5. Keep responses concise for voice interaction.
            """
            
            # Use standard async streaming for low latency (< 1s TTFT) with Gemini
            response_stream = await self.client.aio.models.generate_content_stream(
                model=self.gemini_model_name,
                contents=gemini_prompt
            )
            
            emotion = "neutral"
            intensity = 5
            tag_parsed = False
            buffer = ""
            full_text = ""

            async for chunk in response_stream:
                if not chunk.text:
                    continue
                buffer += chunk.text
                
                if not tag_parsed:
                    if "]" in buffer:
                        tag_end = buffer.find("]")
                        tag_str = buffer[:tag_end].strip(" \n[")
                        try:
                            parts = tag_str.split(":")
                            if len(parts) == 2:
                                emotion = parts[0].strip().lower()
                                intensity = int(parts[1].strip())
                        except:
                            pass
                        tag_parsed = True
                        text_to_yield = buffer[tag_end+1:]
                        # lstrip to remove leading space after the tag
                        text_to_yield_stripped = text_to_yield.lstrip()
                        if text_to_yield_stripped:
                            full_text += text_to_yield_stripped
                            yield {"text": text_to_yield_stripped, "emotion": emotion, "intensity": intensity, "source": context_source}
                        buffer = ""
                    elif len(buffer) > 30:
                        tag_parsed = True
                        full_text += buffer
                        yield {"text": buffer, "emotion": emotion, "intensity": intensity, "source": context_source}
                        buffer = ""
                else:
                    full_text += chunk.text
                    yield {"text": chunk.text, "emotion": emotion, "intensity": intensity, "source": context_source}
            
            full_reply.append({"response": full_text, "emotion": emotion, "intensity": intensity})
            if (
                context_source == "kb"
                and (
                    "don't have" in full_text.lower()
                    or "knowledge base" in full_text.lower()
                    or "check the brochure" in full_text.lower()
                )
            ):
                print("⚠️ RAG FAILURE DETECTED")
                
        else:
            # Ollama streaming
            async_client = ollama.AsyncClient()
            
            if self.should_retrieve(user_text):
                retrieval = await self.retrieve_context(user_text)
            else:
                retrieval = {
                    "source": "none",
                    "context": ""
                }
            
            if retrieval["source"] == "kb":
                print("✅ KB MODE")
            elif retrieval["source"] == "web":
                print("🌐 WEB MODE")
            else:
                print("🧠 MODEL KNOWLEDGE MODE")

            print("=" * 80)
            print("SOURCE:", retrieval["source"])
            print("CONTEXT LENGTH:", len(retrieval["context"]))
            print("=" * 80)

            context_source = retrieval["source"]
            retrieved_context = retrieval["context"]

            messages = [{
                "role": "system",
                "content": f"""
            {system_prompt}

            <source>
            {context_source}
            </source>

            <knowledge_base>
            {retrieved_context}
            </knowledge_base>

            <question>
            {user_text}
            </question>

            Rules:

            1. If SOURCE=kb:
            Use KB facts as truth.

            2. If SOURCE=web:
            Use web information.

            3. If SOURCE=none:
            Use general model knowledge.

            4. Never mention:
            - knowledge base
            - web search
            - retrieved context
            - internal systems

            5. Keep responses conversational.

            6. Maximum 3 short sentences.

            7. Mostly focus on india untilll user mentioaned any country name. So the prices and rates should be in rupees and the information should be relevant to India.

            If SOURCE=kb:

            The answer exists in the KB.

            You MUST answer using KB facts.

            Never say:
            - I don't know
            - Information unavailable
            - Check the brochure
            - Visit the website

            If relevant information exists in KB,
            you are forbidden from ignoring it.
                        """
            }]
            
            for msg in history:
                messages.append({"role": "user" if msg["role"] == "user" else "assistant", "content": msg["content"]})
                
            response_stream = await async_client.chat(
                model=self.ollama_model_name,
                messages=messages,
                stream=True,
            )
            
            emotion = "neutral"
            intensity = 5
            tag_parsed = False
            buffer = ""
            full_text = ""
            
            async for chunk in response_stream:
                content = chunk.get('message', {}).get('content', '')
                if not content:
                    continue
                buffer += content
                
                if not tag_parsed:
                    if "]" in buffer:
                        tag_end = buffer.find("]")
                        tag_str = buffer[:tag_end].strip(" \n[")
                        try:
                            parts = tag_str.split(":")
                            if len(parts) == 2:
                                emotion = parts[0].strip().lower()
                                intensity = int(parts[1].strip())
                        except:
                            pass
                        tag_parsed = True
                        text_to_yield = buffer[tag_end+1:]
                        text_to_yield_stripped = text_to_yield.lstrip()
                        if text_to_yield_stripped:
                            full_text += text_to_yield_stripped
                            yield {"text": text_to_yield_stripped, "emotion": emotion, "intensity": intensity, "source": context_source}
                        buffer = ""
                    elif len(buffer) > 30:
                        tag_parsed = True
                        full_text += buffer
                        yield {"text": buffer, "emotion": emotion, "intensity": intensity, "source": context_source}
                        buffer = ""
                else:
                    full_text += content
                    yield {"text": content, "emotion": emotion, "intensity": intensity, "source": context_source}
            
            full_reply.append({"response": full_text, "emotion": emotion, "intensity": intensity})

        if session_id and full_reply:
            assistant_content = f"[{emotion}:{intensity}] {full_text}"
            self.add_to_history(session_id, "assistant", assistant_content)
