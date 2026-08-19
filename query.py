import os
import json
import requests
import warnings
from dotenv import load_dotenv
from retrieve import ContextRetriever

warnings.filterwarnings("ignore", category=DeprecationWarning)

class GenerationEngine:
    """
    Core RAG Engine: Yields text tokens independently of the UI or Network layer.
    """
    def __init__(self):
        load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "../.env"))
        self.Retriever = ContextRetriever()
        self.OllamaEndpoint = f"{os.getenv('OLLAMA_HOST', 'http://localhost:11434').rstrip('/')}/api/chat"
        self.GenerationLLM = os.getenv("GENERATION_LLM_NAME", "qwen2.5-coder:7b")

    def stream_response(self, UserQuery: str):
        """
        Extracts context and yields the tokenized output back to the caller in real-time.
        """
        TargetDocs = self.Retriever.search_5g_context(UserQuery, TopK=3)

        if not TargetDocs:
            yield "\n[System] No relevant 5G context found in the local database."
            return

        ContextBlocks = []
        for Index, Doc in enumerate(TargetDocs):
            Title = Doc.metadata.get("title", "Unknown")
            Url = Doc.metadata.get("url", "Unknown")
            ContextBlocks.append(f"[Source {Index+1}: {Title} | URL: {Url}]\n{Doc.page_content}")

        FlattenedContext = "\n\n---\n\n".join(ContextBlocks)

        SystemInstruction = (
            "You are an expert 5G protocol security architect. "
            "Answer the user's question using ONLY the provided technical context. "
            "Always cite your sources using the provided Source Title and URL.\n\n"
            f"### RETRIEVED 5G CONTEXT:\n{FlattenedContext}"
        )

        Payload = {
            "model": self.GenerationLLM,
            "messages": [
                {"role": "system", "content": SystemInstruction},
                {"role": "user", "content": UserQuery}
            ],
            "options": {"temperature": 0.1},
            "stream": True
        }

        try:
            Response = requests.post(self.OllamaEndpoint, json=Payload, stream=True)
            Response.raise_for_status()

            # 👉 Yield each token as it arrives instead of printing it
            for Line in Response.iter_lines():
                if Line:
                    JsonChunk = json.loads(Line.decode("utf-8"))
                    if "message" in JsonChunk and "content" in JsonChunk["message"]:
                        yield JsonChunk["message"]["content"]

        except requests.exceptions.RequestException as E:
            yield f"\n[Error] Failed to connect to local Ollama instance: {E}"