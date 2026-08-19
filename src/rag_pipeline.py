import json
from typing import Dict, Any, Generator
from langchain_community.llms import Ollama 
from src.retrieve import RetrievalEngine
import os

class RAGPipeline:
    def __init__(self):
        self.retriever = RetrievalEngine()
        # Initializing the local LLM
        ollama_url = os.getenv("OLLAMA_HOST", "http://host.docker.internal:11434")
        self.llm = Ollama(model="qwen2.5-coder:7b", 
                          temperature=0.1,
                          base_url=ollama_url)

    def classify_intent(self, user_input: str) -> str:
        """The Router: Classifies the query into SPEC, CODE, or LOG."""
        prompt = f"""
        Analyze the following user input and classify it into exactly ONE of these categories:
        1. 'SPEC': General questions about 5G specifications, protocols, or 3GPP theories.
        2. 'CODE': Questions about how the C++ codebase is implemented, class structures, or function locations.
        3. 'LOG': Pasted error logs, stack traces, or requests to debug/analyze a crash.

        User Input: "{user_input}"
        Respond with ONLY the category word (SPEC, CODE, or LOG) and nothing else.
        """
        # invoke() is fine here because classification is a fast, hidden background step
        response = self.llm.invoke(prompt).strip().upper()
        return response if response in ["SPEC", "CODE", "LOG"] else "SPEC"

    def _handle_spec_query(self, query: str, top_k: int) -> Generator[str, None, None]:
        docs = self.retriever.search_5g_specs(query, top_k=top_k)
        context = "\n\n".join([d.page_content for d in docs])
        
        prompt = f"Answer the 5G question based ONLY on this specification context:\n\nContext:\n{context}\n\nQuestion: {query}"
        
        # Stream the tokens back to the API layer in real-time
        for chunk in self.llm.stream(prompt):
            yield chunk

    def _handle_code_query(self, query: str, top_k: int) -> Generator[str, None, None]:
        code_docs = self.retriever.search_codebase(query, top_k=top_k)
        code_context = "\n\n".join([d.page_content for d in code_docs])
        
        entity_name = query.split()[-1].strip("?") 
        graph_data = self.retriever.multi_hop_architecture_search(entity_name, hop_depth=1)
        
        prompt = f"""
        Answer the codebase question using the C++ source code and the structural graph context.
        
        Graph Structure:
        {json.dumps(graph_data, indent=2)}
        
        C++ Source Code:
        {code_context}
        
        Question: {query}
        """
        
        for chunk in self.llm.stream(prompt):
            yield chunk

    def _handle_log_analysis(self, log_text: str) -> Generator[str, None, None]:
        # Placeholder for your final log diagnostic logic
        yield "Log analysis pipeline executing...\n"
        yield "Extracting traces from log..."

    def stream_response(self, user_input: str, top_k: int = 3) -> Generator[str, None, None]:
        """
        Main entry point for the API. Routes the query and yields the generated response.
        """
        yield f"[System] Classifying intent...\n"
        intent = self.classify_intent(user_input)
        
        if intent == "SPEC":
            yield "[System] Routing to 5G Spec Pipeline...\n\n"
            yield from self._handle_spec_query(user_input, top_k)
            
        elif intent == "CODE":
            yield "[System] Routing to Codebase Graph Pipeline...\n\n"
            yield from self._handle_code_query(user_input, top_k)
            
        elif intent == "LOG":
            yield "[System] Routing to Log Diagnostic Pipeline...\n\n"
            yield from self._handle_log_analysis(user_input)