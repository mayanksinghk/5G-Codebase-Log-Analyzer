import argparse
import json
import warnings
import uvicorn
from typing import Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

warnings.filterwarnings("ignore", category=DeprecationWarning)

from src.rag_pipeline import RAGPipeline
from src.ingest import IngestionPipeline

App = FastAPI(title="5G Security Diagnostic RAG API", version="1.0.0")

App.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

PipelineInstance: Optional[RAGPipeline] = None

@App.on_event("startup")
def initialize_services():
    global PipelineInstance
    try:
        PipelineInstance = RAGPipeline()
        print("[API] RAGPipeline engine loaded successfully.")
    except Exception as E:
        print(f"[API Error] Failed to initialize RAGPipeline: {E}")

class QueryRequest(BaseModel):
    query: str
    top_k: int = 3

# =====================================================================
# STANDARD REST API ENDPOINT (Returns full JSON)
# =====================================================================
@App.post("/query")
def standard_query(payload: QueryRequest):
    """Waits for generation to complete and returns a standard JSON response."""
    if not PipelineInstance:
        raise HTTPException(status_code=500, detail="RAG Pipeline not initialized.")
    
    full_response = ""
    # Consume the generator fully before returning
    for event in PipelineInstance.stream_response(payload.query, top_k=payload.top_k):
        # Assuming event is a dict. Adjust if your generator yields raw strings.
        chunk = event.get("content", "") if isinstance(event, dict) else str(event)
        full_response += chunk
        
    return {
        "query": payload.query,
        "response": full_response,
        "status": "success"
    }

# =====================================================================
# STREAMING REST API ENDPOINT (Server-Sent Events)
# =====================================================================
@App.post("/query/stream")
def stream_query(payload: QueryRequest):
    """Streams the response chunk-by-chunk in real-time."""
    if not PipelineInstance:
        raise HTTPException(status_code=500, detail="RAG Pipeline not initialized.")

    def sse_adapter():
        for event in PipelineInstance.stream_response(payload.query, top_k=payload.top_k):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(sse_adapter(), media_type="text/event-stream")

# =====================================================================
# INGESTION ENDPOINT
# =====================================================================
@App.post("/ingest")
def trigger_ingestion(background_tasks: BackgroundTasks):
    pipeline = IngestionPipeline()
    background_tasks.add_task(pipeline.run)
    return {"status": "accepted", "message": "Corpus ingestion started in the background."}

# =====================================================================
# LOCAL TERMINAL CLI LAYER
# =====================================================================
def run_cli():
    """Interactive loop for running the pipeline locally in the terminal."""
    print("\n" + "=" * 60)
    print(" 5G RAG OFFLINE TERMINAL (Local Mode) ")
    print(" Type 'exit' to quit.")
    print("=" * 60 + "\n")
    
    # Manually initialize the pipeline for CLI mode
    global PipelineInstance
    try:
        PipelineInstance = RAGPipeline()
    except Exception as E:
        print(f"[CLI Error] Failed to load RAGPipeline: {E}")
        return

    while True:
        try:
            user_input = input("\nEnter Query: ").strip()
            if user_input.lower() in ["exit", "quit"]:
                break
            if not user_input:
                continue
            
            print("\n[Response]: ", end="")
            for event in PipelineInstance.stream_response(user_input, top_k=3):
                chunk = event.get("content", "") if isinstance(event, dict) else str(event)
                print(chunk, end="", flush=True)
            print("\n")
        except KeyboardInterrupt:
            print("\nSession aborted.")
            break

# =====================================================================
# EXECUTION ROUTER
# =====================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch 5G API or Local CLI")
    parser.add_argument("--api", action="store_true", help="Launch FastAPI REST Server")
    args = parser.parse_args()

    if args.api:
        # Launch the REST endpoints
        uvicorn.run("main:App", host="0.0.0.0", port=8000, reload=True)
    else:
        # Launch the local terminal interface
        run_cli()