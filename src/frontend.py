import streamlit as st
import requests
import json
import os

# =====================================================================
# DUAL-MODE CONFIGURATION
# =====================================================================
# If running locally, it defaults to the Docker API container. 
# If running remotely, set the BACKEND_URL environment variable on the frontend host.
API_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="5G RAG Diagnostic Agent", layout="wide")
st.title("📡 5G Codebase & Log Analyzer")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Input
if prompt := st.chat_input("Enter your 5G query or paste a log file..."):
    # 1. Add user message to UI
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Setup Assistant Response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""

        # 3. Stream from your FastAPI Backend
        try:
            response = requests.post(
                f"{API_URL}/query/stream",
                json={"query": prompt, "top_k": 3},
                stream=True
            )
            response.raise_for_status()

            # Parse the Server-Sent Events (SSE) stream
            for line in response.iter_lines():
                if line:
                    decoded_line = line.decode('utf-8')
                    if decoded_line.startswith("data: "):
                        # Extract the JSON payload after 'data: '
                        raw_data = decoded_line[6:]
                        chunk_data = json.loads(raw_data)
                        
                        # Handle string chunks or dict chunks based on your generator
                        text_chunk = chunk_data.get("content", "") if isinstance(chunk_data, dict) else str(chunk_data)
                        
                        full_response += text_chunk
                        # Dynamically update the UI
                        message_placeholder.markdown(full_response + "▌")
            
            # Remove the cursor when finished
            message_placeholder.markdown(full_response)

        except requests.exceptions.ConnectionError:
            full_response = f"❌ Error: Cannot connect to backend at {API_URL}"
            message_placeholder.markdown(full_response)

    # 4. Save to history
    st.session_state.messages.append({"role": "assistant", "content": full_response})