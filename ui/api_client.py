import os
import json
import requests
import sseclient
from typing import Generator

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

class SSEEvent:
    """Wrapper to standardize sseclient events."""
    def __init__(self, event: str, data: str):
        self.event = event
        self.data = data

def stream_query(
    thread_id: str,
    user_query: str,
    max_retries: int = 3,
    model_tier: str = "gemini-3.8-flash"
) -> Generator[SSEEvent, None, None]:
    """Hits the /query endpoint and yields SSE events."""
    url = f"{BACKEND_URL}/query"
    payload = {
        "thread_id": thread_id,
        "user_query": user_query,
        "max_retries": max_retries,
        "model_tier": model_tier
    }
    
    # We use stream=True to keep the connection open for Server-Sent Events
    response = requests.post(url, json=payload, stream=True)
    response.raise_for_status()
    
    client = sseclient.SSEClient(response)
    for event in client.events():
        yield SSEEvent(event=event.event, data=event.data)

def stream_resume(
    thread_id: str,
    user_response: str,
    max_retries: int = 3,
    model_tier: str = "gemini-3.8-flash"
) -> Generator[SSEEvent, None, None]:
    """Hits the /resume endpoint and yields SSE events."""
    url = f"{BACKEND_URL}/resume"
    payload = {
        "thread_id": thread_id,
        "user_response": user_response,
        "max_retries": max_retries,
        "model_tier": model_tier
    }
    
    response = requests.post(url, json=payload, stream=True)
    response.raise_for_status()
    
    client = sseclient.SSEClient(response)
    for event in client.events():
        yield SSEEvent(event=event.event, data=event.data)

def get_system_health(timeout: float = 2.5) -> dict:
    """Queries the /health endpoint and returns the system status payload."""
    url = f"{BACKEND_URL}/health"
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        return {
            "status": "unreachable",
            "error": str(e),
            "version": "0.1.0",
            "components": {
                "fastapi": {"status": "unreachable", "url": BACKEND_URL, "error": str(e)}
            }
        }

