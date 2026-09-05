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

def stream_query(thread_id: str, user_query: str) -> Generator[SSEEvent, None, None]:
    """Hits the /query endpoint and yields SSE events."""
    url = f"{BACKEND_URL}/query"
    payload = {"thread_id": thread_id, "user_query": user_query}
    
    # We use stream=True to keep the connection open for Server-Sent Events
    response = requests.post(url, json=payload, stream=True)
    response.raise_for_status()
    
    client = sseclient.SSEClient(response)
    for event in client.events():
        yield SSEEvent(event=event.event, data=event.data)

def stream_resume(thread_id: str, user_response: str) -> Generator[SSEEvent, None, None]:
    """Hits the /resume endpoint and yields SSE events."""
    url = f"{BACKEND_URL}/resume"
    payload = {"thread_id": thread_id, "user_response": user_response}
    
    response = requests.post(url, json=payload, stream=True)
    response.raise_for_status()
    
    client = sseclient.SSEClient(response)
    for event in client.events():
        yield SSEEvent(event=event.event, data=event.data)
