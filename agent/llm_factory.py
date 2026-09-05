import os
from typing import Optional
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

def _get_api_key() -> str:
    """Retrieves and validates the Gemini API key from environment variables."""
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise ValueError(
            "Gemini API key is not configured. Please set GEMINI_API_KEY in your .env file."
        )
    return key

def get_router_llm() -> ChatGoogleGenerativeAI:
    """Returns the fast Gemini model for intent routing."""
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        temperature=0.0,
        api_key=_get_api_key(),
    )

def get_sql_engine_llm(model_name: Optional[str] = None) -> ChatGoogleGenerativeAI:
    """Returns the Gemini model configured for SQL generation with medium reasoning."""
    model = model_name or "gemini-3.8-flash"
    kwargs = {}
    if "flash" in model.lower() and "lite" not in model.lower():
        kwargs["thinking_config"] = {"thinking_level": "medium"}
        
    return ChatGoogleGenerativeAI(
        model=model,
        temperature=0.0,
        api_key=_get_api_key(),
        **kwargs
    )

def get_synthesizer_llm(model_name: Optional[str] = None) -> ChatGoogleGenerativeAI:
    """Returns the Gemini model for synthesis and fallback with high reasoning."""
    model = model_name or "gemini-3.8-flash"
    kwargs = {}
    if "flash" in model.lower() and "lite" not in model.lower():
        kwargs["thinking_config"] = {"thinking_level": "high"}
        
    return ChatGoogleGenerativeAI(
        model=model,
        temperature=0.0,
        api_key=_get_api_key(),
        **kwargs
    )

def get_validator_llm() -> ChatGoogleGenerativeAI:
    """Returns the fast Gemini model for semantic validation."""
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        temperature=0.0,
        api_key=_get_api_key(),
    )

