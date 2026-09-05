from langchain_google_genai import ChatGoogleGenerativeAI

def get_router_llm() -> ChatGoogleGenerativeAI:
    """Returns the fast Gemini 2.5 Flash Lite model for intent routing."""
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        temperature=0.0
    )

def get_sql_engine_llm() -> ChatGoogleGenerativeAI:
    """Returns the medium thinking Gemini 3.8 Flash model for SQL generation."""
    return ChatGoogleGenerativeAI(
        model="gemini-3.8-flash",
        temperature=0.0,
        model_kwargs={"thinking_config": {"thinking_level": "medium"}}
    )

def get_synthesizer_llm() -> ChatGoogleGenerativeAI:
    """Returns the high thinking Gemini model for synthesis and fallback."""
    return ChatGoogleGenerativeAI(
        model="gemini-3.8-flash",
        temperature=0.0,
        model_kwargs={"thinking_config": {"thinking_level": "high"}}
    )

def get_validator_llm() -> ChatGoogleGenerativeAI:
    """Returns the fast Gemini 3.5 Flash Lite model for validation."""
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        temperature=0.0
    )
