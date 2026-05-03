"""
Configuration for the Vera-like Merchant AI Assistant.

Supports multiple LLM providers via environment variables.
Default: Google Gemini (free tier available).

Environment variables:
    LLM_PROVIDER  — "gemini" | "openai" | "anthropic" | "deepseek" | "groq" (default: gemini)
    LLM_API_KEY   — Your API key for the chosen provider
    LLM_MODEL     — Optional model override (uses sensible defaults per provider)
    BOT_PORT      — Port to run the bot on (default: 8080)
"""

import os

# ─── LLM Configuration ───────────────────────────────────────────────────────

LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "gemini").lower()
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_MODEL = os.environ.get("LLM_MODEL", "gemini-2.0-flash")
USE_OLLAMA = os.environ.get("USE_OLLAMA", "true").lower() in {"1", "true", "yes", "on"}
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.1")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")

# Default models per provider (fast + capable enough for composition)
DEFAULT_MODELS = {
    "gemini": "gemini-2.0-flash",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-sonnet-20241022",
    "deepseek": "deepseek-chat",
    "groq": "llama-3.1-70b-versatile",
}

def get_model() -> str:
    """Return the model name to use, falling back to provider default."""
    return LLM_MODEL or DEFAULT_MODELS.get(LLM_PROVIDER, "gemini-2.0-flash")


# ─── Bot Server Configuration ────────────────────────────────────────────────

BOT_PORT = int(os.environ.get("PORT", os.environ.get("BOT_PORT", "8080")))
BOT_HOST = "0.0.0.0"
DB_PATH = os.environ.get("DB_PATH", "vera_state.db")

# ─── Operational Limits ──────────────────────────────────────────────────────

MAX_ACTIONS_PER_TICK = 20          # Judge cap per tick
LLM_TIMEOUT_SECONDS = 25          # Leave 5s headroom for the 30s judge timeout
MAX_BODY_LENGTH = 1000             # Soft cap — messages should be concise
COMPOSITION_TEMPERATURE = 0.3     # Low temp for consistency, slight variation

# ─── Team Metadata ────────────────────────────────────────────────────────────

TEAM_METADATA = {
    "team_name": "Vera Reborn",
    "team_members": ["Manvendra Singh"],
    "model": get_model(),
    "approach": (
        "Single-prompt LLM composer with trigger-kind routing, "
        "category voice injection, merchant data anchoring, "
        "and multi-turn conversation state machine for auto-reply detection, "
        "intent transitions, and graceful exit handling."
    ),
    "contact_email": "manvendra@example.com",
    "version": "1.0.0",
    "submitted_at": "2026-05-02T10:00:00Z",
}
