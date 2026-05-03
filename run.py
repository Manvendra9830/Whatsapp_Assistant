"""
Run script for the Vera Merchant AI Assistant.

Usage:
    python run.py

Or directly:
    uvicorn bot:app --host 0.0.0.0 --port 8080
"""

import sys
import os
import uvicorn

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    LLM_PROVIDER,
    LLM_API_KEY,
    USE_OLLAMA,
    OLLAMA_MODEL,
    DB_PATH,
    get_model,
    BOT_PORT,
    BOT_HOST,
)


def main():
    print("=" * 60)
    print("  Vera Merchant AI Assistant — magicpin AI Challenge")
    print("=" * 60)
    print()

    # Validate LLM configuration
    if not LLM_API_KEY and LLM_PROVIDER != "ollama" and not USE_OLLAMA:
        print("ERROR: LLM_API_KEY environment variable is not set!")
        sys.exit(1)

    print(f"  LLM Provider : {LLM_PROVIDER}")
    print(f"  LLM Model    : {get_model()}")
    print(f"  Ollama Fallback : {'on' if USE_OLLAMA else 'off'} ({OLLAMA_MODEL})")
    print(f"  SQLite DB    : {DB_PATH}")
    print(f"  Bot URL      : http://{BOT_HOST}:{BOT_PORT}")
    print()

    uvicorn.run("bot:app", host=BOT_HOST, port=BOT_PORT, log_level="info")


if __name__ == "__main__":
    main()
