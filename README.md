
# Vera Merchant AI Assistant - magicpin AI Challenge

## What It Does

This is a Vera-like merchant assistant for WhatsApp-style engagement.

It receives merchant, customer, category, and trigger data from the judge. It decides which trigger matters, writes a useful business message, handles replies, and can execute safe mock tools when the merchant says yes.

## Architecture

```text
bot.py
  FastAPI app with the 5 required challenge endpoints

run.py
  Starts the bot server

config.py
  Environment config for LLM, Ollama fallback, SQLite path, and server port

core/context_store.py
  SQLite-backed storage for categories, merchants, customers, triggers,
  conversations, suppression keys, and tool actions

core/decision_engine.py
  Scores triggers using urgency, merchant importance, recency, category priority,
  cooldowns, and business-fit signals

core/prompt_builder.py
  Builds structured prompts for the LLM

core/llm_client.py
  Unified LLM client. Tries configured provider first, then Ollama if enabled

core/composer.py
  Creates outgoing messages using LLM first, then rule-based fallback

core/conversation_manager.py
  Handles auto-replies, hostile replies, yes/commitment, and tool execution

tools/simulated_tools.py
  Safe callable mock tools:
  - run_campaign
  - update_google_business_profile
  - send_customer_message
  - draft_google_post
```

## Persistent Storage

The bot uses SQLite automatically.

Default database file:

```text
vera_state.db
```

It stores:

- merchants
- customers
- triggers
- categories
- conversations
- tool actions
- suppression keys

You can override the path:

```powershell
$env:DB_PATH="vera_state.db"
```

## Setup

Install dependencies:

```powershell
pip install -r requirements.txt
```

Run with Gemini:

```powershell
$env:LLM_PROVIDER="gemini"
$env:LLM_MODEL="gemini-2.0-flash"
$env:LLM_API_KEY="your-gemini-api-key"
$env:USE_OLLAMA="true"
python run.py
```

Run with local Ollama only:

```powershell
$env:LLM_PROVIDER="ollama"
$env:USE_OLLAMA="true"
$env:OLLAMA_MODEL="llama3.1"
python run.py
```

Health check:

```powershell
Invoke-WebRequest http://localhost:8080/v1/healthz
```

Reply flow test:

```powershell
python test_replies.py
```

Judge simulator:

```powershell
$env:BOT_URL="http://localhost:8080"
$env:LLM_PROVIDER="gemini"
$env:LLM_MODEL="gemini-2.0-flash"
$env:LLM_API_KEY="your-gemini-api-key"
python judge_simulator.py
```

## Notes

The mock tools do not call real external APIs. They return structured JSON and store their results in SQLite, so the system looks and behaves like it executed an action safely.

The decision engine is scoring-based, not just urgency-based. It prefers urgent business-impact triggers such as performance drops, renewals, supply alerts, and compliance deadlines, while preventing repeated sends through suppression keys and cooldowns.

If Gemini returns `HTTP Error 429: Too Many Requests`, the bot can still use deterministic fallback messages and optional local Ollama fallback. The judge simulator still needs its own working LLM quota to score.
