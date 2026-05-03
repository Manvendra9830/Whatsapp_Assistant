"""
Vera Merchant AI Assistant — FastAPI Bot
=========================================

5 endpoints matching the magicpin AI Challenge testing contract:
  GET  /v1/healthz    — liveness probe
  GET  /v1/metadata   — team identity
  POST /v1/context    — receive context pushes (category, merchant, customer, trigger)
  POST /v1/tick       — periodic wake-up; bot decides whether to send proactive messages
  POST /v1/reply      — handle merchant/customer replies in active conversations

Run: uvicorn bot:app --host 0.0.0.0 --port 8080
"""

import time
from datetime import datetime
from typing import Any, Optional

from fastapi import FastAPI
from pydantic import BaseModel

from config import TEAM_METADATA
from core.context_store import ContextStore
from core.decision_engine import DecisionEngine
from core.composer import Composer
from core.conversation_manager import ConversationManager

# ─── Application Bootstrap ───────────────────────────────────────────────────

app = FastAPI(
    title="Vera Merchant AI Assistant",
    description="magicpin AI Challenge — Merchant engagement bot",
    version="1.0.0",
)

START_TIME = time.time()

# Core components
store = ContextStore()
composer = Composer()
decision_engine = DecisionEngine(store)
conversation_manager = ConversationManager(store, composer)


# ─── Request/Response Models ─────────────────────────────────────────────────

class ContextPushRequest(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str


class TickRequest(BaseModel):
    now: str
    available_triggers: list[str] = []


class ReplyRequest(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str
    message: str
    received_at: str
    turn_number: int


# ─── Endpoint 0: Root ─────────────────────────────────────────────────────────

@app.get("/")
async def root():
    """Welcome message and server status."""
    return {
        "message": "Vera Merchant AI Assistant is running",
        "endpoints": [
            "/v1/healthz",
            "/v1/metadata",
            "/v1/context",
            "/v1/tick",
            "/v1/reply"
        ]
    }


# ─── Endpoint 1: Health Check ─────────────────────────────────────────────────

@app.get("/v1/healthz")
async def healthz():
    """Liveness probe — returns status and context counts."""
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - START_TIME),
        "contexts_loaded": store.counts(),
    }


# ─── Endpoint 2: Metadata ────────────────────────────────────────────────────

@app.get("/v1/metadata")
async def metadata():
    """Team identity and approach description."""
    return TEAM_METADATA


# ─── Endpoint 3: Context Push ─────────────────────────────────────────────────

@app.post("/v1/context")
async def push_context(body: ContextPushRequest):
    """
    Receive a context push from the judge.
    
    Idempotent by (scope, context_id, version).
    Higher version replaces lower version atomically.
    """
    # Validate scope
    valid_scopes = {"category", "merchant", "customer", "trigger"}
    if body.scope not in valid_scopes:
        return {
            "accepted": False,
            "reason": "invalid_scope",
            "details": f"Scope must be one of: {valid_scopes}",
        }

    result = store.push(body.scope, body.context_id, body.version, body.payload)
    return result


# ─── Endpoint 4: Tick ─────────────────────────────────────────────────────────

@app.post("/v1/tick")
async def tick(body: TickRequest):
    """
    Periodic wake-up. Bot inspects current context and decides whether
    to send proactive messages based on available triggers.
    
    Returns actions[] — zero or more proactive sends.
    """
    # Use decision engine to determine which triggers to act on
    actionable = decision_engine.decide(body.available_triggers, body.now)

    actions = []
    for item in actionable:
        trigger_id = item["trigger_id"]
        trigger = item["trigger"]
        merchant = item["merchant"]
        merchant_id = item["merchant_id"]
        category = item["category"]
        customer = item.get("customer")
        customer_id = item.get("customer_id")
        memory = item.get("memory", {})

        # Generate a meaningful conversation ID
        conv_id = _make_conversation_id(merchant_id, trigger_id, customer_id)

        # Skip if this conversation is suppressed
        if store.is_conversation_suppressed(conv_id):
            continue

        # Compose the message using LLM
        composed = composer.compose(category, merchant, trigger, customer, memory=memory)

        # Determine send_as and template
        send_as = composed.get("send_as", "vera")
        if customer and trigger.get("scope") == "customer":
            send_as = "merchant_on_behalf"

        # Build the action
        identity = merchant.get("identity", {})
        action = {
            "conversation_id": conv_id,
            "merchant_id": merchant_id,
            "customer_id": customer_id,
            "send_as": send_as,
            "trigger_id": trigger_id,
            "template_name": f"vera_{trigger.get('kind', 'generic')}_v1",
            "template_params": [
                identity.get("owner_first_name", identity.get("name", "")),
                composed.get("body", "")[:80],
                "...",
            ],
            "body": composed.get("body", ""),
            "cta": composed.get("cta", "open_ended"),
            "suppression_key": composed.get("suppression_key", ""),
            "rationale": composed.get("rationale", ""),
        }
        actions.append(action)

        # Record in conversation manager
        conversation_manager.record_outbound(
            conv_id, merchant_id, composed.get("body", ""), trigger_id
        )

        # Mark trigger as fired
        suppression_key = trigger.get("suppression_key", "")
        if suppression_key:
            store.mark_trigger_fired(suppression_key)
        store.mark_trigger_kind_fired(merchant_id, trigger.get("kind", ""))

    return {"actions": actions}


# ─── Endpoint 5: Reply ────────────────────────────────────────────────────────

@app.post("/v1/reply")
async def reply(body: ReplyRequest):
    """
    Handle a reply from the simulated merchant/customer.
    
    The bot must respond synchronously with its next move:
    - action: "send" — send a follow-up message
    - action: "wait" — back off for wait_seconds
    - action: "end"  — close the conversation gracefully
    """
    result = conversation_manager.handle_reply(
        conversation_id=body.conversation_id,
        merchant_id=body.merchant_id or "",
        message=body.message,
        turn_number=body.turn_number,
    )

    return result


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _make_conversation_id(
    merchant_id: str,
    trigger_id: str,
    customer_id: Optional[str] = None,
) -> str:
    """
    Generate a meaningful, decodable conversation ID.
    
    Format: conv_{merchant_short}_{trigger_short}[_{customer_short}]
    """
    m_short = merchant_id.split("_")[1] if "_" in merchant_id else merchant_id[:8]
    t_short = trigger_id.split("_", 2)[-1][:20] if "_" in trigger_id else trigger_id[:15]

    if customer_id:
        c_short = customer_id.split("_")[1] if "_" in customer_id else customer_id[:8]
        return f"conv_{m_short}_{t_short}_{c_short}"
    return f"conv_{m_short}_{t_short}"
