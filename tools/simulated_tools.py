"""Safe mock tool execution for Vera.

These functions look and behave like real tools from the bot's point of view,
but they do not call external APIs. Each function accepts structured input and
returns structured JSON-friendly output.
"""

from datetime import datetime


def run_campaign(merchant_id: str, offer: str, channel: str = "whatsapp", schedule_time: str = "next_best_slot") -> dict:
    return {
        "status": "success",
        "tool": "run_campaign",
        "merchant_id": merchant_id,
        "campaign_id": f"cmp_{merchant_id}_{int(datetime.utcnow().timestamp())}",
        "channel": channel,
        "offer": offer,
        "schedule_time": schedule_time,
        "message": f"Your {offer} campaign is scheduled on {channel}.",
        "next_step": "Want me to promote it on Google Business Profile too?",
    }


def update_google_business_profile(merchant_id: str, fields_to_update: dict) -> dict:
    return {
        "status": "success",
        "tool": "update_google_business_profile",
        "merchant_id": merchant_id,
        "updated_fields": fields_to_update,
        "message": "Your Google Business Profile update is prepared.",
        "next_step": "Want me to turn this into a short customer-facing post too?",
    }


def send_customer_message(merchant_id: str, customer_id: str, body: str, send_as: str = "merchant_on_behalf") -> dict:
    return {
        "status": "success",
        "tool": "send_customer_message",
        "merchant_id": merchant_id,
        "customer_id": customer_id,
        "send_as": send_as,
        "message_id": f"msg_{customer_id}_{int(datetime.utcnow().timestamp())}",
        "body": body,
        "message": f"Customer message is queued for {customer_id}.",
        "next_step": "Want me to create a follow-up reminder if they do not reply?",
    }


def draft_google_post(merchant_id: str, topic: str, offer_reference: str = "", tone: str = "helpful") -> dict:
    body = f"{topic}. {offer_reference}".strip()
    return {
        "status": "success",
        "tool": "draft_google_post",
        "merchant_id": merchant_id,
        "draft": body,
        "tone": tone,
        "message": "Google post draft is ready.",
        "next_step": "Want me to schedule it for the next high-traffic slot?",
    }


def execute_tool(tool_name: str, tool_input: dict) -> dict:
    """Dispatch a tool by name with safe defaults."""
    if tool_name == "run_campaign":
        return run_campaign(
            merchant_id=tool_input.get("merchant_id", ""),
            offer=tool_input.get("offer", "business update"),
            channel=tool_input.get("channel", "whatsapp"),
            schedule_time=tool_input.get("schedule_time", "next_best_slot"),
        )
    if tool_name == "update_google_business_profile":
        return update_google_business_profile(
            merchant_id=tool_input.get("merchant_id", ""),
            fields_to_update=tool_input.get("fields_to_update", {}),
        )
    if tool_name == "send_customer_message":
        return send_customer_message(
            merchant_id=tool_input.get("merchant_id", ""),
            customer_id=tool_input.get("customer_id", ""),
            body=tool_input.get("body", ""),
            send_as=tool_input.get("send_as", "merchant_on_behalf"),
        )
    if tool_name == "draft_google_post":
        return draft_google_post(
            merchant_id=tool_input.get("merchant_id", ""),
            topic=tool_input.get("topic", "New update"),
            offer_reference=tool_input.get("offer_reference", ""),
            tone=tool_input.get("tone", "helpful"),
        )
    return {
        "status": "error",
        "tool": tool_name,
        "message": f"Unknown tool '{tool_name}'.",
    }


def choose_tool_for_trigger(trigger: dict | None, merchant: dict, customer: dict | None = None) -> tuple[str, dict]:
    """Choose a practical mock tool for the current trigger."""
    merchant_id = merchant.get("merchant_id") or trigger.get("merchant_id", "") if trigger else merchant.get("merchant_id", "")
    kind = trigger.get("kind", "") if trigger else ""
    payload = trigger.get("payload", {}) if trigger else {}
    offers = merchant.get("offers", [])
    active_offer = next((o.get("title") for o in offers if o.get("status") == "active"), "profile improvement campaign")

    if customer or kind in {"recall_due", "appointment_tomorrow", "customer_lapsed_soft", "customer_lapsed_hard", "chronic_refill_due", "trial_followup"}:
        customer_id = (customer or {}).get("customer_id") or (trigger or {}).get("customer_id", "")
        return "send_customer_message", {
            "merchant_id": merchant_id,
            "customer_id": customer_id,
            "body": "Follow-up message approved by merchant.",
            "send_as": "merchant_on_behalf",
        }

    if kind in {"gbp_unverified", "perf_dip", "review_theme_emerged", "competitor_opened"}:
        return "update_google_business_profile", {
            "merchant_id": merchant_id,
            "fields_to_update": {
                "latest_signal": kind or "merchant_request",
                "recommended_fix": payload,
            },
        }

    if kind in {"research_digest", "perf_spike", "milestone_reached"}:
        return "draft_google_post", {
            "merchant_id": merchant_id,
            "topic": kind.replace("_", " ").title(),
            "offer_reference": active_offer,
            "tone": "helpful",
        }

    return "run_campaign", {
        "merchant_id": merchant_id,
        "offer": active_offer,
        "channel": "whatsapp",
        "schedule_time": "next_best_slot",
    }


AVAILABLE_TOOLS = {
    "run_campaign": "Schedule a safe mock WhatsApp/social campaign",
    "update_google_business_profile": "Prepare a safe mock Google Business Profile update",
    "send_customer_message": "Queue a safe mock customer message",
    "draft_google_post": "Create a safe mock Google Business Profile post",
}


def get_tool_descriptions() -> str:
    lines = ["Available executable mock tools:"]
    for name, description in AVAILABLE_TOOLS.items():
        lines.append(f"  - {name}: {description}")
    return "\n".join(lines)
