"""
Conversation Manager — Tracks multi-turn conversation state.

Handles:
- Auto-reply detection (same canned message repeated)
- Intent transition detection (merchant commits → action mode)
- Hostile/not-interested detection → graceful exit
- Off-topic detection → polite redirect
- Anti-repetition (don't send the same body twice)
- Conversation history per conversation_id
"""

import re
from typing import Optional

from core.composer import Composer
from core.context_store import ContextStore
from tools.simulated_tools import choose_tool_for_trigger, execute_tool


# ─── Auto-Reply Detection Patterns ───────────────────────────────────────────

AUTO_REPLY_PATTERNS = [
    "thank you for contacting",
    "our team will respond",
    "we will get back to you",
    "automated assistant",
    "automated reply",
    "auto-reply",
    "team tak pahuncha",
    "shukriya",
    "currently unavailable",
    "we are closed",
    "please leave a message",
    "your call is important",
    "working hours",
    "out of office",
]

# ─── Intent Commitment Patterns ──────────────────────────────────────────────

COMMITMENT_PATTERNS = [
    r"\byes\b", r"\byes please\b", r"\bhaan\b", r"\bhaa\b",
    r"\blet'?s do it\b", r"\bgo ahead\b", r"\bproceed\b",
    r"\bok do it\b", r"\bok lets\b", r"\bconfirm\b",
    r"\bwhat'?s next\b", r"\bchalo\b", r"\bkar do\b",
    r"\bplease do\b", r"\bsend it\b", r"\bdraft it\b",
    r"\bschedule it\b", r"\bbok\b",
]

# ─── Hostile / Opt-Out Patterns ──────────────────────────────────────────────

HOSTILE_PATTERNS = [
    r"\bstop\b", r"\bnot interested\b", r"\bdon'?t message\b",
    r"\bstop messaging\b", r"\bunsubscribe\b", r"\bspam\b",
    r"\buseless\b", r"\bbothering\b", r"\bleave me alone\b",
    r"\bband karo\b", r"\bmat bhejo\b",
]


class ConversationState:
    """State tracker for a single conversation."""

    def __init__(self, conversation_id: str, merchant_id: str):
        self.conversation_id = conversation_id
        self.merchant_id = merchant_id
        self.turns: list[dict] = []            # All turns in order
        self.auto_reply_count: int = 0          # Consecutive auto-reply count
        self.last_auto_reply_text: str = ""     # Last auto-reply text (for matching)
        self.sent_bodies: set[str] = set()      # Bodies we've already sent (anti-repetition)
        self.ended: bool = False                # Whether conversation has ended
        self.trigger_id: Optional[str] = None   # Trigger that started this conversation
        self.last_tool_result: Optional[dict] = None

    def add_turn(self, role: str, body: str):
        """Add a turn to the conversation history."""
        self.turns.append({"from": role, "body": body, "msg": body})

    def get_history(self) -> list[dict]:
        """Get conversation history for prompt building."""
        return self.turns

    def to_dict(self) -> dict:
        return {
            "conversation_id": self.conversation_id,
            "merchant_id": self.merchant_id,
            "turns": self.turns,
            "auto_reply_count": self.auto_reply_count,
            "last_auto_reply_text": self.last_auto_reply_text,
            "sent_bodies": list(self.sent_bodies),
            "ended": self.ended,
            "trigger_id": self.trigger_id,
            "last_tool_result": self.last_tool_result,
        }

    @classmethod
    def from_dict(cls, data: dict):
        state = cls(data.get("conversation_id", ""), data.get("merchant_id", ""))
        state.turns = data.get("turns", [])
        state.auto_reply_count = data.get("auto_reply_count", 0)
        state.last_auto_reply_text = data.get("last_auto_reply_text", "")
        state.sent_bodies = set(data.get("sent_bodies", []))
        state.ended = data.get("ended", False)
        state.trigger_id = data.get("trigger_id")
        state.last_tool_result = data.get("last_tool_result")
        return state


class ConversationManager:
    """
    Manages all active conversations.
    Handles reply processing with auto-reply detection, intent transitions, etc.
    """

    def __init__(self, store: ContextStore, composer: Composer):
        self.store = store
        self.composer = composer
        self._conversations: dict[str, ConversationState] = {}

    def get_or_create(self, conversation_id: str, merchant_id: str) -> ConversationState:
        """Get or create a conversation state."""
        if conversation_id not in self._conversations:
            saved = self.store.get_conversation(conversation_id)
            if saved:
                self._conversations[conversation_id] = ConversationState.from_dict(saved)
            else:
                self._conversations[conversation_id] = ConversationState(
                    conversation_id, merchant_id
                )
        return self._conversations[conversation_id]

    def _persist_state(self, state: ConversationState):
        self.store.save_conversation(
            conversation_id=state.conversation_id,
            merchant_id=state.merchant_id,
            trigger_id=state.trigger_id or "",
            state=state.to_dict(),
        )

    def record_outbound(self, conversation_id: str, merchant_id: str, body: str, trigger_id: str = ""):
        """Record an outbound message sent by the bot."""
        state = self.get_or_create(conversation_id, merchant_id)
        state.add_turn("vera", body)
        state.sent_bodies.add(body.strip().lower())
        if trigger_id:
            state.trigger_id = trigger_id
        self._persist_state(state)

    def handle_reply(
        self,
        conversation_id: str,
        merchant_id: str,
        message: str,
        turn_number: int,
    ) -> dict:
        """
        Process a merchant's reply and decide the bot's next move.
        
        Returns: {action, body?, cta?, wait_seconds?, rationale}
        """
        state = self.get_or_create(conversation_id, merchant_id)
        state.add_turn("merchant", message)

        # ─── Check if conversation is already ended ───────────────────────
        if state.ended:
            self._persist_state(state)
            return {
                "action": "end",
                "rationale": "Conversation was already ended.",
            }

        msg_lower = message.strip().lower()

        # ─── 1. Auto-Reply Detection ─────────────────────────────────────
        if self._is_auto_reply(message):
            state.auto_reply_count += 1
            state.last_auto_reply_text = msg_lower

            if state.auto_reply_count >= 3:
                state.ended = True
                self.store.suppress_conversation(conversation_id)
                self._persist_state(state)
                return {
                    "action": "end",
                    "rationale": (
                        f"Auto-reply detected {state.auto_reply_count}x in a row. "
                        "No real engagement signal; closing conversation."
                    ),
                }
            elif state.auto_reply_count == 2:
                self._persist_state(state)
                return {
                    "action": "wait",
                    "wait_seconds": 86400,
                    "rationale": (
                        "Same auto-reply twice; owner likely not at phone. "
                        "Waiting 24 hours before retry."
                    ),
                }
            else:
                # First auto-reply: try one more time with explicit prompt
                body = (
                    "Looks like an auto-reply. When the owner sees this, "
                    "just reply 'Yes' and I'll take it from there."
                )
                state.add_turn("vera", body)
                state.sent_bodies.add(body.strip().lower())
                self._persist_state(state)
                return {
                    "action": "send",
                    "body": body,
                    "cta": "binary_yes_no",
                    "rationale": (
                        "Detected auto-reply (canned phrasing). "
                        "One explicit prompt for the owner to see."
                    ),
                }

        # Reset auto-reply count on real message
        state.auto_reply_count = 0

        # ─── 2. Hostile / Not Interested ──────────────────────────────────
        if self._is_hostile(message):
            state.ended = True
            self.store.suppress_conversation(conversation_id)
            self._persist_state(state)
            return {
                "action": "end",
                "rationale": (
                    "Merchant expressed disinterest/hostility. "
                    "Closing conversation gracefully. "
                    "Suppressing future messages for this conversation."
                ),
            }

        # ─── 3. Intent Transition (commitment detected) ───────────────────
        if self._is_commitment(message):
            # Use LLM for action-mode response, but guide it
            return self._compose_action_response(state, message)

        # ─── 4. Regular engagement — use LLM ─────────────────────────────
        return self._compose_llm_reply(state, message)

    # ─── Detection Methods ────────────────────────────────────────────────

    def _is_auto_reply(self, message: str) -> bool:
        """Detect canned WhatsApp Business auto-replies."""
        msg_lower = message.strip().lower()
        # Check against known auto-reply patterns
        for pattern in AUTO_REPLY_PATTERNS:
            if pattern in msg_lower:
                return True
        return False

    def _is_hostile(self, message: str) -> bool:
        """Detect hostile or opt-out messages."""
        msg_lower = message.strip().lower()
        for pattern in HOSTILE_PATTERNS:
            if re.search(pattern, msg_lower):
                return True
        return False

    def _is_commitment(self, message: str) -> bool:
        """Detect intent commitment (merchant saying 'yes, let's do it')."""
        msg_lower = message.strip().lower()
        for pattern in COMMITMENT_PATTERNS:
            if re.search(pattern, msg_lower):
                return True
        return False

    # ─── LLM-Powered Reply Composition ────────────────────────────────────

    def _compose_llm_reply(self, state: ConversationState, message: str) -> dict:
        """Use the LLM to compose a contextual reply."""
        merchant = self.store.get("merchant", state.merchant_id) or {}
        category_slug = merchant.get("category_slug", "")
        category = self.store.get("category", category_slug) or {}

        # Get trigger context if available
        trigger = None
        if state.trigger_id:
            trigger = self.store.get("trigger", state.trigger_id)

        result = self.composer.compose_reply(
            conversation_history=state.get_history(),
            merchant_message=message,
            merchant=merchant,
            category=category,
            trigger=trigger,
        )

        # Record if we're sending
        if result.get("action") == "send" and result.get("body"):
            body = result["body"]
            # Anti-repetition check
            if body.strip().lower() in state.sent_bodies:
                result["body"] = result["body"] + " Let me know how you'd like to proceed."
            state.add_turn("vera", result["body"])
            state.sent_bodies.add(result["body"].strip().lower())

        if result.get("action") == "end":
            state.ended = True

        self._persist_state(state)
        return result

    def _compose_action_response(self, state: ConversationState, message: str) -> dict:
        """Compose an action-mode response when the merchant commits."""
        merchant = self.store.get("merchant", state.merchant_id) or {}
        category_slug = merchant.get("category_slug", "")
        category = self.store.get("category", category_slug) or {}
        identity = merchant.get("identity", {})
        owner = identity.get("owner_first_name", "there")
        trigger = self.store.get("trigger", state.trigger_id) if state.trigger_id else None
        tool_name, tool_input = choose_tool_for_trigger(trigger, merchant)
        tool_result = execute_tool(tool_name, tool_input)
        saved_tool = self.store.record_tool_action(
            conversation_id=state.conversation_id,
            merchant_id=state.merchant_id,
            tool_name=tool_name,
            tool_input=tool_input,
            result=tool_result,
        )
        tool_result.update(saved_tool)
        state.last_tool_result = tool_result
        body = self._tool_confirmation(owner, tool_result)
        state.add_turn("vera", body)
        state.sent_bodies.add(body.strip().lower())
        self._persist_state(state)

        return {
            "action": "send",
            "body": body,
            "cta": "binary_yes_no",
            "tool_result": tool_result,
            "rationale": (
                "Merchant explicitly committed; executed a safe mock tool and stored the result."
            ),
        }

    def _tool_confirmation(self, owner: str, tool_result: dict) -> str:
        """Natural confirmation after a safe mock tool executes."""
        message = tool_result.get("message", "Action completed.")
        next_step = tool_result.get("next_step", "Want me to prepare the next step?")
        tool = tool_result.get("tool", "")

        if tool == "run_campaign":
            return f"Done, {owner}. {message} {next_step}"
        if tool == "update_google_business_profile":
            return f"Done, {owner}. {message} {next_step}"
        if tool == "send_customer_message":
            return f"Done, {owner}. {message} {next_step}"
        if tool == "draft_google_post":
            return f"Done, {owner}. {message} {next_step}"
        return f"Done, {owner}. {message} {next_step}"
