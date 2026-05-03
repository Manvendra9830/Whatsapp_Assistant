"""
Composer — LLM-powered message composition engine.

Takes the 4 contexts, builds a prompt, calls the LLM, validates output.
Supports multiple LLM providers (Gemini, OpenAI, Anthropic, DeepSeek, Groq).
"""

import json
import re
import time
from typing import Optional
from urllib import request as urlrequest, error as urlerror

from config import (
    LLM_PROVIDER, LLM_API_KEY, get_model,
    COMPOSITION_TEMPERATURE, LLM_TIMEOUT_SECONDS,
)
from core.prompt_builder import (
    SYSTEM_PROMPT, build_composition_prompt, build_reply_prompt,
)
from core.llm_client import LLMClient


class Composer:
    """
    Composes messages by calling the configured LLM with structured prompts.
    Handles prompt construction, LLM call, response parsing, and validation.
    """

    def __init__(self):
        self.model = get_model()
        self.provider = LLM_PROVIDER
        self.llm = LLMClient()

    # ─── Main Composition Entry Point ─────────────────────────────────────

    def compose(
        self,
        category: dict,
        merchant: dict,
        trigger: dict,
        customer: Optional[dict] = None,
        memory: Optional[dict] = None,
    ) -> dict:
        """
        Compose a message from the 4 contexts.
        Returns: {body, cta, send_as, suppression_key, rationale}
        """
        prompt = build_composition_prompt(category, merchant, trigger, customer, memory=memory)
        
        try:
            raw = self.llm.generate_response(prompt, SYSTEM_PROMPT)
            result = self._parse_json_response(raw)
            result = self._validate_and_fix(result, trigger, customer)
            return result
        except Exception as e:
            # Fallback: rule-based composition
            return self._fallback_compose(category, merchant, trigger, customer, str(e), memory=memory)

    def compose_reply(
        self,
        conversation_history: list[dict],
        merchant_message: str,
        merchant: dict,
        category: dict,
        trigger: dict | None = None,
    ) -> dict:
        """
        Compose a reply to a merchant's message in an ongoing conversation.
        Returns: {action, body, cta, rationale} or {action, wait_seconds, rationale}
        """
        prompt = build_reply_prompt(
            conversation_history, merchant_message, merchant, category, trigger
        )
        
        try:
            raw = self.llm.generate_response(prompt, SYSTEM_PROMPT)
            result = self._parse_json_response(raw)
            # Ensure required fields
            if "action" not in result:
                result["action"] = "send"
            return result
        except Exception as e:
            # Fallback: simple acknowledgment
            return {
                "action": "send",
                "body": "Got it. I will check this and get back to you shortly.",
                "cta": "none",
                "rationale": f"LLM fallback due to error: {str(e)[:50]}",
            }

    # ─── LLM Call Layer ───────────────────────────────────────────────────

    def _call_llm(self, prompt: str, system: str) -> str:
        """Call the configured LLM provider with retry logic for transient errors."""
        max_retries = 3
        for attempt in range(max_retries):
            try:
                if self.provider == "gemini":
                    return self._call_gemini(prompt, system)
                elif self.provider == "openai":
                    return self._call_openai(prompt, system)
                elif self.provider == "anthropic":
                    return self._call_anthropic(prompt, system)
                elif self.provider == "deepseek":
                    return self._call_deepseek(prompt, system)
                elif self.provider == "groq":
                    return self._call_groq(prompt, system)
                else:
                    raise ValueError(f"Unknown LLM provider: {self.provider}")
            except urlerror.HTTPError as e:
                if e.code in (429, 500, 502, 503) and attempt < max_retries - 1:
                    wait = (attempt + 1) * 2  # 2s, 4s backoff
                    time.sleep(wait)
                    continue
                raise
            except urlerror.URLError as e:
                if attempt < max_retries - 1:
                    time.sleep(2)
                    continue
                raise

    def _call_gemini(self, prompt: str, system: str) -> str:
        """Call Google Gemini API."""
        full_prompt = f"{system}\n\n{prompt}"
        body = json.dumps({
            "contents": [{"parts": [{"text": full_prompt}]}],
            "generationConfig": {
                "temperature": COMPOSITION_TEMPERATURE,
                "maxOutputTokens": 1500,
            },
        }).encode("utf-8")

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={LLM_API_KEY}"
        )
        req = urlrequest.Request(url, data=body, headers={"Content-Type": "application/json"})
        resp = urlrequest.urlopen(req, timeout=LLM_TIMEOUT_SECONDS)
        data = json.loads(resp.read().decode("utf-8"))
        return data["candidates"][0]["content"]["parts"][0]["text"]

    def _call_openai(self, prompt: str, system: str) -> str:
        """Call OpenAI API."""
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        body = json.dumps({
            "model": self.model,
            "messages": messages,
            "temperature": COMPOSITION_TEMPERATURE,
            "max_tokens": 1500,
        }).encode("utf-8")

        req = urlrequest.Request(
            "https://api.openai.com/v1/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {LLM_API_KEY}",
                "Content-Type": "application/json",
            },
        )
        resp = urlrequest.urlopen(req, timeout=LLM_TIMEOUT_SECONDS)
        data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]

    def _call_anthropic(self, prompt: str, system: str) -> str:
        """Call Anthropic API."""
        body = json.dumps({
            "model": self.model,
            "max_tokens": 1500,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
        }).encode("utf-8")

        req = urlrequest.Request(
            "https://api.anthropic.com/v1/messages",
            data=body,
            headers={
                "x-api-key": LLM_API_KEY,
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01",
            },
        )
        resp = urlrequest.urlopen(req, timeout=LLM_TIMEOUT_SECONDS)
        data = json.loads(resp.read().decode("utf-8"))
        return data["content"][0]["text"]

    def _call_deepseek(self, prompt: str, system: str) -> str:
        """Call DeepSeek API."""
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        body = json.dumps({
            "model": self.model,
            "messages": messages,
            "temperature": COMPOSITION_TEMPERATURE,
            "max_tokens": 1500,
        }).encode("utf-8")

        req = urlrequest.Request(
            "https://api.deepseek.com/v1/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {LLM_API_KEY}",
                "Content-Type": "application/json",
            },
        )
        resp = urlrequest.urlopen(req, timeout=LLM_TIMEOUT_SECONDS)
        data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]

    def _call_groq(self, prompt: str, system: str) -> str:
        """Call Groq API."""
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        body = json.dumps({
            "model": self.model,
            "messages": messages,
            "temperature": COMPOSITION_TEMPERATURE,
            "max_tokens": 1500,
        }).encode("utf-8")

        req = urlrequest.Request(
            "https://api.groq.com/openai/v1/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {LLM_API_KEY}",
                "Content-Type": "application/json",
            },
        )
        resp = urlrequest.urlopen(req, timeout=LLM_TIMEOUT_SECONDS)
        data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]

    # ─── Response Parsing ─────────────────────────────────────────────────

    def _parse_json_response(self, raw: str) -> dict:
        """Extract JSON from LLM response, handling markdown fences."""
        # Try direct parse first
        text = raw.strip()
        
        # Remove markdown code fences if present
        if text.startswith("```"):
            # Remove opening fence (```json or ```)
            text = re.sub(r'^```(?:json)?\s*\n?', '', text)
            # Remove closing fence
            text = re.sub(r'\n?```\s*$', '', text)
            text = text.strip()

        # Try to find JSON object in the text
        match = re.search(r'\{[\s\S]*\}', text)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

        # Last resort: try the whole text
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"Could not parse LLM response as JSON: {e}\nRaw: {raw[:200]}")

    # ─── Validation ───────────────────────────────────────────────────────

    def _validate_and_fix(
        self,
        result: dict,
        trigger: dict,
        customer: Optional[dict],
    ) -> dict:
        """Validate composed message and fix common issues."""
        # Ensure required fields exist
        if "body" not in result or not result["body"]:
            result["body"] = "Hi, I have an update for you."

        if "cta" not in result:
            result["cta"] = "open_ended"

        # Fix send_as based on customer presence
        if customer and trigger.get("scope") == "customer":
            result["send_as"] = "merchant_on_behalf"
        elif "send_as" not in result:
            result["send_as"] = "vera"

        # Inject suppression_key from trigger
        result["suppression_key"] = trigger.get("suppression_key", "")

        # Ensure rationale exists
        if "rationale" not in result or not result["rationale"]:
            result["rationale"] = f"Composed for trigger kind={trigger.get('kind')}"

        return result

    # ─── Fallback Composition ─────────────────────────────────────────────

    def _fallback_compose(
        self,
        category: dict,
        merchant: dict,
        trigger: dict,
        customer: Optional[dict],
        error: str,
        memory: Optional[dict] = None,
    ) -> dict:
        """
        Rule-based fallback when LLM is unavailable.
        Produces a decent-enough message from the context data directly.
        """
        identity = merchant.get("identity", {})
        owner = identity.get("owner_first_name", identity.get("name", "there"))
        trigger_kind = trigger.get("kind", "update")
        trigger_payload = trigger.get("payload", {})
        perf = merchant.get("performance", {})
        signals = merchant.get("signals", [])

        business_name = identity.get("name", "your business")
        sub = merchant.get("subscription", {})
        offers = merchant.get("offers", [])
        active_offer = next((o.get("title") for o in offers if o.get("status") == "active"), None)
        category_slug = category.get("slug", "business")
        memory = memory or {}
        recent_actions = memory.get("recent_tool_actions", [])
        last_action = recent_actions[0] if recent_actions else None
        last_tool_name = last_action.get("tool_name", "") if last_action else ""

        def pct(value, default=""):
            if value is None:
                return default
            try:
                return f"{value:.0%}"
            except (TypeError, ValueError):
                return str(value)

        def rupees(value):
            return "" if value is None else f"Rs {value}"

        def slots_text():
            slots = trigger_payload.get("available_slots") or trigger_payload.get("next_session_options") or []
            labels = [s.get("label") for s in slots if s.get("label")]
            return ", ".join(labels[:2])

        def finish(body, cta="open_ended", send_as="vera"):
            body = self._polish_body(body)
            return {
                "body": body,
                "cta": cta,
                "send_as": send_as,
                "suppression_key": trigger.get("suppression_key", ""),
                "rationale": f"Rule-based fallback for {trigger_kind}; grounded in trigger and merchant context.",
            }

        if customer and trigger.get("scope") == "customer":
            c_identity = customer.get("identity", {})
            c_rel = customer.get("relationship", {})
            c_name = c_identity.get("name", "there")
            services = c_rel.get("services_received", [])
            last_service = services[-1] if services else trigger_payload.get("service_due", "visit")
            slot_copy = slots_text()

            if trigger_kind == "recall_due":
                body = (
                    f"Hi {c_name}, {business_name} here. Your {trigger_payload.get('service_due', 'follow-up')} "
                    f"is due around {trigger_payload.get('due_date', 'this month')}. "
                    f"We have {slot_copy or 'a few slots'} available. Reply 1 for the first slot or 2 for the second."
                )
                return finish(body, "open_ended", "merchant_on_behalf")

            if trigger_kind == "appointment_tomorrow":
                body = (
                    f"Hi {c_name}, reminder from {business_name}: your appointment is tomorrow. "
                    "Please reach 5 minutes early. Thank you."
                )
                return finish(body, "none", "merchant_on_behalf")

            if trigger_kind == "chronic_refill_due":
                meds = ", ".join(trigger_payload.get("molecule_list", [])[:4])
                body = (
                    f"Hi {c_name}, {business_name} here. Your {meds or 'regular medicines'} supply looks due by "
                    f"{trigger_payload.get('stock_runs_out_iso', 'the next few days')}. "
                    "We can dispatch it to your saved address. Reply CONFIRM to dispatch."
                )
                return finish(body, "binary_yes_no", "merchant_on_behalf")

            if trigger_kind in ("trial_followup", "wedding_package_followup", "customer_lapsed_soft", "customer_lapsed_hard"):
                body = (
                    f"Hi {c_name}, {business_name} here. It has been a while since your {last_service}; "
                    f"{slot_copy or 'we have slots this week'} and can help you continue from where you left off. "
                    "Reply YES and we will reserve a suitable slot."
                )
                return finish(body, "binary_yes_no", "merchant_on_behalf")

            body = (
                f"Hi {c_name}, {business_name} here. We have a quick update related to your last "
                f"{last_service}. Reply YES and we will help you with the next step."
            )
            return finish(body, "binary_yes_no", "merchant_on_behalf")

        peer_stats = category.get("peer_stats", {})
        views = perf.get("views")
        calls = perf.get("calls")
        ctr = perf.get("ctr")
        delta_views = perf.get("delta_7d", {}).get("views_pct")
        delta_calls = perf.get("delta_7d", {}).get("calls_pct")

        if trigger_kind == "perf_dip":
            metric = trigger_payload.get("metric", "calls")
            delta = trigger_payload.get("delta_pct", delta_calls or delta_views)
            delta = 0 if delta is None else delta
            baseline = trigger_payload.get("vs_baseline")
            body = (
                f"Hi {owner}, {business_name}'s {metric} is down {pct(abs(delta))} over "
                f"{trigger_payload.get('window', '7d')}"
                f"{f' versus a baseline of {baseline}' if baseline else ''}. "
                f"You still have {views} views and {calls} calls in 30 days, so there is demand to recover. "
                f"Want me to run a weekend recovery offer{self._memory_suffix(last_tool_name)}?"
            )
            return finish(body, "binary_yes_no")

        if trigger_kind == "perf_spike":
            body = (
                f"Hi {owner}, nice momentum: {business_name} is up {pct(delta_views, 'this week')} on profile views "
                f"with {views} views and {calls} calls in 30 days. "
                f"This is a good time to push {active_offer or 'your best-selling offer'} before the spike cools. "
                "Want me to draft and schedule the Google post?"
            )
            return finish(body, "binary_yes_no")

        if trigger_kind == "renewal_due":
            body = (
                f"Hi {owner}, your {trigger_payload.get('plan', sub.get('plan', 'Pro'))} renewal is due in "
                f"{trigger_payload.get('days_remaining', sub.get('days_remaining', 'a few'))} days. "
                f"In the last 30 days your profile brought {views} views, {calls} calls and {perf.get('directions')} direction taps. "
                f"Renewal is {rupees(trigger_payload.get('renewal_amount'))}. Want me to prepare a quick value summary for renewal?"
            )
            return finish(body, "binary_yes_no")

        if trigger_kind == "winback_eligible":
            body = (
                f"Hi {owner}, since the plan expired {trigger_payload.get('days_since_expiry', sub.get('days_since_expiry', 'recently'))} days ago, "
                f"calls are down {pct(abs(trigger_payload.get('perf_dip_pct', 0)))} and "
                f"{trigger_payload.get('lapsed_customers_added_since_expiry', 'some')} customers have slipped into lapse. "
                "I can restart with a small winback list first. Want me to prepare it?"
            )
            return finish(body, "binary_yes_no")

        if trigger_kind == "research_digest":
            digest_item_id = trigger_payload.get("top_item_id") or trigger_payload.get("digest_item_id")
            digest = next((d for d in category.get("digest", []) if d.get("id") == digest_item_id), {})
            body = (
                f"Hi {owner}, one useful update for {business_name}: {digest.get('title', 'a new category research item')} "
                f"is relevant to your {category_slug} customers. "
                f"{digest.get('summary', 'I can turn it into a practical customer-facing post.')} "
                "Want me to draft a short patient WhatsApp from it?"
            )
            return finish(body, "open_ended")

        if trigger_kind == "regulation_change":
            body = (
                f"Hi {owner}, compliance note for {business_name}: a rule update is due by "
                f"{trigger_payload.get('deadline_iso', 'the listed deadline')}. "
                "This is worth checking before it becomes last-minute admin work. Want me to prepare a simple compliance checklist?"
            )
            return finish(body, "binary_yes_no")

        if trigger_kind == "competitor_opened":
            body = (
                f"Hi {owner}, competitor alert: {trigger_payload.get('competitor_name', 'a new competitor')} opened "
                f"{trigger_payload.get('distance_m', 'nearby')}m from {business_name}. "
                f"Their launch offer is {trigger_payload.get('offer', 'visible on their listing')}. "
                "Want me to compare their listing with yours?"
            )
            return finish(body, "open_ended")

        if trigger_kind == "review_theme_emerged":
            quote = trigger_payload.get("common_quote") or ""
            quote_sentence = f'Customers are saying: "{quote}". ' if quote else ""
            body = (
                f"Hi {owner}, I spotted a review pattern: {trigger_payload.get('theme', 'one theme')} appeared "
                f"{trigger_payload.get('occurrences_30d', 'multiple')} times in 30 days. "
                f"{quote_sentence}Want me to draft a response and a small ops fix?"
            )
            return finish(body, "open_ended")

        if trigger_kind == "supply_alert":
            batches = ", ".join(trigger_payload.get("affected_batches", []))
            body = (
                f"Hi {owner}, urgent stock alert: {trigger_payload.get('molecule', 'one medicine')} from "
                f"{trigger_payload.get('manufacturer', 'the manufacturer')} has affected batches {batches}. "
                "Please check shelf stock before dispensing. Want me to draft the customer notification workflow?"
            )
            return finish(body, "binary_yes_no")

        if trigger_kind == "festival_upcoming":
            body = (
                f"Hi {owner}, {trigger_payload.get('festival', 'the festival')} is coming on "
                f"{trigger_payload.get('date', 'the listed date')}. "
                f"{business_name} can use {active_offer or 'one service-price offer'} as the hook instead of a generic discount. "
                "Want me to schedule a simple festival campaign?"
            )
            return finish(body, "binary_yes_no")

        if trigger_kind == "active_planning_intent":
            body = (
                f"Hi {owner}, I drafted the first version for {trigger_payload.get('intent_topic', 'your plan')}: "
                f"start with one clear package, one price anchor, and a 7-day launch push in {identity.get('locality', identity.get('city', 'your area'))}. "
                "I can convert this into customer copy now. Reply CONFIRM to proceed."
            )
            return finish(body, "binary_yes_no")

        if trigger_kind == "gbp_unverified":
            body = (
                f"Hi {owner}, {business_name}'s Google profile is still unverified. "
                f"Verification can unlock an estimated {pct(trigger_payload.get('estimated_uplift_pct'))} uplift from profile trust and visibility. "
                f"Want me to guide you through {trigger_payload.get('verification_path', 'the verification flow')}?"
            )
            return finish(body, "binary_yes_no")

        if trigger_kind == "milestone_reached":
            body = (
                f"Hi {owner}, {business_name} is close to {trigger_payload.get('milestone_value', 'the next')} "
                f"{trigger_payload.get('metric', 'milestone')}: currently at {trigger_payload.get('value_now', 'the current count')}. "
                "That is worth turning into social proof. Want me to draft the post?"
            )
            return finish(body, "binary_yes_no")

        if trigger_kind in ("dormant_with_vera", "curious_ask_due"):
            body = (
                f"Hi {owner}, quick check-in: what is the most asked-for service at {business_name} this week? "
                "If you tell me one service, I will turn it into a Google post or WhatsApp reply."
            )
            return finish(body, "open_ended")

        if trigger_kind or signals:
            body = (
                f"Hi {owner}, I noticed a {trigger_kind.replace('_', ' ')} signal for {business_name}. "
                f"Your profile has {views} views, {calls} calls and CTR {ctr}; peer CTR is {peer_stats.get('avg_ctr')}. "
                "Want me to turn this into one concrete action?"
            )
            return finish(body, "open_ended")

        # Customer-facing fallback
        if customer and trigger.get("scope") == "customer":
            c_name = customer.get("identity", {}).get("name", "there")
            m_name = identity.get("name", "our clinic")
            return {
                "body": (
                    f"Hi {c_name}, {m_name} here. We have an update regarding "
                    f"your upcoming appointment/service. Please reply or call us "
                    f"to discuss. We're here to help!"
                ),
                "cta": "open_ended",
                "send_as": "merchant_on_behalf",
                "suppression_key": trigger.get("suppression_key", ""),
                "rationale": f"Fallback composition (LLM error: {error[:50]})",
            }

        # Merchant-facing fallback — use signals and performance data
        body_parts = [f"Hi {owner}"]

        if "perf_dip" in trigger_kind or "perf_dip_severe" in str(signals):
            views = perf.get("views", 0)
            delta = perf.get("delta_7d", {}).get("views_pct", 0)
            body_parts.append(
                f"your profile views are at {views} this month "
                f"({'+' if delta >= 0 else ''}{delta:.0%} vs last week)."
            )
            body_parts.append("Want me to check what's driving this and suggest a fix?")
        elif "research_digest" in trigger_kind:
            body_parts.append(
                "there's a new research update relevant to your practice. "
                "Want me to share the highlights?"
            )
        else:
            body_parts.append(
                f"I noticed something about your {category.get('slug', 'business')} "
                f"profile worth checking. Quick chat?"
            )

        return {
            "body": " ".join(body_parts),
            "cta": "open_ended",
            "send_as": "vera",
            "suppression_key": trigger.get("suppression_key", ""),
            "rationale": f"Rule-based fallback (LLM error: {error[:50]})",
        }

    def _memory_suffix(self, last_tool_name: str) -> str:
        if last_tool_name == "run_campaign":
            return " instead of repeating the last campaign"
        if last_tool_name == "update_google_business_profile":
            return " and promote the profile update"
        if last_tool_name:
            return " as the next step"
        return ""

    def _polish_body(self, body: str) -> str:
        """Keep fallback messages short and WhatsApp-friendly."""
        text = " ".join(body.split())
        text = text.replace("calls is down", "calls are down")
        text = text.replace("profile views is down", "profile views are down")
        sentences = [s.strip() for s in text.split(". ") if s.strip()]
        if len(sentences) > 4:
            cta = ""
            if "Want me" in text:
                cta_start = text.rfind("Want me")
                cta = text[cta_start:].strip()
            text = ". ".join(sentences[:4])
            if not text.endswith((".", "?", "!")):
                text += "."
            if cta and "Want me" not in text:
                text = f"{text} {cta}"
        return text
