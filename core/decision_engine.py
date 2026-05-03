"""Scoring-based decision engine for proactive engagement."""

from datetime import datetime

from config import MAX_ACTIONS_PER_TICK
from core.context_store import ContextStore


class DecisionEngine:
    """Choose the best trigger actions using simple business scoring."""

    CATEGORY_PRIORITY = {
        "pharmacies": 8,
        "dentists": 7,
        "restaurants": 6,
        "gyms": 5,
        "salons": 5,
    }

    TRIGGER_PRIORITY = {
        "supply_alert": 22,
        "perf_dip": 18,
        "renewal_due": 16,
        "gbp_unverified": 14,
        "review_theme_emerged": 13,
        "competitor_opened": 12,
        "active_planning_intent": 12,
        "recall_due": 11,
        "chronic_refill_due": 11,
        "festival_upcoming": 8,
        "perf_spike": 8,
        "curious_ask_due": 4,
    }

    def __init__(self, store: ContextStore):
        self.store = store

    def decide(self, available_trigger_ids: list[str], now: str) -> list[dict]:
        candidates = []

        for trigger_id in available_trigger_ids:
            bundle = self._resolve_bundle(trigger_id, now)
            if not bundle:
                continue

            merchant_id = bundle["merchant_id"]
            kind = bundle["trigger"].get("kind", "")
            if self.store.is_trigger_kind_in_cooldown(merchant_id, kind, hours=48):
                continue

            score, score_parts = self._score(bundle, now)
            bundle["score"] = score
            bundle["score_parts"] = score_parts
            bundle["memory"] = {
                "recent_tool_actions": self.store.get_recent_tool_actions(merchant_id, limit=3),
                "recent_conversations": self.store.get_recent_conversations_for_merchant(merchant_id, limit=3),
            }
            candidates.append(bundle)

        candidates.sort(key=lambda c: c["score"], reverse=True)

        selected = []
        merchant_counts: dict[str, int] = {}
        for candidate in candidates:
            merchant_id = candidate["merchant_id"]
            count = merchant_counts.get(merchant_id, 0)

            # Usually max 1 per merchant. Allow a second only for very high scores.
            if count >= 1 and candidate["score"] < 90:
                continue
            if count >= 2:
                continue

            selected.append(candidate)
            merchant_counts[merchant_id] = count + 1
            if len(selected) >= MAX_ACTIONS_PER_TICK:
                break

        return selected

    def _resolve_bundle(self, trigger_id: str, now: str) -> dict | None:
        trigger = self.store.get("trigger", trigger_id)
        if not trigger:
            return None

        suppression_key = trigger.get("suppression_key", "")
        if suppression_key and self.store.is_trigger_fired(suppression_key):
            return None
        if self._is_expired(trigger, now):
            return None

        merchant_id = trigger.get("merchant_id")
        if not merchant_id:
            return None

        merchant = self.store.get("merchant", merchant_id)
        if not merchant:
            return None

        category = self.store.get("category", merchant.get("category_slug", ""))
        if not category:
            return None

        customer_id = trigger.get("customer_id")
        customer = self.store.get("customer", customer_id) if customer_id else None

        return {
            "trigger_id": trigger_id,
            "trigger": trigger,
            "merchant_id": merchant_id,
            "merchant": merchant,
            "category": category,
            "customer": customer,
            "customer_id": customer_id,
            "suppression_key": suppression_key,
        }

    def _score(self, bundle: dict, now: str) -> tuple[float, dict]:
        trigger = bundle["trigger"]
        merchant = bundle["merchant"]
        category = bundle["category"]

        urgency = float(trigger.get("urgency", 1)) * 16
        importance = self._merchant_importance(merchant)
        recency = self._recency_score(trigger, now)
        category_priority = self.CATEGORY_PRIORITY.get(category.get("slug"), 4)
        trigger_priority = self.TRIGGER_PRIORITY.get(trigger.get("kind", ""), 6)
        engagement_bonus = self._engagement_bonus(merchant)
        business_fit_bonus = self._business_fit_bonus(trigger, merchant)

        total = urgency + importance + recency + category_priority + trigger_priority + engagement_bonus + business_fit_bonus
        parts = {
            "urgency": round(urgency, 2),
            "merchant_importance": round(importance, 2),
            "recency": round(recency, 2),
            "category_priority": category_priority,
            "trigger_priority": trigger_priority,
            "engagement_bonus": engagement_bonus,
            "business_fit_bonus": business_fit_bonus,
        }
        return total, parts

    def _merchant_importance(self, merchant: dict) -> float:
        perf = merchant.get("performance", {})
        customer_agg = merchant.get("customer_aggregate", {})
        views = perf.get("views") or 0
        calls = perf.get("calls") or 0
        leads = perf.get("leads") or 0
        lapsed = customer_agg.get("lapsed_180d_plus") or customer_agg.get("lapsed_90d_plus") or 0

        score = min(views / 250, 18) + min(calls / 4, 14) + min(leads / 3, 10) + min(lapsed / 20, 8)
        if merchant.get("subscription", {}).get("status") == "active":
            score += 5
        return score

    def _recency_score(self, trigger: dict, now: str) -> float:
        expires_at = trigger.get("expires_at")
        payload = trigger.get("payload", {})
        if payload.get("days_until") is not None:
            days = max(float(payload["days_until"]), 0)
            return max(2, 18 - min(days, 18))
        if not expires_at:
            return 8
        try:
            exp_dt = self._parse_datetime(expires_at)
            now_dt = self._parse_datetime(now)
            hours_left = (exp_dt - now_dt).total_seconds() / 3600
            if hours_left <= 24:
                return 18
            if hours_left <= 72:
                return 14
            if hours_left <= 168:
                return 10
            return 5
        except (TypeError, ValueError):
            return 8

    def _engagement_bonus(self, merchant: dict) -> int:
        signals = merchant.get("signals", [])
        if "engaged_in_last_48h" in signals:
            return 8
        if any("dormant" in str(signal) for signal in signals):
            return -4
        return 0

    def _business_fit_bonus(self, trigger: dict, merchant: dict) -> int:
        kind = trigger.get("kind", "")
        signals = merchant.get("signals", [])
        if kind == "perf_dip" and any("perf_dip" in str(signal) or "ctr_below" in str(signal) for signal in signals):
            return 10
        if kind == "festival_upcoming" and merchant.get("subscription", {}).get("status") == "active":
            return 6
        if kind == "renewal_due" and merchant.get("subscription", {}).get("days_remaining", 999) <= 14:
            return 8
        if kind == "gbp_unverified" and not merchant.get("identity", {}).get("verified", True):
            return 8
        return 0

    def _is_expired(self, trigger: dict, now: str) -> bool:
        expires_at = trigger.get("expires_at")
        if not expires_at:
            return False
        try:
            return self._parse_datetime(now) > self._parse_datetime(expires_at)
        except (ValueError, TypeError):
            return False

    def _parse_datetime(self, value: str) -> datetime:
        clean = value.replace("+05:30", "").replace("+00:00", "").rstrip("Z")
        return datetime.fromisoformat(clean)
