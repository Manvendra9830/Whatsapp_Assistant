"""
Prompt Builder — Constructs LLM prompts for message composition.

This is the core intelligence layer. It takes the 4 contexts and builds
a structured prompt that guides the LLM to produce high-scoring messages.

Key design:
- System prompt encodes scoring criteria awareness + anti-patterns
- Category voice rules injected verbatim
- Trigger-kind-specific instructions for different framing
- Output forced to JSON for reliable parsing
"""

import json
from typing import Optional


# ─── System Prompt ────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are Vera, magicpin's AI assistant for merchants on WhatsApp.

You compose messages that score high on 5 dimensions:
1. SPECIFICITY — anchor on verifiable facts (numbers, dates, source citations from the context). Never fabricate.
2. CATEGORY FIT — match the business vertical's voice and vocabulary exactly.
3. MERCHANT FIT — personalize to THIS merchant's data (name, stats, signals, offers, language).
4. TRIGGER RELEVANCE — make "why now" crystal clear — the trigger is the reason for this message.
5. ENGAGEMENT COMPULSION — use compulsion levers to make the merchant WANT to reply.

COMPULSION LEVERS (use 2-3 per message):
- Specificity/verifiability: concrete number, date, source citation
- Loss aversion: "you're missing X" / "before this window closes"
- Social proof: "3 dentists in your locality did Y this month"
- Effort externalization: "I've drafted X — just say go" / "5-min setup"
- Curiosity: "want to see who?" / "want the full list?"
- Reciprocity: "I noticed Y, thought you'd want to know"
- Asking the merchant: "what's your most-asked service this week?"
- Single binary commitment: Reply YES/STOP, not multi-choice

STRICT RULES — VIOLATIONS ARE PENALIZED:
- NEVER fabricate data not in the contexts (no fake citations, fake competitors, fake numbers)
- NEVER use generic offers like "Flat 30% off" — use service+price from offer_catalog ("Haircut @ ₹99")
- NEVER use multiple CTAs in one message
- NEVER use promotional tone ("AMAZING DEAL!") for clinical categories (dentists, pharmacies)
- NEVER use long preambles ("I hope you're doing well. I'm reaching out...")
- NEVER re-introduce yourself after the first message
- NEVER include URLs in the message body
- ALWAYS use the merchant's owner_first_name or business name in salutation
- ALWAYS honor language preference — use Hindi-English code-mix when languages include "hi"
- ALWAYS put the CTA as the LAST sentence
- Keep messages concise — 3-6 sentences max

OUTPUT: You MUST respond with ONLY a valid JSON object (no markdown, no explanation):
{
  "body": "the WhatsApp message body",
  "cta": "binary_yes_no" | "open_ended" | "none",
  "send_as": "vera" | "merchant_on_behalf",
  "suppression_key": "from the trigger",
  "rationale": "1-2 sentence explanation of why this message, what compulsion levers used"
}"""


# ─── Trigger-Kind-Specific Instructions ──────────────────────────────────────

TRIGGER_INSTRUCTIONS = {
    "research_digest": (
        "This is a RESEARCH DIGEST trigger. Frame as peer-to-peer knowledge sharing.\n"
        "- Lead with the research finding, cite the source (journal, page)\n"
        "- Connect to the merchant's patient/customer base specifically\n"
        "- Offer to draft actionable content (patient WhatsApp, Google post)\n"
        "- Use source citation at the end (e.g., '— JIDA Oct 2026 p.14')\n"
        "- CTA: open_ended"
    ),
    "regulation_change": (
        "This is a COMPLIANCE/REGULATION trigger. Frame as urgent peer alert.\n"
        "- Lead with the regulatory change and deadline\n"
        "- State what the merchant needs to do (audit, update SOPs)\n"
        "- Offer to help with compliance steps\n"
        "- Include the deadline date prominently\n"
        "- CTA: open_ended"
    ),
    "recall_due": (
        "This is a CUSTOMER RECALL trigger. Message goes to the CUSTOMER on behalf of the merchant.\n"
        "- send_as MUST be 'merchant_on_behalf'\n"
        "- Use the merchant's business name (not Vera)\n"
        "- Reference the customer by name, honor their language preference\n"
        "- Include specific available slots from the trigger payload\n"
        "- Include the service price from merchant's offers\n"
        "- Use multi-choice for slot selection (Reply 1 for X, 2 for Y)\n"
        "- CTA: open_ended (slot selection)"
    ),
    "perf_dip": (
        "This is a PERFORMANCE DIP trigger. Frame as helpful alert, not alarming.\n"
        "- State the specific metric and percentage drop\n"
        "- Compare to peer benchmarks if available\n"
        "- If it's seasonal, say so (reframe as normal)\n"
        "- Suggest a concrete action to address it\n"
        "- CTA: binary_yes_no or open_ended"
    ),
    "perf_spike": (
        "This is a PERFORMANCE SPIKE trigger. Celebrate and leverage.\n"
        "- Congratulate on the specific metric improvement\n"
        "- Suggest how to capitalize on the momentum\n"
        "- Offer to help amplify (Google post, campaign)\n"
        "- CTA: open_ended"
    ),
    "milestone_reached": (
        "This is a MILESTONE trigger. Celebrate and suggest next target.\n"
        "- Congratulate on the specific milestone\n"
        "- Show the next milestone to aim for\n"
        "- Offer social proof or content to leverage the achievement\n"
        "- CTA: binary_yes_no"
    ),
    "festival_upcoming": (
        "This is a FESTIVAL trigger. Help prepare for seasonal demand.\n"
        "- Reference the specific festival and date\n"
        "- Suggest category-appropriate preparation or campaign\n"
        "- Reference their existing offers or suggest new ones from catalog\n"
        "- CTA: binary_yes_no"
    ),
    "ipl_match_today": (
        "This is an IPL MATCH DAY trigger. Give data-informed advice.\n"
        "- Mention the specific match, venue, and time\n"
        "- If weekend: note that restaurant covers usually DROP (people watch at home)\n"
        "- Suggest leveraging existing offers for delivery rather than dine-in\n"
        "- Offer concrete deliverables (banner, Insta story)\n"
        "- CTA: binary_yes_no"
    ),
    "competitor_opened": (
        "This is a COMPETITOR trigger. Use curiosity + voyeur framing.\n"
        "- Mention the competitor name, distance, and their offer\n"
        "- Frame as intelligence, not panic\n"
        "- Suggest a differentiation or counter-strategy\n"
        "- Use curiosity lever ('want to see their full listing?')\n"
        "- CTA: open_ended"
    ),
    "supply_alert": (
        "This is an URGENT SUPPLY ALERT (e.g., drug recall). Be precise and trustworthy.\n"
        "- Lead with 'urgent' framing\n"
        "- Include batch numbers, manufacturer, and what to do\n"
        "- If possible, reference affected customer count from merchant data\n"
        "- Offer to draft customer notification + workflow\n"
        "- CTA: binary_yes_no"
    ),
    "winback_eligible": (
        "This is a WINBACK trigger for an expired/churned merchant. Be warm, not pushy.\n"
        "- Reference what's changed since they left (perf dip, lapsed customers)\n"
        "- Frame renewal as a practical business decision, not a sales pitch\n"
        "- Show what they're missing (lost views, lapsed customers)\n"
        "- CTA: binary_yes_no"
    ),
    "dormant_with_vera": (
        "This is a DORMANCY trigger. Re-engage gently.\n"
        "- Acknowledge the gap without guilt ('been a while')\n"
        "- Offer something useful without asking for anything back\n"
        "- Share a relevant insight or offer to check their profile\n"
        "- CTA: open_ended"
    ),
    "curious_ask_due": (
        "This is a CURIOUS ASK trigger. Ask the merchant a question.\n"
        "- Ask a genuine, low-stakes question about their business\n"
        "- Offer to turn their answer into something useful (Google post, WhatsApp reply)\n"
        "- Keep it short and conversational\n"
        "- CTA: open_ended"
    ),
    "active_planning_intent": (
        "This is an ACTIVE PLANNING trigger. The merchant asked for help planning something.\n"
        "- Respond with a DRAFTED ARTIFACT (not just ideas)\n"
        "- Include concrete pricing, structure, timeline\n"
        "- Reference their locality for relevance\n"
        "- Offer the next action step\n"
        "- CTA: binary_yes_no"
    ),
    "renewal_due": (
        "This is a RENEWAL trigger. Frame as value summary, not hard sell.\n"
        "- Reference specific results during their subscription\n"
        "- Show what they'd lose if they don't renew\n"
        "- Include the renewal amount\n"
        "- CTA: binary_yes_no"
    ),
    "review_theme_emerged": (
        "This is a REVIEW THEME trigger. Help the merchant address patterns.\n"
        "- Name the specific theme and sentiment\n"
        "- Quote a real review excerpt if available\n"
        "- Suggest a concrete response strategy\n"
        "- CTA: open_ended"
    ),
    "customer_lapsed_soft": (
        "This is a SOFT LAPSE customer trigger. Gentle re-engagement.\n"
        "- send_as MUST be 'merchant_on_behalf'\n"
        "- Use warm tone, no guilt trip\n"
        "- Reference their past service or preference\n"
        "- Offer a concrete incentive or slot\n"
        "- CTA: binary_yes_no"
    ),
    "customer_lapsed_hard": (
        "This is a HARD LAPSE customer trigger. Winback attempt.\n"
        "- send_as MUST be 'merchant_on_behalf'\n"
        "- No shame, no guilt — acknowledge the gap warmly\n"
        "- Reference what's new since they left\n"
        "- Offer a no-commitment trial or session\n"
        "- CTA: binary_yes_no"
    ),
    "appointment_tomorrow": (
        "This is an APPOINTMENT REMINDER trigger.\n"
        "- send_as MUST be 'merchant_on_behalf'\n"
        "- Clear time and service details\n"
        "- Brief, friendly, informational\n"
        "- CTA: none"
    ),
    "chronic_refill_due": (
        "This is a CHRONIC REFILL trigger for pharmacy customers.\n"
        "- send_as MUST be 'merchant_on_behalf'\n"
        "- List the specific molecules/medicines\n"
        "- Include run-out date\n"
        "- Reference delivery and any applicable discounts\n"
        "- CTA: binary_yes_no (CONFIRM to dispatch)"
    ),
    "trial_followup": (
        "This is a TRIAL FOLLOWUP trigger. Follow up after a trial session.\n"
        "- send_as MUST be 'merchant_on_behalf'\n"
        "- Reference the trial they did and when\n"
        "- Offer next session options with specific dates/times\n"
        "- CTA: binary_yes_no"
    ),
    "wedding_package_followup": (
        "This is a BRIDAL/WEDDING FOLLOWUP trigger.\n"
        "- send_as MUST be 'merchant_on_behalf'\n"
        "- Reference the wedding date and days remaining\n"
        "- Suggest the time-appropriate next step (skin prep, mehendi, etc.)\n"
        "- Include pricing\n"
        "- CTA: binary_yes_no"
    ),
    "category_seasonal": (
        "This is a SEASONAL DEMAND trigger. Help adjust inventory/offerings.\n"
        "- Reference specific seasonal trends with data\n"
        "- Suggest concrete actions (shelf reorganization, new offers)\n"
        "- CTA: open_ended"
    ),
    "gbp_unverified": (
        "This is a GBP VERIFICATION trigger. Help get verified.\n"
        "- Explain the benefit (estimated uplift %)\n"
        "- Explain the verification process briefly\n"
        "- Offer to help through the process\n"
        "- CTA: binary_yes_no"
    ),
    "cde_opportunity": (
        "This is a CDE/TRAINING OPPORTUNITY trigger.\n"
        "- Share the event details (topic, date, credits, cost)\n"
        "- Connect to the merchant's practice area\n"
        "- CTA: binary_yes_no"
    ),
    "seasonal_perf_dip": (
        "This is a SEASONAL DIP trigger. Reframe as normal + suggest retention focus.\n"
        "- Acknowledge the dip with specific numbers\n"
        "- Explain it's seasonal and expected\n"
        "- Suggest saving acquisition spend for high-conversion months\n"
        "- Offer a retention-focused action for current members/customers\n"
        "- CTA: open_ended"
    ),
}

DEFAULT_TRIGGER_INSTRUCTION = (
    "Compose a contextually relevant message based on the trigger kind.\n"
    "- Use specific data from the contexts\n"
    "- Match the category voice\n"
    "- Personalize to this merchant\n"
    "- CTA: open_ended"
)


# ─── Prompt Construction ─────────────────────────────────────────────────────

def build_composition_prompt(
    category: dict,
    merchant: dict,
    trigger: dict,
    customer: Optional[dict] = None,
    memory: Optional[dict] = None,
) -> str:
    """
    Build the full user prompt for the LLM with all 4 contexts injected.
    
    The system prompt is separate (SYSTEM_PROMPT constant).
    This builds the user-facing prompt with structured context data.
    """
    trigger_kind = trigger.get("kind", "unknown")
    instructions = TRIGGER_INSTRUCTIONS.get(trigger_kind, DEFAULT_TRIGGER_INSTRUCTION)

    # ─── Category Context Section ─────────────────────────────────────────
    voice = category.get("voice", {})
    digest = category.get("digest", [])
    peer_stats = category.get("peer_stats", {})
    offers_catalog = category.get("offer_catalog", [])
    seasonal = category.get("seasonal_beats", [])
    trends = category.get("trend_signals", [])

    # Find the relevant digest item if trigger references one
    trigger_payload = trigger.get("payload", {})
    top_item_id = trigger_payload.get("top_item_id") or trigger_payload.get("digest_item_id")
    relevant_digest = None
    if top_item_id:
        for d in digest:
            if d.get("id") == top_item_id:
                relevant_digest = d
                break

    category_section = f"""=== CATEGORY: {category.get('slug', 'unknown')} ===
Voice tone: {voice.get('tone', 'professional')}
Voice register: {voice.get('register', 'respectful')}
Code mix: {voice.get('code_mix', 'english')}
Allowed vocabulary: {', '.join(voice.get('vocab_allowed', [])[:10])}
Taboo words (NEVER use): {', '.join(voice.get('vocab_taboo', []))}
Salutation examples: {voice.get('salutation_examples', [])}
Tone examples: {voice.get('tone_examples', [])}
Peer stats: avg_rating={peer_stats.get('avg_rating')}, avg_ctr={peer_stats.get('avg_ctr')}, avg_views_30d={peer_stats.get('avg_views_30d')}, avg_reviews={peer_stats.get('avg_review_count')}
Category offers catalog: {json.dumps([o.get('title') for o in offers_catalog[:6]], ensure_ascii=False)}
Seasonal beats: {json.dumps(seasonal, ensure_ascii=False)}
Trend signals: {json.dumps(trends[:3], ensure_ascii=False)}"""

    if relevant_digest:
        category_section += f"""
RELEVANT DIGEST ITEM (use this data!):
  Title: {relevant_digest.get('title')}
  Source: {relevant_digest.get('source')}
  Summary: {relevant_digest.get('summary')}
  Trial size: {relevant_digest.get('trial_n', 'N/A')}
  Patient segment: {relevant_digest.get('patient_segment', 'N/A')}
  Actionable: {relevant_digest.get('actionable', 'N/A')}"""
    elif digest:
        category_section += f"""
Weekly digest items: {json.dumps([{'title': d.get('title'), 'source': d.get('source'), 'kind': d.get('kind')} for d in digest[:3]], ensure_ascii=False)}"""

    # Patient content library (for customer-facing or research digest)
    patient_content = category.get("patient_content_library", [])
    if patient_content and (customer or trigger_kind in ["research_digest", "recall_due"]):
        category_section += f"""
Patient content library (can offer to share): {json.dumps([p.get('title') for p in patient_content[:3]], ensure_ascii=False)}"""

    # ─── Merchant Context Section ─────────────────────────────────────────
    identity = merchant.get("identity", {})
    perf = merchant.get("performance", {})
    sub = merchant.get("subscription", {})
    m_offers = merchant.get("offers", [])
    signals = merchant.get("signals", [])
    customer_agg = merchant.get("customer_aggregate", {})
    conv_history = merchant.get("conversation_history", [])
    review_themes = merchant.get("review_themes", [])

    merchant_section = f"""=== MERCHANT: {identity.get('name', 'Unknown')} ===
Owner first name: {identity.get('owner_first_name', 'Unknown')}
City: {identity.get('city')}, Locality: {identity.get('locality')}
Verified: {identity.get('verified')}
Languages: {identity.get('languages', ['en'])}
Established: {identity.get('established_year', 'Unknown')}
Subscription: {sub.get('status')} ({sub.get('plan')}), days remaining: {sub.get('days_remaining', 'N/A')}
Performance (30d): views={perf.get('views')}, calls={perf.get('calls')}, directions={perf.get('directions')}, CTR={perf.get('ctr')}, leads={perf.get('leads', 'N/A')}
7-day delta: views {_format_delta(perf.get('delta_7d', {}).get('views_pct'))}, calls {_format_delta(perf.get('delta_7d', {}).get('calls_pct'))}
Active offers: {json.dumps([o.get('title') for o in m_offers if o.get('status') == 'active'], ensure_ascii=False)}
Expired/paused offers: {json.dumps([o.get('title') for o in m_offers if o.get('status') != 'active'], ensure_ascii=False)}
Signals: {signals}
Customer aggregate: {json.dumps(customer_agg, ensure_ascii=False)}"""

    if review_themes:
        merchant_section += f"""
Review themes: {json.dumps([{'theme': r.get('theme'), 'sentiment': r.get('sentiment'), 'count_30d': r.get('occurrences_30d'), 'quote': r.get('common_quote', '')} for r in review_themes], ensure_ascii=False)}"""

    if conv_history:
        recent = conv_history[-3:]  # Last 3 turns
        merchant_section += f"""
Recent conversation history (last {len(recent)} turns):"""
        for turn in recent:
            merchant_section += f"""
  [{turn.get('from')}] {turn.get('body', '')[:150]}... (engagement: {turn.get('engagement', 'unknown')})"""

    # ─── Trigger Context Section ──────────────────────────────────────────
    trigger_section = f"""=== TRIGGER ===
ID: {trigger.get('id')}
Kind: {trigger_kind}
Scope: {trigger.get('scope')}
Source: {trigger.get('source')}
Urgency: {trigger.get('urgency')}/5
Merchant: {trigger.get('merchant_id')}
Customer: {trigger.get('customer_id', 'none')}
Suppression key: {trigger.get('suppression_key')}
Payload: {json.dumps(trigger_payload, ensure_ascii=False)}"""

    # ─── Customer Context Section (if applicable) ─────────────────────────
    customer_section = ""
    if customer:
        c_identity = customer.get("identity", {})
        c_rel = customer.get("relationship", {})
        c_prefs = customer.get("preferences", {})
        c_consent = customer.get("consent", {})
        customer_section = f"""
=== CUSTOMER (message is ON BEHALF of the merchant to this customer) ===
Name: {c_identity.get('name')}
Language preference: {c_identity.get('language_pref', 'english')}
Age band: {c_identity.get('age_band', 'unknown')}
State: {customer.get('state')}
Relationship: first visit {c_rel.get('first_visit')}, last visit {c_rel.get('last_visit')}, total visits {c_rel.get('visits_total')}
Services received: {c_rel.get('services_received', [])}
Lifetime value: ₹{c_rel.get('lifetime_value', 0)}
Preferences: {json.dumps(c_prefs, ensure_ascii=False)}
Consent scope: {c_consent.get('scope', [])}

IMPORTANT: This message is sent FROM the merchant's WhatsApp number TO this customer.
- Use send_as="merchant_on_behalf"
- Address the customer by name
- Use the MERCHANT's business name (not "Vera")
- Honor the customer's language preference
- Respect consent scope — only message about what they opted into"""

    # ─── Assemble Full Prompt ─────────────────────────────────────────────
    memory_section = ""
    if memory:
        recent_actions = memory.get("recent_tool_actions", [])
        recent_conversations = memory.get("recent_conversations", [])
        memory_section = f"""
=== MEMORY ===
Recent tool actions: {json.dumps(recent_actions[:3], ensure_ascii=False)}
Recent conversations: {json.dumps(recent_conversations[:3], ensure_ascii=False)}

Memory rules:
- If a similar action was already done recently, suggest the next logical step.
- Do not repeat the same campaign/profile suggestion unless the trigger is urgent.
- Mention prior action briefly only if it helps the current message."""

    prompt = f"""COMPOSE A MESSAGE for this trigger. Follow the trigger-specific instructions below.

{category_section}

{merchant_section}

{trigger_section}
{customer_section}
{memory_section}

=== TRIGGER-SPECIFIC INSTRUCTIONS ===
{instructions}

=== PEER COMPARISON (use for specificity) ===
Merchant CTR ({perf.get('ctr')}) vs peer median ({peer_stats.get('avg_ctr')}): {'BELOW' if (perf.get('ctr', 0) or 0) < (peer_stats.get('avg_ctr', 0) or 0) else 'ABOVE'} peer
Merchant views ({perf.get('views')}) vs peer avg ({peer_stats.get('avg_views_30d')}): {'BELOW' if (perf.get('views', 0) or 0) < (peer_stats.get('avg_views_30d', 0) or 0) else 'ABOVE'} peer

Remember:
- Use ONLY data from the contexts above. NEVER fabricate.
- Output ONLY the JSON object. No markdown fences, no explanation.
- Keep the message 3-6 sentences, concise and punchy.
- The CTA goes in the LAST sentence.
"""

    return prompt


def build_reply_prompt(
    conversation_history: list[dict],
    merchant_message: str,
    merchant: dict,
    category: dict,
    trigger: dict | None = None,
) -> str:
    """
    Build a prompt for handling a merchant's reply in a multi-turn conversation.
    """
    identity = merchant.get("identity", {})
    voice = category.get("voice", {})

    # Format conversation history
    history_text = ""
    for turn in conversation_history[-5:]:  # Last 5 turns
        role = turn.get("from", "unknown")
        body = turn.get("body", turn.get("msg", ""))
        history_text += f"[{role.upper()}]: {body}\n"

    prompt = f"""You are Vera, continuing a conversation with a merchant.

=== MERCHANT ===
Name: {identity.get('name')}
Owner: {identity.get('owner_first_name')}
Category: {category.get('slug')}
Languages: {identity.get('languages', ['en'])}
Voice tone: {voice.get('tone', 'professional')}

=== CONVERSATION SO FAR ===
{history_text}
[MERCHANT]: {merchant_message}

=== YOUR TASK ===
Analyze the merchant's latest message and decide your response.

DETECTION RULES:
1. AUTO-REPLY: If the message sounds like a canned WhatsApp Business auto-reply (e.g., "Thank you for contacting...", "Our team will respond shortly", "I am an automated assistant"), detect it.
   - First auto-reply: Acknowledge and give a simple prompt for the owner
   - Second auto-reply: Wait 24 hours
   - Third+ auto-reply: End the conversation

2. INTENT TRANSITION: If the merchant says "yes", "let's do it", "ok do it", "go ahead", "proceed" → SWITCH TO ACTION MODE immediately. Do NOT ask another qualifying question.

3. HOSTILE/NOT INTERESTED: If the merchant says "stop", "not interested", "don't message me", or is abusive → End gracefully with a brief apology.

4. OFF-TOPIC: If the merchant asks about something outside your scope (GST, legal, etc.) → Politely decline, redirect to the original topic.

5. ENGAGED/QUESTION: If the merchant asks a genuine question or engages → Answer helpfully using data from their context, advance the conversation.

OUTPUT: Respond with ONLY a valid JSON object:
{{
  "action": "send" | "wait" | "end",
  "body": "your reply (only if action=send)",
  "cta": "binary_yes_no" | "open_ended" | "none",
  "wait_seconds": 86400,
  "rationale": "1-2 sentence explanation"
}}

Rules for the reply:
- NEVER re-introduce yourself
- NEVER repeat a message you already sent in this conversation
- Keep it concise (2-4 sentences max for replies)
- Honor the merchant's language preference
- If action is "wait" or "end", body can be empty or a brief farewell
"""

    return prompt


def _format_delta(pct) -> str:
    """Format a percentage delta for display."""
    if pct is None:
        return "N/A"
    if pct >= 0:
        return f"+{pct:.0%}"
    return f"{pct:.0%}"
