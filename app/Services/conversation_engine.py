"""Conversation engine: intent, context and provenance-safe replies."""

from __future__ import annotations

import re
from typing import Any

from app.Core.memory_store import InMemoryConversationStore
from app.Models.business import BusinessProfile
from app.Services.ai_provider import (
    MAX_CONVERSATION_MESSAGES,
    AIProvider,
    FalseHandoffError,
    ProviderError,
    ProviderStatus,
    UnsafeResponseError,
    create_provider,
    describe_provider,
    status_for_provider,
)
from app.Services.knowledge import load_knowledge

MONTHS = (
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)

SEASONS = (
    "christmas",
    "new year",
    "easter",
    "summer holiday",
    "summer holidays",
    "half term",
    "winter sun",
    "peak season",
    "school holidays",
)

# The agency plans holidays worldwide. This list captures common destinations so
# structured context can supplement the conversation; it never limits what the
# assistant may discuss.
DESTINATIONS = (
    ("spain", "Spain"),
    ("portugal", "Portugal"),
    ("algarve", "Algarve"),
    ("majorca", "Majorca"),
    ("mallorca", "Majorca"),
    ("menorca", "Menorca"),
    ("ibiza", "Ibiza"),
    ("tenerife", "Tenerife"),
    ("lanzarote", "Lanzarote"),
    ("gran canaria", "Gran Canaria"),
    ("canary islands", "Canary Islands"),
    ("canaries", "Canary Islands"),
    ("madeira", "Madeira"),
    ("greece", "Greece"),
    ("corfu", "Corfu"),
    ("kefalonia", "Kefalonia"),
    ("zante", "Zante"),
    ("crete", "Crete"),
    ("cyprus", "Cyprus"),
    ("paphos", "Paphos"),
    ("halkidiki", "Halkidiki"),
    ("rhodes", "Rhodes"),
    ("santorini", "Santorini"),
    ("skiathos", "Skiathos"),
    ("italy", "Italy"),
    ("lake garda", "Lake Garda"),
    ("sorrento", "Sorrento"),
    ("amalfi", "Amalfi Coast"),
    ("turkey", "Turkey"),
    ("antalya", "Antalya"),
    ("bodrum", "Bodrum"),
    ("dalaman", "Dalaman"),
    ("marmaris", "Marmaris"),
    ("dubai", "Dubai"),
    ("abu dhabi", "Abu Dhabi"),
    ("uae", "UAE"),
    ("morocco", "Morocco"),
    ("marrakech", "Marrakech"),
    ("egypt", "Egypt"),
    ("sharm el sheikh", "Sharm El Sheikh"),
    ("red sea", "Red Sea"),
    ("mexico", "Mexico"),
    ("cancun", "Cancun"),
    ("riviera maya", "Riviera Maya"),
    ("dominican republic", "Dominican Republic"),
    ("disney world", "Disney World"),
    ("walt disney world", "Disney World"),
    ("florida", "Florida"),
    ("orlando", "Orlando"),
    ("mauritius", "Mauritius"),
    ("maldives", "Maldives"),
    ("caribbean", "Caribbean"),
    ("barbados", "Barbados"),
    ("st lucia", "St Lucia"),
    ("antigua", "Antigua"),
    ("far east", "Far East"),
    ("japan", "Japan"),
    ("thailand", "Thailand"),
    ("bali", "Bali"),
    ("vietnam", "Vietnam"),
    ("singapore", "Singapore"),
    ("australia", "Australia"),
    ("new zealand", "New Zealand"),
    ("usa", "USA"),
    ("united states", "USA"),
    ("canada", "Canada"),
    ("iceland", "Iceland"),
    ("norway", "Norway"),
    ("denmark", "Denmark"),
    ("netherlands", "Netherlands"),
    ("amsterdam", "Amsterdam"),
    ("belgium", "Belgium"),
    ("bruges", "Bruges"),
    ("france", "France"),
    ("paris", "Paris"),
    ("disneyland paris", "Disneyland Paris"),
    ("switzerland", "Switzerland"),
    ("austria", "Austria"),
    ("andorra", "Andorra"),
    ("uk", "UK"),
    ("cornwall", "Cornwall"),
    ("scotland", "Scotland"),
    ("lake district", "Lake District"),
    ("wales", "Wales"),
)

TRAVEL_RE = re.compile(
    r"\b(?:travel|trip|tour|holiday|holidays|vacation|visit|itinerary|flight|"
    r"flights|hotel|hotels|resort|resorts|beach|cruise|cruises|ski|skiing|"
    r"snowboarding|sightseeing|honeymoon|package|packages|city\s+break|"
    r"tailormade|all[-\s]?inclusive)\b",
    re.IGNORECASE,
)

INTERESTS = (
    ("honeymoon", "honeymoon"),
    ("romantic", "romantic getaway"),
    ("anniversary", "anniversary"),
    ("wedding", "wedding trip"),
    ("family", "family travel"),
    ("multi-generational", "multi-generational trip"),
    ("grandparent", "multi-generational trip"),
    ("elderly", "accessible travel"),
    ("accessib", "accessible travel"),
    ("couple", "couple travel"),
    ("solo", "solo travel"),
    ("group", "group travel"),
    ("weekend", "weekend getaway"),
    ("city break", "city break"),
    ("beach", "beach holiday"),
    ("adventure", "adventure"),
    ("ski", "ski"),
    ("skiing", "ski"),
    ("snowboarding", "snowboarding"),
    ("cruise", "cruise"),
    ("disney", "Disney holiday"),
    ("luxury", "luxury"),
    ("tailormade", "tailormade holiday"),
)

HOTEL_CLASSES = (
    ("5 star", "5-star hotel"),
    ("5-star", "5-star hotel"),
    ("four star", "4-star hotel"),
    ("4 star", "4-star hotel"),
    ("4-star", "4-star hotel"),
    ("3 star", "3-star hotel"),
    ("3-star", "3-star hotel"),
)

TRAVELLER_RE = re.compile(
    r"\b(\d{1,3}|one|two|three|four|five|six|seven|eight|nine|ten)\s*"
    r"(adults?|people|persons?|pax|travellers?|travelers?|passengers?|guests?)\b",
    re.IGNORECASE,
)
FAMILY_RE = re.compile(
    r"\bfamily\s+of\s+(\d{1,3}|one|two|three|four|five|six|seven|eight|nine|ten)\b",
    re.IGNORECASE,
)

WORD_NUMBERS = {
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}

# A request for a person is normal enquiry behaviour; the demo simply cannot
# perform a transfer. Detected before the generic "contact" intent. Deliberately
# does not match a bare "agent" so "I want a travel agent" is not misrouted.
HUMAN_ASSISTANCE_RE = re.compile(
    r"\b(?:human|real\s+person|representative|live\s+agent|advisor|adviser)\b"
    r"|\b(?:speak|talk)\s+(?:to|with)\s+(?:a\s+)?"
    r"(?:human|person|representative|agent|someone|advisor|adviser)\b"
    r"|\b(?:call|contact|get\s+back\s+to)\s+me\b"
    r"|\bcallback\b",
    re.IGNORECASE,
)

# A pure greeting is handled as a greeting; "Hi, I want a cruise" is not.
GREETING_ONLY_RE = re.compile(
    r"^\s*(?:hi|hello|hey|good\s+(?:morning|afternoon|evening))"
    r"(?:[\s,.!]*(?:there|sir|madam))?[\s,.!]*$",
    re.IGNORECASE,
)

WEBSITE_RE = re.compile(
    r"\b(?:website|web\s*site|official\s+site|tim-?potter\.co\.uk)\b",
    re.IGNORECASE,
)
HOURS_RE = re.compile(
    r"\b(?:open|opening|closed|close|closing|hours|timings?|what\s+time)\b",
    re.IGNORECASE,
)
CONTACT_RE = re.compile(
    r"\b(?:phone|telephone|contact|whatsapp|email|e-mail|number)\b|\bcall\b",
    re.IGNORECASE,
)
LOCATION_RE = re.compile(
    r"\b(?:address|located|location|where\s+are\s+you|your\s+office|"
    r"office\s+address|bhandup|lbs\s+road|eastern\s+business\s+district|fantasy\s+world\s+office)\b",
    re.IGNORECASE,
)
APPOINTMENT_RE = re.compile(
    r"\b(?:appointment|appointments|book\s+a\s+visit|meet\s+in\s+person|"
    r"visit\s+the\s+shop|come\s+in)\b",
    re.IGNORECASE,
)
INSURANCE_RE = re.compile(r"\b(?:travel\s+insurance|insurance)\b", re.IGNORECASE)
PROTECTION_RE = re.compile(
    r"\b(?:atol|abta|financial\s+protection|protected|trust\s+account|"
    r"insolvency|insolvent)\b",
    re.IGNORECASE,
)
PAYMENT_RE = re.compile(
    r"\b(?:pay|payment|payments|deposit|deposits|balance|instalment|installment|"
    r"instalments|installments|bank\s+transfer|card\s+payment|boodil)\b",
    re.IGNORECASE,
)
POLICY_RE = re.compile(
    r"\b(?:cancel|cancellation|refund|refunds|terms|conditions|policy|policies|"
    r"amend|amendment|transfer\s+my\s+booking)\b",
    re.IGNORECASE,
)
OFFERS_RE = re.compile(
    r"\b(?:offer|offers|deal|deals|late\s+deal|special|discount|promotion|promotions)\b",
    re.IGNORECASE,
)

# A budget is customer-provided information. Capture it without assuming a
# currency: an explicit symbol is recorded, otherwise the currency is "unclear".
BUDGET_RE = re.compile(
    r"(?:budget|around|under|within|upto|up\s+to|spend)\b"
    r"(?:\s+(?:of|is|about|around|approximately|roughly|near|at|under|within|"
    r"upto|up\s+to|less\s+than))?\s*"
    r"(?P<symbol>£|gbp|\$|usd|€|eur|₹|rs\.?|inr)?\s*"
    r"(?P<amount>\d{1,3}(?:,\d{1,3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*"
    r"(?P<suffix>k|thousand)?\b",
    re.IGNORECASE,
)

# An explicit currency figure stated by the customer is also their own
# information, even when they did not use the word "budget".
EXPLICIT_AMOUNT_RE = re.compile(
    r"(?P<symbol>£|gbp|\$|usd|€|eur|₹|rs\.?|inr)\s*"
    r"(?P<amount>\d{1,3}(?:,\d{1,3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*"
    r"(?P<suffix>k|thousand)?\b",
    re.IGNORECASE,
)

DURATION_RE = re.compile(
    r"\b(?P<count>\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten)\s*"
    r"(?P<unit>days?|nights?|weeks?)\b",
    re.IGNORECASE,
)

_CURRENCY_SYMBOLS = {
    "£": "£",
    "gbp": "£",
    "$": "$",
    "usd": "$",
    "€": "€",
    "eur": "€",
    "₹": "₹",
    "rs": "₹",
    "inr": "₹",
}


def _currency_symbol(raw: str | None) -> str:
    if not raw:
        return ""
    return _CURRENCY_SYMBOLS.get(raw.strip().casefold().rstrip("."), "")


def _has_any(text: str, terms: tuple[str, ...]) -> bool:
    return any(term in text for term in terms)


def extract_context(message: str) -> dict[str, Any]:
    """Extract only explicitly stated details, never assumed ones."""
    lower = message.casefold()
    context: dict[str, Any] = {}

    destinations = [
        label
        for term, label in DESTINATIONS
        if re.search(rf"\b{re.escape(term)}\b", lower)
    ]
    if destinations:
        seen: list[str] = []
        for item in destinations:
            if item not in seen:
                seen.append(item)
        context["destination"] = ", ".join(seen)

    months = [
        month.title()
        for month in MONTHS
        if re.search(rf"\b{month}\b", lower)
    ]
    seasons = [season.title() for season in SEASONS if season in lower]
    years = re.findall(r"\b20\d{2}\b", message)
    dates = []
    for item in months + seasons + years:
        if item not in dates:
            dates.append(item)
    if dates:
        context["dates"] = ", ".join(dates)
    else:
        relative = re.search(r"\b(?:this|next)\s+(?:weekend|week|month|year)\b", lower)
        if relative:
            context["dates"] = relative.group(0)

    travellers = TRAVELLER_RE.search(message)
    if travellers:
        context["travellers"] = f"{travellers.group(1)} {travellers.group(2).lower()}"
    else:
        family = FAMILY_RE.search(message)
        if family:
            count = WORD_NUMBERS.get(family.group(1).casefold(), family.group(1))
            context["travellers"] = f"{count} travellers"
        elif re.search(r"\bcouple\b", lower):
            context["travellers"] = "2 adults"
        elif re.search(r"\bsolo\b|\bjust me\b", lower):
            context["travellers"] = "1 traveller"

    budget = BUDGET_RE.search(message) or EXPLICIT_AMOUNT_RE.search(message)
    if budget:
        symbol = _currency_symbol(budget.group("symbol"))
        amount = budget.group("amount")
        suffix = (budget.group("suffix") or "").lower()
        # Keep the customer's figure exactly as stated; never assume a currency.
        context["budget"] = f"{symbol}{amount}{suffix}"
        context["budget_currency"] = symbol or "unclear"

    duration = DURATION_RE.search(message)
    if duration:
        context["duration"] = f"{duration.group('count')} {duration.group('unit')}".lower()

    hotel_class = next((label for term, label in HOTEL_CLASSES if term in lower), None)
    if hotel_class:
        context["hotel_class"] = hotel_class

    interests = [
        (lower.find(term), label) for term, label in INTERESTS if term in lower
    ]
    if interests:
        ordered: list[str] = []
        for _position, label in sorted(interests, key=lambda item: item[0]):
            if label not in ordered:
                ordered.append(label)
        context["interest"] = ", ".join(ordered)

    return context


def merge_context(
    existing: dict[str, Any], incoming: dict[str, Any]
) -> dict[str, Any]:
    merged = dict(existing or {})
    for key, value in incoming.items():
        if value:
            merged[key] = value
    return merged


def detect_intent(message: str) -> str:
    lower = message.casefold().strip()

    # Only a greeting on its own is a greeting. A greeting plus a real question
    # should reach the substantive intent instead.
    if GREETING_ONLY_RE.match(lower):
        return "greeting"
    if WEBSITE_RE.search(message):
        return "website"
    if HOURS_RE.search(message):
        return "hours"
    if HUMAN_ASSISTANCE_RE.search(message):
        return "human_assistance"
    if APPOINTMENT_RE.search(message):
        return "appointments"
    if INSURANCE_RE.search(message):
        return "insurance"
    if PROTECTION_RE.search(message):
        return "protection"
    if PAYMENT_RE.search(message):
        return "payment"
    if POLICY_RE.search(message):
        return "policy"
    if CONTACT_RE.search(message):
        return "contact"
    if LOCATION_RE.search(message):
        return "location"
    if re.search(r"\bvisas?\b", lower):
        return "visa"
    if OFFERS_RE.search(message):
        return "offers"
    if _has_any(lower, ("book", "booking", "enquire", "enquiry", "interested", "arrange")):
        return "booking"
    if TRAVEL_RE.search(message) or any(
        re.search(rf"\b{re.escape(term)}\b", lower)
        for term, _label in DESTINATIONS
    ):
        return "packages"
    if _has_any(
        lower,
        (
            "price",
            "cost",
            "package",
            "holiday",
            "honeymoon",
            "group",
            "tour",
            "trip",
            "cruise",
            "disney",
            "ski",
        ),
    ):
        return "packages"
    if _has_any(lower, ("service", "offer", "do you do", "can you do")):
        return "services"
    if _has_any(lower, ("who are you", "what are you", "about fantasy world", "about the company")):
        return "about"
    if _has_any(lower, ("thank", "thanks")):
        return "thanks"
    return "unknown"


def next_state(current: str, intent: str) -> str:
    if intent in {"booking", "packages", "offers"}:
        return "collecting_details"
    if intent == "unknown":
        return current or "initial"
    return "enquiring"


class FantasyWorldConversationEngine:
    """Handles one message for one browser client in temporary memory only.

    No database, file write, transcript, or backup is used in this demo.
    """

    def __init__(
        self,
        store: InMemoryConversationStore | None = None,
        provider: AIProvider | None = None,
        profile: BusinessProfile | None = None,
    ) -> None:
        self.store = store or InMemoryConversationStore()
        if provider is None:
            self.provider = create_provider()
            self.provider_status = describe_provider()
        else:
            self.provider = provider
            self.provider_status = status_for_provider(provider)
        self.profile = profile or load_knowledge()

    def handle(self, client_id: str, message: str, reset: bool = False) -> dict[str, Any]:
        if not client_id or not client_id.strip():
            raise ValueError("client_id is required")
        text = (message or "").strip()
        if not text:
            raise ValueError("message is required")

        if reset:
            self.start_new(client_id)

        conversation = self.store.get_conversation(client_id) or self.store.create_conversation(
            client_id
        )
        existing_context = conversation.get("context") or {}
        incoming_context = extract_context(text)
        merged_context = merge_context(existing_context, incoming_context)
        intent = detect_intent(text)
        if intent == "unknown" and any(
            incoming_context.get(key)
            for key in (
                "destination",
                "dates",
                "travellers",
                "duration",
                "hotel_class",
                "interest",
            )
        ):
            # Short answers such as "January" or "Two travellers" are part of the
            # holiday conversation, not a fresh generic question. Continuing the
            # packages flow stops the assistant re-asking for details it has.
            intent = "packages"
        state = next_state(conversation.get("state", "initial"), intent)

        self.store.add_message(client_id, "user", text)
        self.store.save_conversation(client_id, state, merged_context)

        # The current user message is already stored. Pass the stored window as-is:
        # the provider maps it to chat roles without appending it again.
        conversation_history = self.store.get_messages(
            client_id, limit=MAX_CONVERSATION_MESSAGES
        )

        error: str | None = None
        try:
            response = self.provider.generate(
                message=text,
                intent=intent,
                context=merged_context,
                profile=self.profile,
                state=state,
                history=conversation_history,
            )
            active_status = self.provider_status
        except FalseHandoffError as exc:
            # The model proposed a handoff this prototype cannot perform.
            response = exc.safe_message
            active_status = ProviderStatus(
                effective_mode=self.provider.mode,
                status="groq_guardrail",
                label="AI guardrail",
                message=response,
                configured=self.provider_status.configured,
                requested_mode=self.provider_status.requested_mode,
            )
        except UnsafeResponseError:
            # Provide a context-aware safe fallback instead of the internal
            # guardrail message. Keep the guardrail status for diagnostics.
            response = self._safe_fallback_response(
                message=text,
                intent=intent,
                context=merged_context,
                state=state,
            )
            active_status = ProviderStatus(
                effective_mode=self.provider.mode,
                status="groq_guardrail",
                label="AI guardrail",
                message=response,
                configured=self.provider_status.configured,
                requested_mode=self.provider_status.requested_mode,
            )
        except ProviderError as exc:
            # Never fall back to mock output and claim real AI is working.
            error = exc.safe_message
            response = error
            active_status = ProviderStatus(
                effective_mode=self.provider.mode,
                status="groq_error",
                label="AI provider error",
                message=error,
                configured=self.provider_status.configured,
                requested_mode=self.provider_status.requested_mode,
            )

        self.store.add_message(client_id, "assistant", response)

        result = {
            "client_id": client_id,
            "response": response,
            "state": state,
            "intent": intent,
            "context": merged_context,
            "provider_mode": self.provider.mode,
            "provider_status": active_status.status,
            "provider_label": active_status.label,
            "provider_message": active_status.message,
            "whatsapp_status": "disconnected",
        }
        if active_status.status == "groq_guardrail":
            result["guardrail"] = "unverified_claim"
        if error:
            result["error"] = error
        return result

    def _safe_fallback_response(
        self,
        message: str,
        intent: str,
        context: dict[str, Any],
        state: str,
    ) -> str:
        """Deterministic safe fallback when a Groq response fails validation."""
        _ = message, state
        budget = context.get("budget")
        budget_currency = context.get("budget_currency", "unclear")
        destination = context.get("destination")
        dates = context.get("dates")
        duration = context.get("duration")
        travellers = context.get("travellers")
        interest = context.get("interest")
        hotel_class = context.get("hotel_class")

        parts: list[str] = []
        if destination:
            parts.append(f"{destination}")
        if dates:
            parts.append(f"{dates} dates")
        if travellers:
            parts.append(f"{travellers}")
        if duration:
            parts.append(f"{duration}")
        if hotel_class:
            parts.append(f"{hotel_class} preference")
        elif interest:
            parts.append(f"{interest} preference")

        if budget:
            if budget_currency == "unclear":
                base = "Thanks for sharing your budget. Which currency should I read that in?"
            else:
                base = f"Thanks! I've noted your budget of {budget}."
        elif parts:
            base = "Thanks for those details."
        else:
            base = "Thanks for your message."

        if parts:
            base += f" I've recorded: {', '.join(parts)}."

        base += (
            " I can use this to shape the enquiry, but I can't confirm prices, "
            "departures, availability or bookings here."
        )

        if not (budget and budget_currency == "unclear"):
            missing = []
            if not dates:
                missing.append("travel month")
            if not travellers:
                missing.append("number of travellers")
            if not budget:
                missing.append("budget")
            if missing:
                ask = missing[0] if len(missing) == 1 else ", ".join(missing[:-1]) + " and " + missing[-1]
                base += f" If you'd like, share your {ask}."

        return base

    def start_new(self, client_id: str) -> dict[str, Any]:
        self.store.reset_conversation(client_id)
        self.store.create_conversation(client_id)
        greeting = self.provider.NEW_CONVERSATION_MESSAGE
        self.store.add_message(client_id, "assistant", greeting)
        return {
            "client_id": client_id,
            "status": "started",
            "state": "initial",
            "provider_mode": self.provider.mode,
            "provider_status": self.provider_status.status,
            "provider_label": self.provider_status.label,
            "provider_message": self.provider_status.message,
            "whatsapp_status": "disconnected",
        }

    def get_history(self, client_id: str) -> dict[str, Any]:
        conversation = self.store.get_conversation(client_id) or self.store.create_conversation(
            client_id
        )
        return {
            "client_id": client_id,
            "state": conversation.get("state", "initial"),
            "context": conversation.get("context") or {},
            "messages": self.store.get_messages(client_id),
            "provider_mode": self.provider.mode,
            "provider_status": self.provider_status.status,
            "provider_label": self.provider_status.label,
            "provider_message": self.provider_status.message,
            "whatsapp_status": "disconnected",
        }
