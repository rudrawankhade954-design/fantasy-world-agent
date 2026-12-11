"""Regression tests for conversation-first Groq requests.

All Groq calls are mocked; no API credits are spent. They prove that recent
in-memory messages reach the model with the right roles and order, while
Fantasy World business claims remain protected.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.Core.memory_store import InMemoryConversationStore
from app.Services.ai_provider import (
    AIProvider,
    MAX_CONVERSATION_CHARS,
    MAX_CONVERSATION_MESSAGES,
    GroqAIProvider,
)
from app.Services.conversation_engine import FantasyWorldConversationEngine
from app.Services.knowledge import load_knowledge

TEST_KEY = "conversation-test-key-not-a-real-secret"
TEST_MODEL = "conversation-test-model"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def completion(text: str) -> bytes:
    return json.dumps(
        {"choices": [{"message": {"role": "assistant", "content": text}}]}
    ).encode("utf-8")


def engine_replying(
    *replies: str,
) -> tuple[FantasyWorldConversationEngine, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    remaining = list(replies)

    def transport(url: str, headers: dict[str, str], payload: bytes, timeout: float):
        calls.append({"url": url, "payload": json.loads(payload.decode("utf-8"))})
        text = remaining.pop(0) if remaining else "Noted."
        return 200, completion(text)

    provider = GroqAIProvider(
        api_key=TEST_KEY,
        model=TEST_MODEL,
        transport=transport,
        sleep_func=lambda _delay: None,
    )
    engine = FantasyWorldConversationEngine(
        store=InMemoryConversationStore(), provider=provider
    )
    return engine, calls


def conversation_turns(payload: dict[str, Any]) -> list[tuple[str, str]]:
    return [
        (message["role"], message["content"])
        for message in payload["messages"]
        if message["role"] in ("user", "assistant")
    ]


def supplementary_context(payload: dict[str, Any]) -> str:
    return "\n".join(
        message["content"]
        for message in payload["messages"]
        if message["role"] == "system"
        and "Supplementary customer-provided" in message["content"]
    )


def test_previous_customer_messages_are_included_in_groq_request() -> None:
    engine, calls = engine_replying("Noted.", "Noted.")
    engine.handle("history-customer", "I'm planning a Maldives trip")
    engine.handle("history-customer", "We are two people")

    turns = conversation_turns(calls[-1]["payload"])

    assert ("user", "I'm planning a Maldives trip") in turns
    assert ("user", "We are two people") in turns


def test_previous_assistant_messages_use_the_assistant_role() -> None:
    first_reply = "The Maldives can be planned around a beach villa and a seaplane transfer."
    engine, calls = engine_replying(first_reply, "Noted.")
    engine.handle("history-assistant", "I'm planning a Maldives trip")
    engine.handle("history-assistant", "What might suit a couple?")

    turns = conversation_turns(calls[-1]["payload"])

    assert ("assistant", first_reply) in turns
    assert not any(role == "system" for role, _ in turns)


def test_conversation_history_keeps_chronological_order() -> None:
    engine, calls = engine_replying(
        "Got it.", "Two travellers is helpful.", "Noted."
    )
    engine.handle("history-order", "I'm planning a Maldives trip")
    engine.handle("history-order", "We are two people")
    engine.handle("history-order", "My budget is £3,000.")

    assert conversation_turns(calls[-1]["payload"]) == [
        ("user", "I'm planning a Maldives trip"),
        ("assistant", "Got it."),
        ("user", "We are two people"),
        ("assistant", "Two travellers is helpful."),
        ("user", "My budget is £3,000."),
    ]


def test_current_message_is_included_exactly_once() -> None:
    current = "Actually, change the budget to £4,000."
    engine, calls = engine_replying("Noted.")
    engine.handle("current-once", current)

    contents = [message["content"] for message in calls[0]["payload"]["messages"]]

    assert contents.count(current) == 1
    assert "Customer message:" not in "\n".join(contents)


def test_budget_from_earlier_message_is_available_to_groq() -> None:
    reply = "You mentioned £3,000 earlier."
    engine, calls = engine_replying("Noted.", "What dates work for you?", reply)
    engine.handle("memory-budget", "My budget is £3,000")
    engine.handle("memory-budget", "I'm flexible on dates")
    result = engine.handle("memory-budget", "Do you remember my budget?")

    assert result["provider_status"] == "groq_ready"
    assert result["response"] == reply
    turns = conversation_turns(calls[-1]["payload"])
    assert ("user", "My budget is £3,000") in turns
    assert "£3,000" in supplementary_context(calls[-1]["payload"])


def test_date_travellers_and_preferences_are_available_to_groq() -> None:
    reply = "You mentioned March for 5 nights, 2 adults and a 4-star hotel preference."
    engine, calls = engine_replying("Noted.", "Noted.", reply)
    engine.handle("memory-details", "I'm going in March for 5 nights with 2 adults.")
    engine.handle("memory-details", "I prefer a 4-star hotel in the Maldives.")
    result = engine.handle(
        "memory-details",
        "What date and group size did I mention, and what hotel category?",
    )

    assert result["provider_status"] == "groq_ready"
    assert result["response"] == reply
    contents = [text for _, text in conversation_turns(calls[-1]["payload"])]
    assert "I'm going in March for 5 nights with 2 adults." in contents
    assert "I prefer a 4-star hotel in the Maldives." in contents
    history = engine.get_history("memory-details")
    assert "March" in history["context"]["dates"]
    assert history["context"]["travellers"] == "2 adults"


def test_customer_correction_updates_latest_understanding() -> None:
    engine, calls = engine_replying(
        "Noted your £3,000 budget.", "I've updated your budget to £4,000."
    )
    engine.handle("correction", "My budget is £3,000 for the Maldives.")
    result = engine.handle("correction", "Actually, change the budget to £4,000.")

    assert result["provider_status"] == "groq_ready"
    assert engine.get_history("correction")["context"]["budget"] == "£4,000"
    turns = conversation_turns(calls[-1]["payload"])
    old_index = turns.index(("user", "My budget is £3,000 for the Maldives."))
    new_index = turns.index(("user", "Actually, change the budget to £4,000."))
    assert old_index < new_index
    context = supplementary_context(calls[-1]["payload"])
    assert "£4,000" in context
    assert "£3,000" not in context


def test_general_questions_are_allowed() -> None:
    system_prompt = GroqAIProvider._system_prompt(load_knowledge())
    assert "General travel questions are welcome" in system_prompt
    assert "Do not use outside knowledge" not in system_prompt
    assert "cannot perform a live check" in system_prompt

    reply = (
        "The Maldives is usually drier from December to April. I can't perform a "
        "live check for current prices or availability. What dates are you considering?"
    )
    engine, _calls = engine_replying(reply)
    result = engine.handle("general", "What is the weather like in the Maldives in January?")

    assert result["provider_status"] == "groq_ready"
    assert result["response"] == reply


def test_general_advice_is_distinguished_from_business_facts() -> None:
    system_prompt = GroqAIProvider._system_prompt(load_knowledge())
    assert (
        "Clearly separate general guidance from confirmed business information"
        in system_prompt
    )
    assert "not verified business facts" in system_prompt

    reply = "Those are general travel ideas, not a confirmed Fantasy World offering."
    engine, _calls = engine_replying(reply)
    result = engine.handle("general-boundary", "Is scuba diving included?")

    assert result["provider_status"] == "groq_ready"
    assert result["response"] == reply


def test_business_prices_and_availability_remain_protected() -> None:
    engine, _calls = engine_replying(
        "Fantasy World Maldives package is available at £1,111."
    )
    result = engine.handle("business-safe", "Do you have a Maldives package?")

    assert result["provider_status"] == "groq_guardrail"
    assert "£1,111" not in result["response"]
    assert "available at" not in result["response"].casefold()


def test_messages_from_separate_clients_never_mix() -> None:
    engine, calls = engine_replying("Noted.", "Noted.")
    engine.handle("client-a", "My budget is £3,000 for the Maldives.")
    engine.handle("client-b", "I prefer Bali in June for a honeymoon.")

    turns = conversation_turns(calls[-1]["payload"])
    combined = "\n".join(text for _, text in turns)

    assert "£3,000" not in combined
    assert "Maldives" not in combined
    assert "I prefer Bali in June for a honeymoon." in combined
    assert "budget" not in engine.get_history("client-b")["context"]


def test_history_and_request_size_are_bounded() -> None:
    engine, calls = engine_replying(*(["Noted."] * 35))
    for index in range(35):
        engine.handle("bounded", f"Message number {index} about planning details")

    turns = conversation_turns(calls[-1]["payload"])

    assert len(turns) <= MAX_CONVERSATION_MESSAGES
    assert sum(len(text) for _, text in turns) <= MAX_CONVERSATION_CHARS
    assert ("user", "Message number 34 about planning details") in turns
    assert ("user", "Message number 0 about planning details") not in turns


def test_new_chat_starts_with_empty_conversation_memory() -> None:
    engine, calls = engine_replying(
        "Noted your Maldives trip and £3,000 budget.", "What would you like to plan?"
    )
    engine.handle("fresh", "My budget is £3,000 for the Maldives.")
    engine.start_new("fresh")
    result = engine.handle("fresh", "What did I mention before?")

    assert result["provider_status"] == "groq_ready"
    turns = conversation_turns(calls[-1]["payload"])
    assert turns == [
        ("assistant", AIProvider.NEW_CONVERSATION_MESSAGE),
        ("user", "What did I mention before?"),
    ]
    memory_text = "\n".join(text for _, text in turns)
    assert "£3,000" not in memory_text
    assert "Maldives" not in memory_text
    assert engine.get_history("fresh")["context"] == {}


def test_no_customer_conversation_data_is_written_to_disk() -> None:
    engine, calls = engine_replying("Noted.")
    marker = "CustomerTrace" + uuid4().hex
    engine.handle("disk-check", f"My budget is £43210 for {marker}")

    assert marker in json.dumps(calls[0]["payload"], ensure_ascii=False)
    assert list(PROJECT_ROOT.rglob("*.db")) == []
    assert list(PROJECT_ROOT.rglob("*transcript*")) == []
    assert list(PROJECT_ROOT.rglob("*backup*")) == []

    for path in PROJECT_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if ".git" in path.parts or "__pycache__" in path.parts:
            continue
        if ".pytest_cache" in path.parts or path.name.startswith(".env"):
            continue
        if path.suffix.lower() in {".pyc", ".pyo"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        assert marker not in text


def test_safe_fallback_retains_dates_travellers_and_preferences() -> None:
    engine, _calls = engine_replying("Your booking is confirmed.")
    result = engine.handle(
        "fallback-details",
        "My budget is £3,000 for the Maldives in late March with two people and a "
        "4-star hotel.",
    )

    assert result["provider_status"] == "groq_guardrail"
    lowered = result["response"].casefold()
    for detail in ("£3,000", "maldives", "march", "two people", "4-star hotel"):
        assert detail in lowered
    assert "booking is confirmed" not in lowered
