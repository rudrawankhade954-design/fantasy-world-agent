from __future__ import annotations

import pytest

from app.Core.memory_store import InMemoryConversationStore
from app.Services.conversation_engine import FantasyWorldConversationEngine


@pytest.fixture
def engine() -> FantasyWorldConversationEngine:
    return FantasyWorldConversationEngine(store=InMemoryConversationStore())


def test_new_conversation_resets_history_and_reports_whatsapp_disconnected(engine) -> None:
    engine.handle("c1", "I want to go to Bali in May")
    result = engine.start_new("c1")

    assert result["status"] == "started"
    assert result["whatsapp_status"] == "disconnected"
    history = engine.get_history("c1")
    assert [message["role"] for message in history["messages"]] == ["assistant"]
    assert engine.get_history("c1")["context"] == {}


def test_official_contact_details_are_shared_with_prototype_caveat(engine) -> None:
    result = engine.handle("c2", "What is your phone number?")

    assert "+91 8291218468" in result["response"]
    assert "cannot place calls" in result["response"].casefold() or "prototype" in result["response"].casefold()


def test_location_uses_official_address_with_caveat(engine) -> None:
    result = engine.handle("c3", "Where are you located?")

    assert "LBS Road" in result["response"]
    assert "Bhandup West" in result["response"]
    assert "confirm" in result["response"].casefold()


def test_opening_hours_have_caveat(engine) -> None:
    result = engine.handle("c4", "What time are you open?")

    response = result["response"].casefold()
    assert "10:30" in response
    assert "sunday" in response
    assert "confirm" in response


def test_pricing_is_not_invented(engine) -> None:
    result = engine.handle("c5", "How much is a Bali package?")

    response = result["response"].casefold()
    assert "no package prices" in response or "confirm" in response
    assert "₹" not in result["response"]
    assert "booking is confirmed" not in response


def test_handoff_request_gets_truthful_limitation(engine) -> None:
    result = engine.handle("c6", "Can you connect me to a human agent?")

    response = result["response"].casefold()
    assert "cannot transfer" in response or "can't transfer" in response
    assert "+91 8291218468" in result["response"]
    assert "someone will call" not in response


def test_context_is_retained_for_one_client(engine) -> None:
    engine.handle("c7", "I want to go to Dubai in December")
    result = engine.handle("c7", "There will be 2 adults")

    response = result["response"].casefold()
    assert "dubai" in response
    assert "2" in result["response"] or "two" in response
