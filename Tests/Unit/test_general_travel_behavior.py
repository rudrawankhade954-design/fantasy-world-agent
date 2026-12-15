"""Regression tests for concise, general-travel conversation behavior for Fantasy World."""

from __future__ import annotations

import re

import pytest

from app.Core.memory_store import InMemoryConversationStore
from app.Services.ai_provider import AIProvider, GroqAIProvider, MockAIProvider
from app.Services.conversation_engine import (
    FantasyWorldConversationEngine,
    detect_intent,
    extract_context,
)
from app.Services.knowledge import load_knowledge


def mock_engine() -> FantasyWorldConversationEngine:
    return FantasyWorldConversationEngine(
        store=InMemoryConversationStore(), provider=MockAIProvider()
    )


def sentence_count(text: str) -> int:
    return len([part for part in re.split(r"[.!?]+(?:\s|$)", text.strip()) if part])


def test_system_prompt_is_a_general_travel_agency_prompt() -> None:
    prompt = GroqAIProvider._system_prompt(load_knowledge())

    for term in ("escorted tours", "tailored travel packages", "Mumbai", "2019"):
        assert term in prompt

    assert "general travel assistant" in prompt
    assert "You may discuss travel to any destination worldwide" in prompt
    assert "Do not say Fantasy World only covers certain destinations" in prompt
    assert "prototype demonstration" in prompt


def test_system_prompt_requests_short_conversational_replies() -> None:
    prompt = GroqAIProvider._system_prompt(load_knowledge())

    assert "default to 2-5 sentences" in prompt
    assert "at most one useful follow-up question" in prompt
    assert "full itinerary" in prompt
    assert "packing list" in prompt
    assert "visa guide" in prompt
    assert "unless the" in prompt
    assert "Avoid headings" in prompt


def test_system_prompt_forbids_outdated_or_unverified_advice() -> None:
    prompt = GroqAIProvider._system_prompt(load_knowledge())

    assert "Do not mention COVID-19" in prompt
    assert "pandemic requirements by default" in prompt
    assert "Do not state visa, entry or health requirements as current" in prompt
    assert "reliable, up-to-date source" in prompt


def test_hi_gets_a_short_natural_greeting() -> None:
    result = mock_engine().handle("greeting-client", "Hi")
    response = result["response"]

    assert "prototype assistant" in response.casefold()
    assert "WhatsApp is disconnected" in response
    assert "no customer data is written to disk" in response.casefold()
    assert "Where would you like to go" in response
    assert sentence_count(response) <= 5
    assert "COVID" not in response.casefold()


def test_visible_greetings_do_not_use_a_religious_salaam() -> None:
    mock_reply = MockAIProvider().generate(
        "Hi", "greeting", {}, load_knowledge(), "initial"
    )

    assert "assalamu alaikum" not in mock_reply.casefold()
    assert "assalamu alaikum" not in AIProvider.NEW_CONVERSATION_MESSAGE.casefold()


@pytest.mark.parametrize(
    ("message", "expected_detail"),
    [
        ("I want to visit Bali in March", "Bali"),
        ("Can you help with a Maldives trip for 2 people?", "Maldives"),
        ("Do you have a Disney World holiday? What is the price?", "Disney World"),
        ("I want to visit Japan next year", "Japan"),
    ],
)
def test_general_destinations_are_handled_conversationally(
    message: str, expected_detail: str
) -> None:
    result = mock_engine().handle("travel-" + expected_detail, message)
    response = result["response"]

    assert expected_detail in response
    assert "Fantasy World may be able to plan this trip" in response
    assert result["intent"] in {"packages", "booking"}
    assert "COVID" not in response.casefold()
    assert sentence_count(response) <= 5


def test_general_destination_context_is_extracted() -> None:
    assert extract_context("I want to visit Bali in March")["destination"] == "Bali"
    assert (
        extract_context("Can you help with a Maldives trip for 2 people?")["destination"]
        == "Maldives"
    )
    assert (
        extract_context("Do you have a Disney World holiday?")["destination"]
        == "Disney World"
    )
    assert detect_intent("I want to visit Bali in March") == "packages"
    assert detect_intent("Can you help with a Maldives trip for 2 people?") == "packages"


def test_maldives_price_question_invents_nothing() -> None:
    result = mock_engine().handle(
        "price-client", "Do you have a Maldives package? What is the price?"
    )
    response = result["response"]

    assert "£" not in response
    assert "$" not in response
    assert "price" in response.casefold()
    assert "confirm them for you" in response.casefold()
    assert "available at" not in response.casefold()


def test_appointment_request_is_not_a_booking_claim() -> None:
    result = mock_engine().handle(
        "appointment-client", "I'd like to book an appointment at the shop tomorrow."
    )
    response = result["response"]

    assert result["intent"] == "appointments"
    assert "does not list appointment booking" in response.casefold()
    assert "+91 8291218468" in response


def test_insurance_question_does_not_invent_a_policy() -> None:
    result = mock_engine().handle("insurance-client", "Do you sell travel insurance?")

    assert result["intent"] == "insurance"
    assert "don't have verified information" in result["response"].casefold()
    assert "confirm directly with fantasy world" in result["response"].casefold()


def test_cruise_request_mentions_the_cruise_not_another_service() -> None:
    result = mock_engine().handle("cruise-client", "I want a Caribbean cruise in March.")
    response = result["response"]

    assert result["intent"] == "packages"
    assert "caribbean" in response.casefold()
    assert "cruise" in result["context"]["interest"].casefold()
    assert "cab" not in response.casefold()


def test_default_responses_avoid_covid_and_long_checklists() -> None:
    engine = mock_engine()
    prompts = [
        "Hi",
        "I want to visit Bali in March",
        "Can you help with a Maldives trip for 2 people?",
        "Do you have a Disney World holiday? What is the price?",
        "I need a Caribbean cruise in March.",
    ]
    responses = [
        engine.handle(f"check-{index}", text)["response"]
        for index, text in enumerate(prompts)
    ]
    combined = "\n".join(responses).casefold()

    assert "covid" not in combined
    assert "vaccination" not in combined
    assert "cab" not in combined
    assert "\n-" not in combined
    for response in responses:
        assert sentence_count(response) <= 5
        assert len(response.split()) <= 90


def test_follow_up_details_do_not_repeat_questions_already_answered() -> None:
    engine = mock_engine()
    client_id = "disney-follow-up"

    first = engine.handle(client_id, "I want to plan a trip to Disneyland")
    second = engine.handle(client_id, "January")
    third = engine.handle(client_id, "Two travellers")

    first_lower = first["response"].casefold()
    assert "month" in first_lower or "when" in first_lower

    second_lower = second["response"].casefold()
    assert second["intent"] == "packages"
    assert "january" in second_lower
    assert "which travel month" not in second_lower
    assert "how many travellers" in second_lower

    third_lower = third["response"].casefold()
    assert third["intent"] == "packages"
    assert "january" in third_lower
    assert "two travellers" in third_lower
    assert "which travel month" not in third_lower
    assert "how many travellers" not in third_lower
    assert "budget" in third_lower or "preferences" in third_lower
    assert "disney" in third_lower
    assert sentence_count(third["response"]) <= 5


def test_short_detail_reply_continues_the_holiday_conversation() -> None:
    assert detect_intent("January") == "unknown"

    result = mock_engine().handle("detail-only", "January")

    assert result["intent"] == "packages"
    assert result["context"]["dates"] == "January"
    assert "january" in result["response"].casefold()
