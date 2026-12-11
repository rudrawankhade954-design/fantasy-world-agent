from __future__ import annotations

from app.Services.knowledge import load_evidence_ledger, load_knowledge, load_sources


def test_profile_loads_verified_business_identity() -> None:
    profile = load_knowledge()

    assert profile.name == "Fantasy World"
    assert profile.website == "https://fantasyworld.co.in"
    assert "reviewed" in profile.website_status.casefold()

    location = profile.fact("location")
    assert location is not None
    assert "Bhandup West" in location.value
    assert location.safe_to_state is True


def test_every_fact_has_provenance_and_a_source_date() -> None:
    profile = load_knowledge()

    assert profile.facts
    for fact in profile.facts:
        assert fact.key, "fact key missing"
        assert fact.value, fact.key
        assert fact.confidence, fact.key
        assert fact.source_url and fact.source_url.startswith("https://fantasyworld.co.in"), fact.key
        assert fact.source_date == "2026-12-11", fact.key
        assert isinstance(fact.safe_to_state, bool)


def test_contact_and_hours_facts_are_safe_to_state() -> None:
    profile = load_knowledge()

    for key in ("phone", "phone_alt", "whatsapp", "location", "hours", "services", "booking", "pricing"):
        fact = profile.fact(key)
        assert fact is not None, key
        assert fact.safe_to_state is True, key

    phone = profile.fact("phone")
    assert phone is not None
    assert "+91 8291218468" in phone.value


def test_services_cover_domestic_and_international_tours() -> None:
    profile = load_knowledge()

    services = profile.fact("services")
    destinations = profile.fact("destinations")
    assert services is not None
    assert destinations is not None
    joined = (services.value + " " + destinations.value).casefold()
    for term in ("domestic", "international", "vietnam", "goa", "kashmir"):
        assert term in joined, term


def test_unknown_topics_cover_live_and_sensitive_claims() -> None:
    profile = load_knowledge()
    joined = " ".join(profile.unknown_topics).casefold()

    for term in ("price", "availability", "visa", "refund", "booking", "handoff"):
        assert term in joined, term


def test_sources_are_official_and_dated() -> None:
    sources = load_sources()

    assert len(sources) >= 10
    assert all(source["source"].startswith("https://fantasyworld.co.in") for source in sources)
    assert all("2026-12-11" in source.get("fetched", "2026-12-11") for source in sources)


def test_evidence_ledger_has_official_sources_and_conservative_flags() -> None:
    ledger = load_evidence_ledger()

    assert ledger
    for entry in ledger:
        assert entry["source"].startswith("https://fantasyworld.co.in")
        assert entry["status"] == "verified"
        assert entry["safe_to_state"] is True
