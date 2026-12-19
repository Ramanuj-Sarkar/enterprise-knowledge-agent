"""Map company mentions in a question to the ticker used in the index."""

import re

# ticker -> names a user might write (matched case-insensitively, whole word).
# The ticker itself is matched case-sensitively so "ge" or "ko" in prose don't hit.
COMPANY_ALIASES: dict[str, list[str]] = {
    "AAPL": ["Apple"],
    "MSFT": ["Microsoft"],
    "GOOGL": ["Google", "Alphabet"],
    "AMZN": ["Amazon"],
    "META": ["Meta Platforms", "Facebook"],
    "JPM": ["JPMorgan", "JP Morgan", "Chase"],
    "BAC": ["Bank of America"],
    "GS": ["Goldman Sachs", "Goldman"],
    "JNJ": ["Johnson & Johnson", "Johnson and Johnson"],
    "PFE": ["Pfizer"],
    "UNH": ["UnitedHealth"],
    "XOM": ["Exxon", "ExxonMobil", "Exxon Mobil"],
    "CVX": ["Chevron"],
    "WMT": ["Walmart"],
    "PG": ["Procter & Gamble", "Procter and Gamble"],
    "KO": ["Coca-Cola", "Coca Cola"],
    "BA": ["Boeing"],
    "CAT": ["Caterpillar"],
    "GE": ["General Electric"],
    "DIS": ["Disney"],
    "NFLX": ["Netflix"],
}


def detect_tickers(question: str) -> set[str]:
    found = set()
    for ticker, names in COMPANY_ALIASES.items():
        if re.search(rf"\b{ticker}\b", question):
            found.add(ticker)
            continue
        for name in names:
            if re.search(rf"(?<!\w){re.escape(name)}(?:'s)?(?!\w)", question, re.IGNORECASE):
                found.add(ticker)
                break
    return found


def detect_ticker(question: str) -> str | None:
    """The single company a question is about, or None if it names none or several
    (comparisons need chunks from more than one company, so we don't filter)."""
    found = detect_tickers(question)
    return next(iter(found)) if len(found) == 1 else None
