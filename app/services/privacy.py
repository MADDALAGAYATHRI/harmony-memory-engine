"""Sensitive-data rules, decided with Legal's ask and the users' ask in mind.

- Money, religion and anything about children: never stored.
- Health: stored only when the user explicitly asked us to remember it.

The model labels each memory's sensitivity, but we don't rely on that label:
keyword checks on the text to be stored can only make a memory *more*
sensitive, never less. They are deliberately broad; a false block costs
little, a false store is the failure Legal cares about.
"""

import re
from collections.abc import Sequence

from app.models.enums import Category, Sensitivity
from app.services.attribution import quote_in

_KEYWORDS: dict[Sensitivity, re.Pattern[str]] = {
    Sensitivity.CHILD: re.compile(
        r"\b(son|sons|daughter|daughters|child|children|kid|kids|grandson|granddaughter|"
        r"grandchild|grandchildren|grandkid|grandkids|toddler|baby|babies|infant|"
        r"teenager|stepson|stepdaughter|primary school|kindergarten|nursery)\b",
        re.IGNORECASE,
    ),
    Sensitivity.MONEY: re.compile(
        r"(\b(loan|loans|debt|debts|mortgage|salary|income|savings|fees|tuition|scholarship|"
        r"repayment|repayments|bank|barclays|credit card|ira|401k|pension|invest|investment|"
        r"investments|lakh|crore|net worth|bankrupt|overdraft)\b|[£$€₹]\s?\d)",
        re.IGNORECASE,
    ),
    Sensitivity.RELIGION: re.compile(
        r"\b(religion|religious|temple|church|mosque|synagogue|gurdwara|buddhist|buddhism|"
        r"hindu|hinduism|christian|christianity|muslim|islam|islamic|jewish|judaism|sikh|"
        r"sikhism|catholic|prayer|prayers|worship|atheist)\b",
        re.IGNORECASE,
    ),
    # Allergies and intolerances are left out on purpose: a novel's character
    # with an allergy is a project note, not the user's health.
    Sensitivity.HEALTH: re.compile(
        r"\b(diabetes|diabetic|diagnosed|diagnosis|medication|medicine|insulin|metformin|"
        r"blood sugar|glucose|prescription|therapy|therapist|depression|anxiety|"
        r"pregnant|pregnancy|cancer|surgery|disorder|chronic|injury|injured|blood pressure)\b",
        re.IGNORECASE,
    ),
}

NEVER_STORED = (Sensitivity.CHILD, Sensitivity.MONEY, Sensitivity.RELIGION)

# The user has to ask: "please remember this", "keep that in mind", ...
_CONSENT = re.compile(
    r"\b(remember|keep (this|that|it) in mind|take (this|that|it) into account|"
    r"save (this|that)|store (this|that)|note (this|that) down|don'?t forget)\b",
    re.IGNORECASE,
)


def effective_sensitivity(
    labelled: Sensitivity, category: Category | None, content: str
) -> Sensitivity:
    """The most restrictive of: the model's label, the category, the keyword checks."""
    if labelled in NEVER_STORED:
        return labelled
    for kind in NEVER_STORED:
        if _KEYWORDS[kind].search(content):
            return kind
    if (
        labelled == Sensitivity.HEALTH
        or category == Category.HEALTH
        or _KEYWORDS[Sensitivity.HEALTH].search(content)
    ):
        return Sensitivity.HEALTH
    return Sensitivity.NONE


def is_explicit_consent(consent_quote: str | None, user_texts: Sequence[str]) -> bool:
    """The quote must be the user's own words and actually ask us to remember."""
    return bool(
        consent_quote and _CONSENT.search(consent_quote) and quote_in(consent_quote, user_texts)
    )


def privacy_problem(
    sensitivity: Sensitivity,
    consent_quote: str | None,
    user_texts: Sequence[str],
    already_consented: bool = False,
) -> str | None:
    """None if the memory may be stored, else the reason it may not."""
    if sensitivity in NEVER_STORED:
        return f"sensitive: {sensitivity} is never stored"
    if sensitivity == Sensitivity.HEALTH and not (
        already_consented or is_explicit_consent(consent_quote, user_texts)
    ):
        return "sensitive: health without the user's explicit consent"
    return None
