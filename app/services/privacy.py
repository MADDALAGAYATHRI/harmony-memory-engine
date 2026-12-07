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
from app.services.attribution import normalise, quote_in
from app.services.phrasing import said_as_request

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
    # Allergies and intolerances count too. A character's allergy in a story
    # memory is blocked with them; the prompt tells the model to leave
    # characters' health out of project memories, so that should be rare.
    Sensitivity.HEALTH: re.compile(
        r"\b(diabetes|diabetic|diagnosed|diagnosis|medication|medicine|insulin|metformin|"
        r"blood sugar|glucose|prescription|therapy|therapist|depression|anxiety|"
        r"pregnant|pregnancy|cancer|surgery|disorder|chronic|injury|injured|blood pressure|"
        r"allergy|allergies|allergic|anaphyla\w*|epipen|intolerance|intolerances|intolerant|"
        r"coeliac|celiac|asthma|asthmatic|inhaler|eczema|epilepsy|epileptic|seizures?|"
        r"migraines?|adhd|autism|autistic|ibs|crohn'?s|arthritis|hypertension|cholesterol)\b",
        re.IGNORECASE,
    ),
}

NEVER_STORED = (Sensitivity.CHILD, Sensitivity.MONEY, Sensitivity.RELIGION)

# The user has to ask: "please remember this", "keep that in mind", ... said
# as a request (said_as_request), so "I never remember to check my sugar" or
# "I don't remember my dose" is not consent.
_CONSENT = re.compile(
    r"\b(remember|keep (this|that|it) in mind|take (this|that|it) into account|"
    r"(save|store|note) (this|that|it)( down)?|make a note of (this|that|it)|"
    r"don'?t forget (this|that|it))\b",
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
    if not consent_quote or not quote_in(consent_quote, user_texts):
        return False
    # Judge the ask where the user wrote it, not in the quote: "remember to
    # check my sugar" cut out of "I never remember to check my sugar" is no ask.
    needle = normalise(consent_quote)
    for text in user_texts:
        text = text.replace("’", "'")
        if needle not in normalise(text):
            continue
        for match in _CONSENT.finditer(text):
            if said_as_request(text, match.start()) and normalise(match.group()) in needle:
                return True
    return False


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
