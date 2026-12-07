"""Is a phrase said as a request to the assistant, or just mentioned?

"Forget my job search" and "please remember this" are requests. "I forget the
name of that cafe" and "I never remember to check my sugar" are not. Both
forget detection and health consent need that difference.

A phrase counts as a request when it starts its sentence or clause, or comes after
words that only lead into a request ("ok", "please", "can you",
"I'd like you to"). Anything else before it ("I", "I always", "don't",
"I can't") means the user is talking, not asking.
"""

import re

_LEAD_WORDS = (
    r"ok|okay|oh|and|also|hey|hi|actually|so|um+|uh+|hm+|wait|sorry|right|alright|"
    r"yes|yeah|no|well|btw|by the way|one more thing|just|please|pls|kindly|"
    r"(?:can|could|would|will) you|"
    r"i (?:want|need|would like) you to|i'd like you to|"
    r"go ahead and|make sure (?:you|to)"
)
_REQUEST_LEAD = re.compile(rf"^(?:(?:{_LEAD_WORDS})[\s,!-]+)*$", re.IGNORECASE)
# A request can start a sentence or a clause: "I'm lactose intolerant, please
# don't forget that."
_SENTENCE_START = re.compile(r"[.!?\n,;:]|\s[-–—]\s")


def said_as_request(text: str, start: int) -> bool:
    """True if the phrase at text[start:] is asked of the assistant, not just mentioned."""
    before = text[:start].replace("’", "'")
    breaks = [m.end() for m in _SENTENCE_START.finditer(before)]
    lead = before[breaks[-1] if breaks else 0:].lstrip()
    return bool(_REQUEST_LEAD.match(lead))
