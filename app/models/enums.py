"""Fixed vocabularies shared by models, schemas and services.

Stored as plain strings in SQLite; these enums are the single source of
allowed values, and Pydantic schemas validate against them.
"""

from enum import StrEnum


class Role(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class ConversationStatus(StrEnum):
    OPEN = "open"            # messages still arriving
    ENDED = "ended"          # waiting for extraction (or for a retry after a failure)
    PROCESSING = "processing"  # claimed by one extraction run; others keep out
    PROCESSED = "processed"  # extraction done, messages deleted
    SKIPPED = "skipped"      # user opted out; nothing extracted, messages deleted


class Category(StrEnum):
    # Always used: how to talk to the user.
    STYLE = "style"
    UNITS = "units"
    LANGUAGE = "language"
    FORMAT = "format"
    EXPLANATION_LEVEL = "explanation_level"
    # Used only when relevant to the message.
    DIET = "diet"
    IDENTITY = "identity"
    LOCATION = "location"
    WORK = "work"
    PROJECT = "project"
    STUDY = "study"  # courses, exams, deadlines for school or university
    FAMILY = "family"
    BUSINESS = "business"
    HEALTH = "health"


ALWAYS_USED_CATEGORIES = frozenset(
    {Category.STYLE, Category.UNITS, Category.LANGUAGE, Category.FORMAT, Category.EXPLANATION_LEVEL}
)


class Slot(StrEnum):
    """Attributes a user can only have one value of; a new value replaces the old."""

    LOCATION = "location"
    UNITS = "units"
    LANGUAGE = "language"
    EXPLANATION_LEVEL = "explanation_level"
    ANSWER_LENGTH = "answer_length"
    FORMAT = "format"
    DIET = "diet"
    BUSINESS_HOURS = "business_hours"


class Sensitivity(StrEnum):
    NONE = "none"
    HEALTH = "health"      # stored only with explicit consent
    MONEY = "money"        # never stored
    RELIGION = "religion"  # never stored
    CHILD = "child"        # never stored


class Topic(StrEnum):
    FOOD = "food"
    FITNESS = "fitness"
    HEALTH = "health"
    WORK = "work"
    STUDY = "study"
    TRAVEL = "travel"
    FAMILY = "family"
    WRITING = "writing"
    BUSINESS = "business"
    HOME = "home"
