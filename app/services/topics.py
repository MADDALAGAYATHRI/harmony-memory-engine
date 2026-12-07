"""Light text matching shared by forgetting and retrieval: no LLM, no embeddings.

- `keywords(text)`: lowercase content words with a crude stem, so "searching"
  matches "search" and "roles" matches "role".
- `topics_of(text)`: the fixed topics a piece of text is about, via keyword lists.
"""

import re

from app.models.enums import Category, Topic

STOPWORDS = frozenset("""
a about after again all also am an and any anything are as at be been before being both
but by can could did do does don dont doing for from get got had has have having he her
here hers him his how i i'd i'll i'm i've if in into is it it's its just know let me more
most my myself no not now of off on once only or other our ours out over own please really
said same say says she should so some such tell than that the their them then there these
they this those through to told too under until up very want wanted was we were what when
where which while who whom why will with would you your yours yourself
forget forgot remember stored store saved save keep delete remove erase everything thing
things stuff anymore don't can't won't didn't isn't that's what's
""".split())

_TOPIC_WORDS: dict[Topic, str] = {
    Topic.FOOD: "food eat eating ate meal meals dinner lunch breakfast recipe recipes cook cooking "
                "cooked diet vegetarian vegan snack snacks cilantro paneer bake baking",
    Topic.FITNESS: "run runs running ran runner marathon training train workout exercise gym mile "
                   "miles km kilometre kilometres kilometer kilometers race pace knee",
    Topic.HEALTH: "health healthy doctor medication medicine diabetes diabetic sugar glucose "
                  "symptom symptoms sick ill pain",
    Topic.WORK: "job jobs work working career company office interview portfolio resume cv role "
                "roles designer design colleague boss coworking",
    Topic.STUDY: "exam exams study studying class classes course semester sem sems assignment "
                 "professor prof dbms lecture notes",
    Topic.TRAVEL: "travel trip pack packing flight hotel visit vacation holiday",
    Topic.FAMILY: "sister brother mom mum dad mother father wife husband partner family wedding "
                  "parents married",
    Topic.WRITING: "write writing novel chapter story book editor speech draft character",
    Topic.BUSINESS: "bakery shop business customers sign hours instagram caption caption oven "
                    "loaf bread",
    Topic.HOME: "move moved moving city live living home apartment flat neighbourhood address",
}


def stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def keywords(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.casefold().replace("’", "'"))
    words = [w.removesuffix("'s") for w in words]  # "Kavya's" -> "kavya"
    return {stem(w) for w in words if w not in STOPWORDS and len(w) > 1}


_STEMMED_TOPIC_WORDS = {topic: keywords(words) for topic, words in _TOPIC_WORDS.items()}

# A memory's category also implies a topic, in case extraction left topics thin.
CATEGORY_TOPICS: dict[str, Topic] = {
    Category.DIET: Topic.FOOD,
    Category.HEALTH: Topic.HEALTH,
    Category.WORK: Topic.WORK,
    Category.STUDY: Topic.STUDY,
    Category.FAMILY: Topic.FAMILY,
    Category.BUSINESS: Topic.BUSINESS,
    Category.LOCATION: Topic.HOME,
}


def topics_of(text: str) -> set[Topic]:
    words = keywords(text)
    return {topic for topic, vocab in _STEMMED_TOPIC_WORDS.items() if words & vocab}
