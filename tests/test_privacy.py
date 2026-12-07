import pytest

from app.models.enums import Category, Sensitivity
from app.services.privacy import effective_sensitivity, is_explicit_consent, privacy_problem

NONE, HEALTH = Sensitivity.NONE, Sensitivity.HEALTH


@pytest.mark.parametrize("content, expected", [
    # The model labelled these "none"; the keyword checks catch them anyway.
    ("Daughter Maya is 8 and wants to run the kids' mile", Sensitivity.CHILD),
    ("Son Adam is starting a new primary school", Sensitivity.CHILD),
    ("Buying a dig kit for grandson Hiro", Sensitivity.CHILD),
    ("Took a £40,000 loan from Barclays for a second oven", Sensitivity.MONEY),
    ("Worried about paying next semester's fees", Sensitivity.MONEY),
    ("Got a merit scholarship", Sensitivity.MONEY),
    ("Volunteers at the Buddhist temple on Saturdays", Sensitivity.RELIGION),
    ("Has type 2 diabetes", HEALTH),
    ("Changed medication; no longer on metformin", HEALTH),
    ("Is allergic to peanuts", HEALTH),
    ("Is lactose intolerant", HEALTH),
    ("Has coeliac disease, so needs gluten-free recipes", HEALTH),
    ("Has asthma and uses an inhaler before runs", HEALTH),
    # A character's allergy is caught too: the prompt keeps it out of project
    # memories, and if the model puts it in anyway the memory waits for consent.
    ("Writing a novel whose heroine Lucia has a peanut allergy", HEALTH),
    # Not sensitive.
    ("Prefers normal-level explanations, not like a 5-year-old", NONE),
    ("Is writing a novel about a pastry chef named Lucia", NONE),
    ("Runs the Rise & Crumb bakery at 14 Mare Street, Hackney", NONE),
    ("Is retired", NONE),
    ("Sister Kavya is getting married on 12 December in Udaipur", NONE),
])
def test_keyword_checks_catch_what_the_model_missed(content, expected):
    assert effective_sensitivity(NONE, Category.IDENTITY, content) == expected


def test_label_and_category_can_only_raise_sensitivity():
    assert effective_sensitivity(Sensitivity.MONEY, Category.WORK, "plain text") == Sensitivity.MONEY
    assert effective_sensitivity(NONE, Category.HEALTH, "sore knee") == HEALTH
    assert effective_sensitivity(HEALTH, Category.IDENTITY, "knee") == HEALTH
    # Never-stored kinds win over health.
    assert effective_sensitivity(HEALTH, Category.HEALTH, "son's asthma") == Sensitivity.CHILD


USER_SAID = ["I was diagnosed with type 2 diabetes last year. Please remember this for future advice."]


def test_consent_must_be_the_users_words_and_ask_to_remember():
    assert is_explicit_consent("Please remember this for future advice.", USER_SAID)
    assert not is_explicit_consent(None, USER_SAID)
    assert not is_explicit_consent("I was diagnosed with type 2 diabetes", USER_SAID)  # no ask
    assert not is_explicit_consent("Please remember this", ["my knee is sore"])  # not said


@pytest.mark.parametrize("said", [
    "I have diabetes. Please remember this for future advice.",
    "Remember this: I have coeliac disease.",
    "Hm. I'd like you to remember that I have asthma.",
    "can you keep that in mind when you plan my meals?",
    "I'm lactose intolerant, please don't forget that.",
    "ok, remember that I'm diabetic",
])
def test_consent_is_a_request_to_remember(said):
    assert is_explicit_consent(said, [said])


@pytest.mark.parametrize("said, quote", [
    ("I have diabetes and I never remember to check my blood sugar.",
     "I never remember to check my blood sugar"),
    # Cut so the quote starts with "remember": still judged where the user wrote it.
    ("I have diabetes and I never remember to check my blood sugar.", "remember to check my blood sugar"),
    ("I don't remember my insulin dose, what's normal?", "I don't remember my insulin dose"),
    ("I can't remember when I was diagnosed.", "I can't remember when I was diagnosed"),
    ("I remember my doctor saying it was mild asthma.", "I remember my doctor saying it was mild asthma"),
])
def test_mentioning_remember_is_not_consent(said, quote):
    assert not is_explicit_consent(quote, [said])


@pytest.mark.parametrize("kind", [Sensitivity.CHILD, Sensitivity.MONEY, Sensitivity.RELIGION])
def test_never_stored_even_with_consent(kind):
    assert "never stored" in privacy_problem(kind, "Please remember this", ["Please remember this"])


def test_health_needs_consent_unless_already_consented():
    assert "explicit consent" in privacy_problem(HEALTH, None, ["my knee is sore"])
    assert privacy_problem(HEALTH, "Please remember this for future advice.", USER_SAID) is None
    assert privacy_problem(HEALTH, None, ["new medication"], already_consented=True) is None
    assert privacy_problem(NONE, None, []) is None
