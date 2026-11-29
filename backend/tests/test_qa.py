import pytest
from sqlalchemy import select

from app.models import Food
from app.services import qa


@pytest.fixture
def food(db, client):  # `client` makes sure the foods table is seeded
    def get(name):
        return db.scalar(select(Food).where(Food.name == name))

    return get


@pytest.mark.parametrize(
    "question,intent",
    [
        ("How many calories are in this?", "nutrient"),
        ("how much protein", "nutrient"),
        ("Does it contain gluten?", "allergen"),
        ("Is this vegan?", "diet"),
        ("Is it healthier than a salad?", "comparison"),
        ("Is this healthy?", "healthiness"),
        ("How big is this portion?", "portion"),
        ("Tell me about it", "summary"),
    ],
)
def test_intent(question, intent):
    assert qa.classify_intent(question.lower()) == intent


def test_calories_use_requested_grams(db, food):
    pizza = food("pizza")
    a = qa.rule_answer(db, "How many calories in 300g?", pizza, grams=100)
    assert a.grams == 300
    assert f"{pizza.calories * 3:.0f} kcal" in a.text


def test_servings_are_converted_to_grams(db, food):
    pizza = food("pizza")
    a = qa.rule_answer(db, "calories in 2 servings", pizza, grams=50)
    assert a.grams == 2 * pizza.serving_g


def test_allergen_yes_and_no(db, food):
    assert "contains gluten" in qa.rule_answer(db, "any gluten?", food("pizza"), 100).text
    assert "does not contain gluten" in qa.rule_answer(db, "any gluten?", food("steak"), 100).text


def test_vegan_answers(db, food):
    assert qa.rule_answer(db, "is it vegan", food("steak"), 100).text.startswith("No.")
    assert "contains dairy" in qa.rule_answer(db, "is it vegan", food("pizza"), 100).text
    assert "often vegan" in qa.rule_answer(db, "is it vegan", food("edamame"), 100).text


def test_comparison_names_both_foods(db, food):
    a = qa.rule_answer(db, "is this healthier than french fries?", food("caesar_salad"), 100)
    assert a.intent == "comparison"
    assert "french fries" in a.text and "caesar salad" in a.text


def test_llm_failure_falls_back_to_rules(db, food, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("network down")

    monkeypatch.setattr(qa, "llm_answer", boom)
    a = qa.answer_question(db, "calories?", food("pizza"), 100, api_key="sk-test", model="m")
    assert a.source == "rules"
