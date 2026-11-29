"""Answer natural-language questions about a food's nutrition.

Every answer is grounded in the nutrition table. A rule-based parser handles the
common question types; if OPENAI_API_KEY is set, an LLM rewrites the answer
using only those same facts, and the rule-based answer is the fallback.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import Food
from .nutrition import scale_nutrition

log = logging.getLogger(__name__)

NUTRIENTS = {
    "calories": ("calories", "kcal", ["calorie", "kcal", "energy"]),
    "protein_g": ("protein", "g", ["protein"]),
    "fat_g": ("fat", "g", ["fat", "grease", "greasy"]),
    "carbs_g": ("carbohydrates", "g", ["carb", "carbohydrate", "starch"]),
    "fiber_g": ("fiber", "g", ["fiber", "fibre"]),
    "sugar_g": ("sugar", "g", ["sugar", "sweet"]),
    "sodium_mg": ("sodium", "mg", ["sodium", "salt", "salty"]),
}

ALLERGENS = {
    "gluten": ["gluten", "wheat", "celiac", "coeliac"],
    "dairy": ["dairy", "milk", "lactose", "cheese", "cream"],
    "egg": ["egg"],
    "nuts": ["nut", "peanut", "almond", "walnut", "pistachio"],
    "shellfish": ["shellfish", "shrimp", "crab", "lobster", "clam", "oyster", "mussel"],
    "fish": ["fish", "seafood"],
    "soy": ["soy", "soya", "tofu"],
}


@dataclass
class Answer:
    text: str
    intent: str
    source: str  # "rules" or "llm"
    grams: float


def _has_word(q: str, stems: list[str]) -> bool:
    return any(re.search(rf"\b{re.escape(s)}", q) for s in stems)


def _parse_grams(q: str, food: Food, default: float) -> float:
    if m := re.search(r"(\d+(?:\.\d+)?)\s*(?:g|grams?)\b", q):
        return float(m.group(1))
    if m := re.search(r"(\d+(?:\.\d+)?)\s*servings?\b", q):
        return float(m.group(1)) * food.serving_g
    if re.search(r"\b(a|one|per)\s+serving\b", q):
        return food.serving_g
    if re.search(r"\b100\s*g\b|per\s+100", q):
        return 100.0
    return default


def _find_other_food(db: Session, q: str, food: Food) -> Food | None:
    for other in db.scalars(select(Food).where(Food.id != food.id)):
        names = {other.name.replace("_", " "), other.display_name.lower()}
        if other.name.endswith("s"):
            names.add(other.name.replace("_", " ")[:-1])
        if any(n in q for n in names):
            return other
    return None


def classify_intent(q: str) -> str:
    if _has_word(q, ["compare", "versus", "vs", "than"]):
        return "comparison"
    if _has_word(q, ["vegan", "vegetarian", "meat"]):
        return "diet"
    if any(_has_word(q, stems) for stems in ALLERGENS.values()) or _has_word(q, ["allerg", "contain"]):
        return "allergen"
    if any(_has_word(q, stems) for _, _, stems in NUTRIENTS.values()) or _has_word(q, ["nutrition", "macro"]):
        return "nutrient"
    if _has_word(q, ["healthy", "health", "diet", "good for", "bad for", "lose weight"]):
        return "healthiness"
    if _has_word(q, ["portion", "serving", "weigh", "how much", "how big", "size"]):
        return "portion"
    return "summary"


def _fmt(value: float, unit: str) -> str:
    return f"{value:.0f} {unit}" if unit in ("kcal", "mg") else f"{value:.1f} {unit}"


def rule_answer(db: Session, question: str, food: Food, grams: float) -> Answer:
    q = question.lower()
    grams = _parse_grams(q, food, grams)
    n = scale_nutrition(food, grams)
    intent = classify_intent(q)
    name = food.display_name.lower()
    amount = f"{grams:.0f} g of {name}"

    if intent == "comparison":
        other = _find_other_food(db, q, food)
        if other is None:
            intent = "nutrient"  # fall through to the nutrient answer
        else:
            o = scale_nutrition(other, grams)
            lines = [
                f"Per {grams:.0f} g: {name} has {_fmt(n['calories'], 'kcal')} vs "
                f"{_fmt(o['calories'], 'kcal')} for {other.display_name.lower()}.",
                f"Protein {_fmt(n['protein_g'], 'g')} vs {_fmt(o['protein_g'], 'g')}, "
                f"fat {_fmt(n['fat_g'], 'g')} vs {_fmt(o['fat_g'], 'g')}, "
                f"sugar {_fmt(n['sugar_g'], 'g')} vs {_fmt(o['sugar_g'], 'g')}.",
            ]
            return Answer(" ".join(lines), "comparison", "rules", grams)

    if intent == "diet":
        contains_animal = {"dairy", "egg"} & set(food.allergen_list)
        if "vegan" in q:
            if not food.vegetarian:
                text = f"No. {food.display_name} is usually made with meat or fish."
            elif contains_animal:
                animal = ", ".join(sorted(contains_animal))
                text = f"Usually not. {food.display_name} is typically vegetarian but contains {animal}."
            else:
                text = f"{food.display_name} is often vegan, but recipes vary, so check the ingredients."
        else:
            text = (
                f"{food.display_name} is typically vegetarian."
                if food.vegetarian
                else f"{food.display_name} usually contains meat or fish, so it isn't vegetarian."
            )
        return Answer(text, "diet", "rules", grams)

    if intent == "allergen":
        asked = [a for a, stems in ALLERGENS.items() if _has_word(q, stems)]
        present = food.allergen_list
        if asked:
            parts = [
                f"{food.display_name} typically {'contains' if a in present else 'does not contain'} {a}" for a in asked
            ]
            text = "; ".join(parts) + ". Recipes vary, so confirm with whoever made it."
        elif present:
            text = f"{food.display_name} commonly contains: {', '.join(present)}."
        else:
            text = f"{food.display_name} doesn't commonly contain the major allergens we track."
        return Answer(text, "allergen", "rules", grams)

    if intent == "nutrient":
        asked = [k for k, (_, _, stems) in NUTRIENTS.items() if _has_word(q, stems)]
        if not asked:
            asked = ["calories", "protein_g", "fat_g", "carbs_g"]
        parts = [f"{_fmt(n[k], NUTRIENTS[k][1])} of {NUTRIENTS[k][0]}" for k in asked]
        if asked == ["calories"]:
            text = f"About {_fmt(n['calories'], 'kcal')} in {amount}."
        else:
            text = f"{amount.capitalize()} has about " + ", ".join(parts) + "."
        return Answer(text, "nutrient", "rules", grams)

    if intent == "healthiness":
        notes = []
        if food.calories >= 300:
            notes.append("it's calorie-dense")
        if food.sugar_g >= 15:
            notes.append("it's high in sugar")
        if food.sodium_mg >= 500:
            notes.append("it's high in sodium")
        if food.fat_g >= 17:
            notes.append("it's high in fat")
        good = []
        if food.protein_g >= 15:
            good.append("it's a good source of protein")
        if food.fiber_g >= 4:
            good.append("it has a lot of fiber")
        text = f"{amount.capitalize()} is about {_fmt(n['calories'], 'kcal')}."
        if good:
            text += " On the plus side, " + " and ".join(good) + "."
        if notes:
            text += " Watch out: " + ", ".join(notes) + " (per 100 g)."
        if not good and not notes:
            text += " It's moderate on calories, sugar, sodium and fat."
        return Answer(text, "healthiness", "rules", grams)

    if intent == "portion":
        text = (
            f"The estimate for this photo is about {grams:.0f} g. "
            f"A typical serving of {name} is around {food.serving_g:.0f} g."
        )
        return Answer(text, "portion", "rules", grams)

    text = (
        f"{amount.capitalize()}: {_fmt(n['calories'], 'kcal')}, "
        f"{_fmt(n['protein_g'], 'g')} protein, {_fmt(n['fat_g'], 'g')} fat, "
        f"{_fmt(n['carbs_g'], 'g')} carbs."
    )
    return Answer(text, "summary", "rules", grams)


SYSTEM_PROMPT = (
    "You answer questions about the nutrition of one food. Use only the facts in the JSON "
    "you are given; never invent numbers. Values are approximate averages and recipes vary. "
    "Answer in at most three sentences."
)


def llm_answer(question: str, food: Food, grams: float, draft: Answer, api_key: str, model: str) -> Answer:
    from openai import OpenAI

    facts = {
        "food": food.display_name,
        "grams_in_question": draft.grams,
        "nutrition_for_those_grams": scale_nutrition(food, draft.grams),
        "per_100g": scale_nutrition(food, 100),
        "typical_serving_g": food.serving_g,
        "vegetarian": food.vegetarian,
        "common_allergens": food.allergen_list,
        "draft_answer": draft.text,
    }
    client = OpenAI(api_key=api_key, timeout=15)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Facts: {json.dumps(facts)}\n\nQuestion: {question}"},
        ],
        temperature=0.2,
        max_tokens=200,
    )
    text = (resp.choices[0].message.content or "").strip()
    return Answer(text or draft.text, draft.intent, "llm" if text else "rules", draft.grams)


def answer_question(db: Session, question: str, food: Food, grams: float, api_key: str | None, model: str) -> Answer:
    draft = rule_answer(db, question, food, grams)
    if not api_key:
        return draft
    try:
        return llm_answer(question, food, grams, draft, api_key, model)
    except Exception:  # network, auth or rate-limit errors: fall back to the grounded draft
        log.exception("LLM answer failed; using rule-based answer")
        return draft
