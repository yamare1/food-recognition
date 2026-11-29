from sqlalchemy import func, select

from app.models import Food
from app.seed import load_rows, seed_foods
from app.services.classifier import FOOD101_CLASSES


def test_csv_covers_all_101_classes_once():
    names = [r["name"] for r in load_rows()]
    assert len(names) == 101 == len(set(names))


def test_csv_values_are_plausible():
    for r in load_rows():
        kcal = float(r["calories"])
        macros_kcal = 4 * float(r["protein_g"]) + 9 * float(r["fat_g"]) + 4 * float(r["carbs_g"])
        # Calories should roughly match the 4/9/4 rule for macros.
        assert abs(kcal - macros_kcal) <= max(35, 0.2 * kcal), r["name"]
        assert float(r["serving_g"]) > 0


def test_seeding_twice_adds_nothing(db, client):
    assert seed_foods(db) == 0
    assert db.scalar(select(func.count(Food.id))) == 101


def test_class_order_is_alphabetical():
    assert FOOD101_CLASSES == sorted(FOOD101_CLASSES)
    assert FOOD101_CLASSES[0] == "apple_pie" and FOOD101_CLASSES[-1] == "waffles"


def test_plain_mysql_url_gets_pymysql_driver():
    from app.config import Settings

    assert Settings(database_url="mysql://u:p@h:3306/d").database_url == "mysql+pymysql://u:p@h:3306/d"
    assert Settings(database_url="mysql+pymysql://u:p@h/d").database_url == "mysql+pymysql://u:p@h/d"
