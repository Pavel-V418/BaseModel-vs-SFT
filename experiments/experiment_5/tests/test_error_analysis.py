"""Тесты анализатора ошибок (участник №5). Запуск: python -m pytest tests/test_error_analysis.py"""
from src.error_analysis import (SchemaDBCache, canonical, classify, parse_sql,
                                schema_from_prompt, semantic_diff)

PROMPT = (
    "Схема базы:\n"
    "CREATE TABLE singer (Singer_ID INT PRIMARY KEY, Name TEXT, Country TEXT, Age INT);\n"
    "CREATE TABLE concert (concert_ID INT PRIMARY KEY, Year TEXT, Stadium_ID INT);\n"
    "CREATE TABLE singer_in_concert (concert_ID INT, Singer_ID INT, "
    "FOREIGN KEY (Singer_ID) REFERENCES singer(Singer_ID));\n"
    "\nВопрос: q\nSQL:"
)
TEST = {"db_id": "concert_singer", "prompt": PROMPT}


def run(pred, gold, exec_ok=True, exec_match=False):
    rec = {"pred_sql": pred, "gold_sql": gold, "exec_ok": exec_ok, "exec_match": exec_match}
    return classify(rec, TEST, SchemaDBCache())


def test_schema_parsed():
    assert len(schema_from_prompt(PROMPT)) == 3


def test_correct():
    assert run("SELECT 1", "SELECT 1", exec_match=True)["correct"]


def test_no_sql():
    assert run("", "SELECT count(*) FROM singer")["primary"] == "no_sql"


def test_syntax():
    assert run("SELECT name FROM singer WHERE", "SELECT name FROM singer", exec_ok=False)["primary"] == "syntax"


def test_unknown_column():
    r = run("SELECT singer_name FROM singer", "SELECT name FROM singer", exec_ok=False)
    assert r["primary"] == "unknown_column"


def test_unknown_table():
    assert run("SELECT name FROM singers", "SELECT name FROM singer", exec_ok=False)["primary"] == "unknown_table"


def test_unknown_function():
    r = run("SELECT YEAR(Year) FROM concert", "SELECT Year FROM concert", exec_ok=False)
    assert r["primary"] == "unknown_function"


def test_join_missing():
    gold = ("SELECT T1.name FROM singer AS T1 JOIN singer_in_concert AS T2 "
            "ON T1.singer_id = T2.singer_id")
    assert run("SELECT name FROM singer", gold)["primary"] == "join"


def test_join_wrong_condition():
    gold = "SELECT T1.name FROM singer AS T1 JOIN singer_in_concert AS T2 ON T1.singer_id = T2.singer_id"
    pred = "SELECT T1.name FROM singer AS T1 JOIN singer_in_concert AS T2 ON T1.singer_id = T2.concert_id"
    assert run(pred, gold)["primary"] == "join"


def test_where_value_case_matters():
    r = run("SELECT name FROM singer WHERE country = 'france'", "SELECT name FROM singer WHERE country = 'France'")
    assert r["primary"] == "where"


def test_aggregate():
    assert run("SELECT count(age) FROM singer", "SELECT avg(age) FROM singer")["primary"] == "aggregate"


def test_select_columns():
    assert run("SELECT name, age FROM singer", "SELECT name FROM singer")["primary"] == "select"


def test_order_limit():
    r = run("SELECT name FROM singer ORDER BY age DESC LIMIT 1", "SELECT name FROM singer ORDER BY age LIMIT 1")
    assert r["primary"] == "order_limit"


def test_column_order_is_metric_artifact():
    assert run("SELECT age, name FROM singer", "SELECT name , age FROM singer")["primary"] == "column_order"


def test_same_sql_is_eval_artifact():
    r = run("select NAME from Singer order by age asc;", "SELECT name FROM singer ORDER BY age", exec_ok=False)
    assert r["primary"] == "eval_artifact"


def test_aliases_resolved():
    a = parse_sql("SELECT T1.name FROM singer AS T1 JOIN concert AS T2 ON T1.singer_id = T2.stadium_id")
    b = parse_sql("SELECT s.name FROM singer s JOIN concert c ON s.singer_id = c.stadium_id")
    assert semantic_diff(a, b) == []


def test_canonical_ignores_case_and_spaces():
    assert canonical("SELECT  count(*) FROM singer ;") == canonical("select COUNT(*) from Singer")


def test_different_table_prefix_is_not_artifact():
    gold = "SELECT T1.name FROM singer AS T1 JOIN singer_in_concert AS T2 ON T1.singer_id = T2.singer_id"
    pred = "SELECT T2.name FROM singer AS T1 JOIN singer_in_concert AS T2 ON T1.singer_id = T2.singer_id"
    assert run(pred, gold)["primary"] != "eval_artifact"


def test_unknown_column_kind():
    r = run("SELECT Year FROM singer", "SELECT name FROM singer", exec_ok=False)
    assert r["primary"] == "unknown_column" and r["unknown_column_kind"] == "wrong_table"
    r = run("SELECT nickname FROM singer", "SELECT name FROM singer", exec_ok=False)
    assert r["unknown_column_kind"] == "invented"
