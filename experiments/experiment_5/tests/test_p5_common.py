"""Тесты общего кода участника №5."""
import sqlite3

from src.p5_common import check, extract_sql, n_tables, permute_schema

PROMPT = ("Схема базы:\nCREATE TABLE a (x INT);\nCREATE TABLE b (y INT);\nCREATE TABLE c (z INT);\n"
          "\nВопрос: q?\nSQL:")


def test_extract_sql_cuts_tail():
    assert extract_sql(" SELECT 1;\nВопрос: ещё\nSQL: SELECT 2") == "SELECT 1"
    assert extract_sql("```sql\nSELECT a FROM t\n```") == "SELECT a FROM t"
    assert extract_sql(" SELECT a FROM t\n\nмусор") == "SELECT a FROM t"


def test_permutations_keep_tables_and_question():
    for mode, seed in [("original", 0), ("reversed", 0), ("shuffle", 1), ("shuffle", 2)]:
        p = permute_schema(PROMPT, mode, seed)
        assert sorted(p.splitlines()) == sorted(PROMPT.splitlines())
        assert p.endswith("\nВопрос: q?\nSQL:")
        assert n_tables(p) == 3
    assert permute_schema(PROMPT, "reversed").index("TABLE c") < permute_schema(PROMPT, "reversed").index("TABLE a")
    assert permute_schema(PROMPT, "shuffle", 1) != PROMPT


def test_check_execution(tmp_path):
    db = tmp_path / "d" / "d.sqlite"
    db.parent.mkdir()
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE t (a INT, b TEXT)")
    con.executemany("INSERT INTO t VALUES (?, ?)", [(1, "x"), (2, "y")])
    con.execute("INSERT INTO t VALUES (3, CAST(X'FF61' AS TEXT))")  # битая кодировка как в wta_1
    con.commit()
    con.close()
    assert check(db, "select a from t where a > 1", "SELECT a FROM t WHERE a >= 2")["exec_match"]
    assert not check(db, "select a from t order by a desc", "select a from t order by a")["exec_match"]
    assert check(db, "select b from t", "select b from t")["exec_match"]
    assert check(db, "select nope from t", "select a from t")["error"].startswith("no such column")
