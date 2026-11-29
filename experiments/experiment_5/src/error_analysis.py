"""Анализ ошибок генерации SQL (участник №5).

Берёт сохранённые предсказания src.evaluate (*_eval.jsonl) и test.jsonl
и относит каждую неправильную генерацию к типам ошибок:

  нет SQL, синтаксическая ошибка, несуществующий столбец, несуществующая
  таблица, неоднозначный столбец, ошибка выполнения,
  JOIN, WHERE, агрегаты/GROUP BY, SELECT-столбцы, ORDER BY/LIMIT,
  вложенность/UNION, прочее.

Модели и Spider-базы не нужны:
  * «невыполнимые» ошибки определяются выполнением предсказанного SQL
    в пустой in-memory SQLite, собранной из CREATE TABLE в промпте.
    Текст ошибки SQLite (no such column / syntax error / ...) даёт тип;
  * для выполнимых, но неверных запросов сравнивается структура
    предсказания и эталона (таблицы и условия JOIN, WHERE, агрегаты,
    SELECT, ORDER BY/LIMIT, подзапросы).

У одного ответа может быть несколько ошибок (multi-label). Кроме того,
каждой ошибке назначается одна основная категория по приоритету
PRIMARY_ORDER — чтобы доли в сумме давали 100%.

Пример:
  python -m src.error_analysis \
      --test data/test.jsonl \
      --run base=results/base_0.5b_zero_eval.jsonl \
      --run sft=results/sft_0.5b_zero_eval.jsonl \
      --out results/error_analysis
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------- категории
CATEGORIES = {
    "no_sql": "Нет SQL в ответе",
    "syntax": "Синтаксическая ошибка",
    "unknown_column": "Несуществующий столбец",
    "unknown_table": "Несуществующая таблица",
    "ambiguous_column": "Неоднозначный столбец (нет префикса таблицы)",
    "unknown_function": "Несуществующая функция (диалект MySQL: YEAR() и т.п.)",
    "runtime": "Другая ошибка выполнения (таймаут, кодировка)",
    "join": "Неправильный JOIN (таблицы / условие соединения)",
    "where": "Неправильный WHERE",
    "aggregate": "Агрегаты / GROUP BY / HAVING",
    "select": "Не те столбцы в SELECT",
    "order_limit": "ORDER BY / LIMIT",
    "nesting": "Подзапросы / UNION / INTERSECT / EXCEPT",
    "column_order": "Те же столбцы в другом порядке (метрика считает ошибкой)",
    "eval_artifact": "SQL совпадает с эталоном, но метрика засчитала ошибку",
    "other": "Прочее (DISTINCT, типы)",
}
SHORT = {
    "no_sql": "Нет SQL", "syntax": "Синтаксис", "unknown_table": "Нет такой таблицы",
    "unknown_column": "Нет такого столбца", "ambiguous_column": "Неоднозначный столбец",
    "unknown_function": "Нет такой функции", "runtime": "Ошибка выполнения",
    "join": "JOIN", "where": "WHERE", "aggregate": "Агрегаты / GROUP BY",
    "select": "Столбцы SELECT", "order_limit": "ORDER BY / LIMIT", "nesting": "Подзапросы / UNION",
    "column_order": "Порядок столбцов*", "other": "Прочее", "eval_artifact": "Совпал с эталоном*",
}
NOT_EXECUTABLE = ["no_sql", "syntax", "unknown_table", "unknown_column",
                  "ambiguous_column", "unknown_function", "runtime"]
SEMANTIC = ["join", "where", "aggregate", "select", "order_limit", "nesting"]
PRIMARY_ORDER = NOT_EXECUTABLE + SEMANTIC + ["column_order", "other", "eval_artifact"]
MODEL_ERRORS = [c for c in PRIMARY_ORDER if c not in ("column_order", "eval_artifact")]
DIFFICULTIES = ["easy", "medium", "hard", "extra"]

# ---------------------------------------------------------------- схема
_SCHEMA_RE = re.compile(r"Схема базы:\s*\n(.*?)\n\s*\nВопрос:", re.S)


def schema_from_prompt(prompt: str) -> list[str]:
    """CREATE TABLE ...; из промпта (по одной строке на таблицу)."""
    m = _SCHEMA_RE.search(prompt)
    block = m.group(1) if m else prompt
    return [ln.strip() for ln in block.splitlines()
            if ln.strip().upper().startswith("CREATE TABLE")]


class SchemaDBCache:
    """Пустые in-memory базы по db_id: только структура таблиц."""

    def __init__(self):
        self._dbs: dict[str, sqlite3.Connection] = {}

    def get(self, db_id: str, create_stmts: list[str]) -> sqlite3.Connection:
        con = self._dbs.get(db_id)
        if con is None:
            con = sqlite3.connect(":memory:")
            for stmt in create_stmts:
                if re.match(r"CREATE TABLE\s+[\"`\[]?sqlite_", stmt, re.I):
                    continue  # служебная таблица SQLite (sqlite_sequence)
                try:
                    con.execute(stmt.rstrip(";"))
                except sqlite3.Error:
                    # пробуем без внешних ключей; если и так нельзя — пропускаем
                    try:
                        con.execute(re.sub(r",\s*FOREIGN KEY.*?\)\s*REFERENCES\s+\w+\s*\([^)]*\)",
                                           "", stmt.rstrip(";"), flags=re.I))
                    except sqlite3.Error:
                        pass
            self._dbs[db_id] = con
        return con


def schema_columns(con: sqlite3.Connection) -> set[str]:
    cols = set()
    for (tb,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
        cols |= {r[1].lower() for r in con.execute(f'PRAGMA table_info("{tb}")').fetchall()}
    return cols


def sqlite_error(con: sqlite3.Connection, sql: str) -> str | None:
    """Ошибка SQLite для запроса на пустой схеме (None — запрос выполним)."""
    try:
        con.execute(sql).fetchall()
        return None
    except sqlite3.Warning as e:  # несколько выражений через ;
        return f"warning: {e}"
    except sqlite3.Error as e:
        return str(e)


def error_type_from_message(msg: str) -> str:
    m = msg.lower()
    if "no such column" in m:
        return "unknown_column"
    if "no such table" in m:
        return "unknown_table"
    if "ambiguous column" in m:
        return "ambiguous_column"
    if ("syntax error" in m or "incomplete input" in m or "unrecognized token" in m
            or "warning" in m or "unterminated" in m):
        return "syntax"
    if "no such function" in m:
        return "unknown_function"
    if "misuse of aggregate" in m or "aggregate functions are not allowed" in m:
        return "aggregate"
    return "runtime"


# ---------------------------------------------------------------- токенизация
_TOKEN_RE = re.compile(r"""
    (?P<str>'(?:[^']|'')*'|"(?:[^"]|"")*")
  | (?P<bt>`[^`]*`|\[[^\]]*\])
  | (?P<num>\d+(?:\.\d+)?)
  | (?P<op><>|!=|>=|<=|==|\|\||[=<>+\-*/%(),.;])
  | (?P<id>[A-Za-z_][A-Za-z_0-9]*)
""", re.X)

AGGS = {"count", "sum", "avg", "min", "max"}
CLAUSE_END = {"where", "group", "having", "order", "limit", "union",
              "intersect", "except", ")", ";"}
SET_OPS = {"union", "intersect", "except"}
NOT_ALIAS = {"where", "join", "on", "group", "order", "limit", "inner", "left", "right",
             "natural", "cross", "outer", "having", "union", "intersect", "except", "select"}


@dataclass
class Tok:
    kind: str   # str/num/op/id
    val: str    # нормализованное значение
    depth: int  # глубина скобок


def tokenize(sql: str) -> list[Tok]:
    out, depth = [], 0
    for m in _TOKEN_RE.finditer(sql):
        kind = m.lastgroup
        v = m.group()
        if kind == "str":
            # регистр значений важен: в SQLite 'JetBlue' != 'Jetblue'
            v = "'" + v[1:-1].replace("''", "'").replace('""', '"').strip() + "'"
        elif kind == "bt":
            kind, v = "id", v[1:-1].lower()
        elif kind == "num":
            v = repr(float(v))
        else:
            v = v.lower()
        if v == ")":
            depth -= 1
        out.append(Tok(kind, v, depth))
        if v == "(":
            depth += 1
    return out


def _merge_dotted(toks: list[Tok]) -> list[Tok]:
    """t1 . col -> один токен 't1.col'."""
    res: list[Tok] = []
    i = 0
    while i < len(toks):
        t = toks[i]
        if (t.kind == "id" and i + 2 < len(toks) and toks[i + 1].val == "."
                and (toks[i + 2].kind == "id" or toks[i + 2].val == "*")):
            res.append(Tok("id", f"{t.val}.{toks[i + 2].val}", t.depth))
            i += 3
        else:
            res.append(t)
            i += 1
    return res


@dataclass
class SQLStruct:
    tables_main: list[str] = field(default_factory=list)
    tables_all: set[str] = field(default_factory=set)
    join_conds: frozenset = frozenset()
    n_joins: int = 0
    select_cols: tuple = ()
    select_aggs: Counter = field(default_factory=Counter)
    distinct: bool = False
    where: frozenset = frozenset()
    has_where: bool = False
    aggs_all: Counter = field(default_factory=Counter)
    group_by: frozenset = frozenset()
    having: frozenset = frozenset()
    order_by: tuple = ()
    limit: str | None = None
    n_subqueries: int = 0
    set_ops: tuple = ()


def _strip_prefix(v: str) -> str:
    return v.split(".", 1)[1] if "." in v else v


def _norm_tokens(toks: list[Tok], aliases: dict[str, str], keep_table: bool = False) -> tuple:
    out = []
    for t in toks:
        v = t.val
        if t.kind == "id" and "." in v:
            tb, col = v.split(".", 1)
            tb = aliases.get(tb, tb)
            v = f"{tb}.{col}" if keep_table else col
        elif t.kind == "id" and v == "as":
            continue
        out.append(v)
    # "!=" и "<>" — одно и то же
    return tuple("!=" if x == "<>" else x for x in out)


def _split_top(toks: list[Tok], seps: set[str], depth: int) -> list[list[Tok]]:
    parts, cur = [], []
    for t in toks:
        if t.depth == depth and t.val in seps:
            if cur:
                parts.append(cur)
            cur = []
        else:
            cur.append(t)
    if cur:
        parts.append(cur)
    return parts


def _clause(toks: list[Tok], start_kw: str, depth: int, second: str | None = None) -> list[Tok] | None:
    """Токены клаузы на глубине depth (WHERE ..., GROUP BY ...)."""
    for i, t in enumerate(toks):
        if t.depth == depth and t.val == start_kw and (
                second is None or (i + 1 < len(toks) and toks[i + 1].val == second)):
            j = i + (2 if second else 1)
            res = []
            while j < len(toks):
                u = toks[j]
                if u.depth < depth or (u.depth == depth and u.val in CLAUSE_END and u.val != ")"):
                    break
                if u.depth == depth and u.val == ")":
                    break
                res.append(u)
                j += 1
            return res
    return None


def parse_sql(sql: str) -> SQLStruct:
    toks = _merge_dotted(tokenize(sql))
    s = SQLStruct()
    # уровень основного запроса — глубина первого SELECT
    base = next((t.depth for t in toks if t.val == "select"), 0)
    # ограничиваем основной запрос до первого UNION/INTERSECT/EXCEPT
    main, rest = [], []
    for i, t in enumerate(toks):
        if t.depth == base and t.val in SET_OPS:
            rest = toks[i:]
            break
        main.append(t)
    s.set_ops = tuple(t.val for t in rest if t.depth == base and t.val in SET_OPS)
    s.n_subqueries = sum(1 for i, t in enumerate(toks)
                         if t.val == "select" and t.depth > base)

    # алиасы и таблицы
    aliases: dict[str, str] = {}
    for i, t in enumerate(toks):
        if t.val in ("from", "join") and i + 1 < len(toks) and toks[i + 1].kind == "id":
            tb = toks[i + 1].val
            if tb == "select":
                continue
            s.tables_all.add(tb)
            if t.depth == base and i < len(main):
                s.tables_main.append(tb)
            j = i + 2
            if j < len(toks) and toks[j].val == "as":
                j += 1
            if j < len(toks) and toks[j].kind == "id" and toks[j].val not in NOT_ALIAS:
                aliases[toks[j].val] = tb
    for t in main:
        if t.depth == base and t.val == "join":
            s.n_joins += 1
    # FROM a , b
    frm = _clause(main, "from", base)
    if frm:
        for part in _split_top(frm, {","}, base)[1:]:
            if part and part[0].kind == "id":
                s.tables_main.append(part[0].val)
                s.tables_all.add(part[0].val)
                s.n_joins += 1
                if len(part) > 1 and part[-1].kind == "id":
                    aliases[part[-1].val] = part[0].val
    s.tables_main = sorted(s.tables_main)

    # условия ON
    conds = set()
    for i, t in enumerate(main):
        if t.depth == base and t.val == "on":
            j, cond = i + 1, []
            while j < len(main) and not (main[j].depth == base and main[j].val in (
                    "join", "where", "group", "order", "limit", "inner", "left", "having")):
                cond.append(main[j])
                j += 1
            for c in _split_top(cond, {"and"}, base):
                ids = [_norm_tokens([x], aliases, keep_table=True)[0] for x in c if x.kind == "id"]
                conds.add(frozenset(ids))
    s.join_conds = frozenset(conds)

    # SELECT
    sel = []
    for i, t in enumerate(main):
        if t.depth == base and t.val == "select":
            j = i + 1
            while j < len(main) and not (main[j].depth == base and main[j].val == "from"):
                sel.append(main[j])
                j += 1
            break
    if sel and sel[0].val == "distinct":
        s.distinct = True
        sel = sel[1:]
    items = _split_top(sel, {","}, base)
    s.select_cols = tuple(" ".join(_norm_tokens(it, aliases)) for it in items)
    s.select_aggs = Counter(t.val for t in sel if t.val in AGGS)

    w = _clause(main, "where", base)
    if w is not None:
        s.has_where = True
        s.where = frozenset(_norm_tokens(c, aliases) for c in _split_top(w, {"and", "or"}, base))
    s.aggs_all = Counter(t.val for t in toks if t.val in AGGS)
    g = _clause(main, "group", base, "by")
    if g:
        s.group_by = frozenset(_norm_tokens(c, aliases) for c in _split_top(g, {","}, base))
    h = _clause(main, "having", base)
    if h:
        s.having = frozenset(_norm_tokens(c, aliases) for c in _split_top(h, {"and", "or"}, base))
    o = _clause(main, "order", base, "by")
    if o:
        o_items = []
        for c in _split_top(o, {","}, base):
            n = list(_norm_tokens(c, aliases))
            if not n or n[-1] not in ("asc", "desc"):
                n.append("asc")
            o_items.append(tuple(n))
        s.order_by = tuple(o_items)
    lim = _clause(main, "limit", base)
    if lim:
        s.limit = " ".join(t.val for t in lim)
    return s


def canonical(sql: str) -> tuple:
    """Нормализованная последовательность токенов: регистр ключевых слов и
    идентификаторов, пробелы, кавычки, AS, ASC по умолчанию, ';' не важны."""
    toks = [t for t in _merge_dotted(tokenize(sql)) if t.val != ";"]
    aliases = {}
    for i, t in enumerate(toks):
        if t.val in ("from", "join") and i + 1 < len(toks) and toks[i + 1].kind == "id":
            j = i + 2 + (1 if i + 2 < len(toks) and toks[i + 2].val == "as" else 0)
            if j < len(toks) and toks[j].kind == "id" and toks[j].val not in NOT_ALIAS:
                aliases[toks[j].val] = toks[i + 1].val
    out = []
    for v in _norm_tokens(toks, aliases, keep_table=True):
        if v in aliases or v == "asc":
            continue
        out.append(v)
    return tuple(out)


def semantic_diff(pred: SQLStruct, gold: SQLStruct) -> list[str]:
    errs = []
    if pred.tables_main != gold.tables_main or pred.n_joins != gold.n_joins or (
            gold.n_joins and pred.join_conds != gold.join_conds):
        errs.append("join")
    if pred.has_where != gold.has_where or pred.where != gold.where:
        errs.append("where")
    if (pred.aggs_all != gold.aggs_all or pred.group_by != gold.group_by
            or pred.having != gold.having):
        errs.append("aggregate")
    if set(pred.select_cols) != set(gold.select_cols):
        errs.append("select")
    if pred.order_by != gold.order_by or pred.limit != gold.limit:
        errs.append("order_limit")
    if (pred.n_subqueries > 0) != (gold.n_subqueries > 0) or pred.set_ops != gold.set_ops:
        errs.append("nesting")
    if not errs and pred.select_cols != gold.select_cols and sorted(pred.select_cols) == sorted(gold.select_cols):
        errs.append("column_order")
    return errs


# ---------------------------------------------------------------- классификация
def classify(rec: dict, test_rec: dict, cache: SchemaDBCache) -> dict:
    """Возвращает {'correct': bool, 'labels': [...], 'primary': str|None, 'sqlite_error': str|None}."""
    if rec.get("exec_match"):
        return {"correct": True, "labels": [], "primary": None, "sqlite_error": None}
    pred = (rec.get("pred_sql") or "").strip()
    if not pred or not re.search(r"\bselect\b", pred, re.I):
        return {"correct": False, "labels": ["no_sql"], "primary": "no_sql", "sqlite_error": None}

    if canonical(pred) == canonical(rec["gold_sql"]):
        # ответ модели совпадает с эталоном с точностью до регистра/пробелов/алиасов
        return {"correct": False, "labels": ["eval_artifact"], "primary": "eval_artifact",
                "sqlite_error": None}
    con = cache.get(test_rec["db_id"], schema_from_prompt(test_rec["prompt"]))
    err = sqlite_error(con, pred)
    labels: list[str] = []
    column_kind = None
    if err is not None:
        labels.append(error_type_from_message(err))
        if labels[0] == "unknown_column":
            col = err.split("no such column:", 1)[1].strip().split(".")[-1].lower()
            # столбец есть в схеме, но в другой таблице/с не тем алиасом — ошибка привязки к схеме;
            # иначе модель выдумала столбец
            column_kind = "wrong_table" if col in schema_columns(con) else "invented"
    elif not rec.get("exec_ok", True):
        # на пустой схеме выполняется, а на реальной базе — нет (таймаут, кодировка)
        labels.append("runtime")
    try:
        sem = semantic_diff(parse_sql(pred), parse_sql(rec["gold_sql"]))
    except Exception:  # noqa: BLE001 — разбор не должен ронять анализ
        sem = []
    for e in sem:
        if e not in labels:
            labels.append(e)
    if not labels:
        labels = ["other"]
    primary = next(c for c in PRIMARY_ORDER if c in labels)
    return {"correct": False, "labels": labels, "primary": primary, "sqlite_error": err,
            "unknown_column_kind": column_kind}


def analyze_run(preds: list[dict], tests: dict[str, dict], cache: SchemaDBCache) -> list[dict]:
    out = []
    for r in preds:
        t = tests[r["id"]]
        c = classify(r, t, cache)
        out.append({"id": r["id"], "db_id": t["db_id"], "difficulty": r.get("difficulty", t["difficulty"]),
                    "question": r["question"], "gold_sql": r["gold_sql"], "pred_sql": r.get("pred_sql", ""),
                    **c})
    return out


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    wrong = [r for r in rows if not r["correct"]]
    def block(rs, total):
        prim = Counter(r["primary"] for r in rs if not r["correct"])
        multi = Counter(l for r in rs if not r["correct"] for l in r["labels"])
        nw = sum(1 for r in rs if not r["correct"])
        return {
            "n": total, "n_wrong": nw,
            "execution_accuracy": 1 - nw / total if total else 0.0,
            "primary": {c: prim.get(c, 0) for c in PRIMARY_ORDER},
            "primary_share_of_errors": {c: prim.get(c, 0) / nw if nw else 0.0 for c in PRIMARY_ORDER},
            "multilabel": {c: multi.get(c, 0) for c in PRIMARY_ORDER},
            "multilabel_share_of_errors": {c: multi.get(c, 0) / nw if nw else 0.0 for c in PRIMARY_ORDER},
            "not_executable": sum(prim.get(c, 0) for c in NOT_EXECUTABLE),
            "unknown_column_kind": dict(Counter(r.get("unknown_column_kind") for r in rs
                                               if not r["correct"] and r["primary"] == "unknown_column")),
            # ответы, которые по сути верны, но метрика их не засчитала
            "metric_false_negatives": prim.get("column_order", 0) + prim.get("eval_artifact", 0),
            "adjusted_execution_accuracy": (1 - (nw - prim.get("column_order", 0)
                                                 - prim.get("eval_artifact", 0)) / total) if total else 0.0,
        }
    res = {"overall": block(rows, n), "by_difficulty": {}}
    for d in DIFFICULTIES:
        rs = [r for r in rows if r["difficulty"] == d]
        if rs:
            res["by_difficulty"][d] = block(rs, len(rs))
    return res


# ---------------------------------------------------------------- отчёт
def _pct(x: float) -> str:
    return f"{100 * x:.1f}%".replace(".", ",")


def markdown_report(summaries: dict[str, dict], analyses: dict[str, list[dict]]) -> str:
    names = list(summaries)
    L = ["# Анализ ошибок генерации SQL", ""]
    L.append("| Модель | Вопросов | Ошибок | Execution accuracy | Невыполнимых SQL | "
             "Ложных ошибок метрики | EA без ложных ошибок |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for nm in names:
        o = summaries[nm]["overall"]
        L.append(f"| {nm} | {o['n']} | {o['n_wrong']} | {_pct(o['execution_accuracy'])} | "
                 f"{o['not_executable']} ({_pct(o['not_executable'] / o['n'])} от всех) | "
                 f"{o['metric_false_negatives']} | {_pct(o['adjusted_execution_accuracy'])} |")
    L += ["", "*Ложные ошибки метрики* — ответ по сути верный: те же столбцы в другом порядке "
          "или SQL совпадает с эталоном, но проверка упала (кодировка базы wta_1)."]
    L += ["", "## Основная категория ошибки (доля от всех неверных ответов модели)", ""]
    L.append("| Категория | " + " | ".join(names) + " |")
    L.append("|---|" + "---:|" * len(names))
    for c in PRIMARY_ORDER:
        cells = [f"{summaries[nm]['overall']['primary'][c]} ({_pct(summaries[nm]['overall']['primary_share_of_errors'][c])})"
                 for nm in names]
        L.append(f"| {CATEGORIES[c]} | " + " | ".join(cells) + " |")
    L += ["", "Несуществующий столбец — подробнее:", ""]
    for nm in names:
        k = summaries[nm]["overall"]["unknown_column_kind"]
        tot = sum(k.values()) or 1
        L.append(f"- {nm}: столбец есть в схеме, но в другой таблице / не тот алиас — "
                 f"{k.get('wrong_table', 0)} ({_pct(k.get('wrong_table', 0) / tot)}); "
                 f"выдуманный столбец — {k.get('invented', 0)} ({_pct(k.get('invented', 0) / tot)})")
    L += ["", "## Все найденные ошибки (у одного ответа может быть несколько)", ""]
    L.append("| Категория | " + " | ".join(names) + " |")
    L.append("|---|" + "---:|" * len(names))
    for c in PRIMARY_ORDER:
        cells = [f"{summaries[nm]['overall']['multilabel'][c]} ({_pct(summaries[nm]['overall']['multilabel_share_of_errors'][c])})"
                 for nm in names]
        L.append(f"| {CATEGORIES[c]} | " + " | ".join(cells) + " |")
    L += ["", "## Execution accuracy по сложности", ""]
    L.append("| Сложность | " + " | ".join(names) + " |")
    L.append("|---|" + "---:|" * len(names))
    for d in DIFFICULTIES:
        cells = [_pct(summaries[nm]["by_difficulty"][d]["execution_accuracy"])
                 if d in summaries[nm]["by_difficulty"] else "—" for nm in names]
        L.append(f"| {d} | " + " | ".join(cells) + " |")
    if len(names) >= 2:
        a, b = names[0], names[-1]
        ra = {r["id"]: r for r in analyses[a]}
        rb = {r["id"]: r for r in analyses[b]}
        both = sum(1 for i in ra if ra[i]["correct"] and rb[i]["correct"])
        fixed = sum(1 for i in ra if not ra[i]["correct"] and rb[i]["correct"])
        broke = sum(1 for i in ra if ra[i]["correct"] and not rb[i]["correct"])
        none = sum(1 for i in ra if not ra[i]["correct"] and not rb[i]["correct"])
        L += ["", f"## {a} → {b}: какие ответы исправились", "",
              f"- верно у обеих: {both}",
              f"- исправлено ({a} ошибалась, {b} верно): {fixed}",
              f"- сломано ({a} верно, {b} ошибается): {broke}",
              f"- неверно у обеих: {none}"]
        trans = Counter((ra[i]["primary"], rb[i]["primary"]) for i in ra
                        if not ra[i]["correct"] and rb[i]["correct"])
        L += ["", f"Чаще всего исправлялись ошибки {a}:", ""]
        for (pa, _), k in Counter({(p, None): v for (p, _), v in trans.items()}).most_common(6):
            L.append(f"- {CATEGORIES[pa]}: {k}")
    return "\n".join(L) + "\n"


def plot(summaries: dict[str, dict], out_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(summaries)
    paths = []
    # 1. основная категория ошибок, доля от всех вопросов (горизонтальные столбцы)
    cats = [c for c in PRIMARY_ORDER if any(summaries[n]["overall"]["primary"][c] for n in names)]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(cats) + 1.4))
    h = 0.8 / len(names)
    for k, nm in enumerate(names):
        o = summaries[nm]["overall"]
        ys = [i + (k - (len(names) - 1) / 2) * h for i in range(len(cats))]
        ax.barh(ys, [100 * o["primary"][c] / o["n"] for c in cats], h, label=nm)
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels([SHORT[c] for c in cats])
    ax.invert_yaxis()
    ax.set_xlabel("% от всех вопросов")
    ax.set_title("Основная категория ошибки  (* — ложная ошибка метрики)")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    p = out_dir / "errors_by_category.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)
    # 2. execution accuracy по сложности
    width = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, nm in enumerate(names):
        bd = summaries[nm]["by_difficulty"]
        ds = [d for d in DIFFICULTIES if d in bd]
        xs = [i + (k - (len(names) - 1) / 2) * width for i in range(len(ds))]
        ax.bar(xs, [100 * bd[d]["execution_accuracy"] for d in ds], width, label=nm)
    ax.set_xticks(range(len(DIFFICULTIES)))
    ax.set_xticklabels(DIFFICULTIES)
    ax.set_ylabel("Execution accuracy, %")
    ax.set_title("Точность по сложности Spider")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = out_dir / "accuracy_by_difficulty.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)
    return paths


def load_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", required=True, help="data/test.jsonl (нужны prompt и db_id)")
    ap.add_argument("--run", action="append", required=True,
                    help="имя=путь к *_eval.jsonl; можно несколько раз, порядок сохраняется")
    ap.add_argument("--out", default="results/error_analysis")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)

    tests = {r["id"]: r for r in load_jsonl(a.test)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = SchemaDBCache()
    summaries, analyses = {}, {}
    for spec in a.run:
        name, path = spec.split("=", 1)
        rows = analyze_run(load_jsonl(path), tests, cache)
        analyses[name] = rows
        summaries[name] = summarize(rows)
        with open(out / f"{re.sub(r'\W+', '_', name)}_errors.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    report = markdown_report(summaries, analyses)
    (out / "report.md").write_text(report, encoding="utf-8")
    if not a.no_plots:
        plot(summaries, out)
    print(report)


if __name__ == "__main__":
    main()
