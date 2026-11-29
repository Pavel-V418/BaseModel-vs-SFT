"""Общий код участника №5: извлечение SQL, выполнение в SQLite, генерация.

Повторяет настройки оценки участника №2 (src/evaluate.py), чтобы цифры
были сравнимы: greedy, max_new_tokens=256, батч 16, левый padding,
SQLite только на чтение, таймаут ~5 с, округление чисел до 6 знаков,
порядок строк учитывается только при ORDER BY в эталоне.

Отличие: значения в базах читаются с errors="replace", поэтому
некорректная кодировка (база wta_1) больше не роняет проверку.
"""
from __future__ import annotations

import json
import random
import re
import sqlite3
import time
from collections import Counter
from pathlib import Path

# ---------------------------------------------------------------- SQL из ответа
_SQL_BLOCK = re.compile(r"```sql\s*(.*?)(?:```|$)", re.S | re.I)
_STOPS = [";", "\n\n", "Вопрос:", "<|endoftext|>"]


def extract_sql(raw: str) -> str:
    """SQL из ответа модели (как описано у участника №2)."""
    text = raw or ""
    m = _SQL_BLOCK.search(text)
    if m:
        text = m.group(1)
    cut = len(text)
    for s in _STOPS:
        i = text.find(s)
        if i != -1:
            cut = min(cut, i)
    return text[:cut].strip()


# ---------------------------------------------------------------- выполнение
def find_db(db_root: Path, db_id: str) -> Path | None:
    p = db_root / db_id / f"{db_id}.sqlite"
    return p if p.is_file() else None


def run_query(db_file: Path, sql: str, timeout: float = 5.0):
    """(rows, error). rows — список кортежей; error — текст или None."""
    uri = f"{Path(db_file).resolve().as_uri()}?mode=ro"
    con = sqlite3.connect(uri, uri=True, check_same_thread=False)
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")
    deadline = time.monotonic() + timeout
    con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        return con.execute(sql).fetchall(), None
    except Exception as e:  # noqa: BLE001
        return None, ("timeout" if time.monotonic() > deadline else str(e))
    finally:
        con.close()


def _norm_val(v):
    if isinstance(v, float):
        return round(v, 6)
    return v


def _norm_rows(rows):
    return [tuple(_norm_val(v) for v in r) for r in rows]


def results_match(pred_rows, gold_rows, ordered: bool) -> bool:
    p, g = _norm_rows(pred_rows), _norm_rows(gold_rows)
    if ordered:
        return p == g
    key = lambda r: tuple((type(v).__name__, str(v)) for v in r)  # noqa: E731
    return Counter(map(key, p)) == Counter(map(key, g))


def check(db_file: Path, pred_sql: str, gold_sql: str, timeout: float = 5.0) -> dict:
    gold_rows, gerr = run_query(db_file, gold_sql, timeout)
    if gerr is not None:
        return {"exec_ok": False, "exec_match": False, "error": f"gold: {gerr}"}
    if not pred_sql:
        return {"exec_ok": False, "exec_match": False, "error": "empty"}
    rows, err = run_query(db_file, pred_sql, timeout)
    if err is not None:
        return {"exec_ok": False, "exec_match": False, "error": err}
    ordered = bool(re.search(r"\border\s+by\b", gold_sql, re.I))
    return {"exec_ok": True, "exec_match": results_match(rows, gold_rows, ordered), "error": None}


def exact_match(pred: str, gold: str) -> bool:
    n = lambda s: re.sub(r"\s+", " ", s.strip().rstrip(";")).lower()  # noqa: E731
    return n(pred) == n(gold)


# ---------------------------------------------------------------- схема в промпте
_SCHEMA_RE = re.compile(r"(Схема базы:\s*\n)(.*?)(\n\s*\nВопрос:)", re.S)


def split_prompt(prompt: str):
    m = _SCHEMA_RE.search(prompt)
    if not m:
        raise ValueError("В промпте нет блока 'Схема базы:'")
    lines = [ln for ln in m.group(2).split("\n") if ln.strip()]
    return prompt[:m.start(2)], lines, prompt[m.end(2):]


def permute_schema(prompt: str, mode: str, seed: int = 0) -> str:
    """mode: original | reversed | shuffle. Меняется только порядок CREATE TABLE."""
    head, lines, tail = split_prompt(prompt)
    if mode == "original":
        new = lines
    elif mode == "reversed":
        new = lines[::-1]
    elif mode == "shuffle":
        rng = random.Random(seed)
        new = lines[:]
        if len(lines) > 1:
            for _ in range(20):  # стараемся получить порядок, отличный от исходного
                rng.shuffle(new)
                if new != lines:
                    break
    else:
        raise ValueError(mode)
    return head + "\n".join(new) + tail


def n_tables(prompt: str) -> int:
    return len(split_prompt(prompt)[1])


# ---------------------------------------------------------------- модели
BASE_MODEL = "Qwen/Qwen2.5-0.5B"


def load_models(adapters: dict[str, str], base_model: str = BASE_MODEL, dtype: str = "fp32"):
    """Одна базовая модель + несколько LoRA-адаптеров.

    dtype по умолчанию fp32 — как у from_pretrained без torch_dtype (так грузил участник №2).
    Возвращает (model, tokenizer). Имя "base" — модель без адаптера,
    остальные имена — ключи adapters ({"sft": путь, ...}).
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base_model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    td = {"auto": (torch.float16 if torch.cuda.is_available() else torch.float32),
          "fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype]
    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=td)
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    if adapters:
        from peft import PeftModel
        names = list(adapters)
        model = PeftModel.from_pretrained(model, adapters[names[0]], adapter_name=names[0])
        for nm in names[1:]:
            model.load_adapter(adapters[nm], adapter_name=nm)
        model.eval()
    return model, tok


def generate(model, tok, prompts: list[str], variant: str, max_new_tokens: int = 256,
             batch_size: int = 16, stop_on_next_question: bool = True) -> list[str]:
    """Greedy-генерация. variant: "base" или имя адаптера."""
    import contextlib

    import torch

    is_peft = hasattr(model, "peft_config")
    if is_peft and variant != "base":
        model.set_adapter(variant)
        ctx = contextlib.nullcontext()
    elif is_peft:
        ctx = model.disable_adapter()
    else:
        if variant != "base":
            raise ValueError("адаптеры не загружены")
        ctx = contextlib.nullcontext()
    outs = []
    extra = {}
    if stop_on_next_question:
        # base после SQL продолжает придумывать новые «Вопрос: ...»;
        # обрываем — на извлечённый SQL это не влияет, но ускоряет в разы
        extra = {"stop_strings": ["Вопрос:"], "tokenizer": tok}
    with ctx, torch.inference_mode():
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i:i + batch_size]
            enc = tok(batch, return_tensors="pt", padding=True).to(model.device)
            gen = model.generate(**enc, do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
                                 pad_token_id=tok.pad_token_id, **extra)
            new = gen[:, enc["input_ids"].shape[1]:]
            outs += tok.batch_decode(new, skip_special_tokens=True)
    return outs


def load_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
