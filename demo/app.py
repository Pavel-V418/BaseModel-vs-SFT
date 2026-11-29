"""Gradio-демо (участник №5): Base vs SFT original vs SFT expanded.

Пользователь выбирает базу Spider и вопрос (или пишет свой), три модели
генерируют SQL, запрос выполняется на настоящей базе, результат
сравнивается с эталоном (если вопрос из test).

Запуск (Colab, GPU):
  python demo/app.py --test data/test.jsonl --db_root data/spider/database \
      --adapter "SFT original=outputs/sft_original/final" \
      --adapter "SFT expanded=outputs/sft_expanded/final" --share
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.p5_common import (check, extract_sql, find_db, generate, load_jsonl,  # noqa: E402
                           load_models, run_query, split_prompt)

PROMPT = "Схема базы:\n{schema}\n\nВопрос: {question}\nSQL:"


def build_prompt(schema: str, question: str) -> str:
    return PROMPT.format(schema=schema.strip(), question=question.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--db_root", default="", help="папка database/ Spider (для выполнения SQL)")
    ap.add_argument("--adapter", action="append", default=[], help='"Имя=путь к LoRA"')
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()

    import gradio as gr
    import pandas as pd

    tests = load_jsonl(a.test)
    dbs: "OrderedDict[str, dict]" = OrderedDict()
    for t in tests:
        d = dbs.setdefault(t["db_id"], {"schema": "\n".join(split_prompt(t["prompt"])[1]), "qs": []})
        d["qs"].append(t)
    db_root = Path(a.db_root) if a.db_root else None

    adapters = OrderedDict(s.split("=", 1) for s in a.adapter)
    keys = {"Base": "base"}
    for i, name in enumerate(adapters):
        keys[name] = f"a{i}"
    model, tok = load_models({f"a{i}": p for i, p in enumerate(adapters.values())}, a.model)
    names = list(keys)

    def questions_for(db_id):
        qs = dbs[db_id]["qs"]
        labels = [f"[{q['difficulty']}] {q['question']}" for q in qs]
        return gr.update(choices=labels, value=labels[0]), dbs[db_id]["schema"], qs[0]["question"], qs[0]["gold_sql"]

    def pick_question(db_id, label):
        for q in dbs[db_id]["qs"]:
            if f"[{q['difficulty']}] {q['question']}" == label:
                return q["question"], q["gold_sql"]
        return gr.update(), gr.update()

    def table(rows, err):
        if err:
            return pd.DataFrame({"ошибка": [err]})
        if rows is None:
            return pd.DataFrame()
        return pd.DataFrame([list(r) for r in rows[:20]])

    def run(db_id, schema, question, gold):
        prompt = build_prompt(schema, question)
        db_file = find_db(db_root, db_id) if db_root else None
        outs = []
        for nm in names:
            t0 = time.time()
            raw = generate(model, tok, [prompt], keys[nm], batch_size=1)[0]
            sql = extract_sql(raw)
            dt = time.time() - t0
            verdict = f"⏱ {dt:.1f} c"
            rows, err = (run_query(db_file, sql) if (db_file and sql) else (None, None if sql else "нет SQL"))
            if db_file and gold.strip() and sql:
                c = check(db_file, sql, gold)
                verdict = ("✅ совпадает с эталоном" if c["exec_match"] else
                           ("❌ ошибка выполнения" if not c["exec_ok"] else "❌ другой результат")) + " · " + verdict
            outs += [sql, verdict, table(rows, err)]
        gold_tbl = table(*run_query(db_file, gold)) if (db_file and gold.strip()) else pd.DataFrame()
        return outs + [gold_tbl]

    first = next(iter(dbs))
    with gr.Blocks(title="Text-to-SQL: Base vs SFT") as demo:
        gr.Markdown("## Text-to-SQL на Qwen2.5-0.5B: Base vs SFT\n"
                    "Выберите базу и вопрос из Spider (или напишите свой) — три модели сгенерируют SQL, "
                    "он выполнится на настоящей базе и сравнится с эталоном.")
        with gr.Row():
            db = gr.Dropdown(list(dbs), value=first, label="База данных")
            q_pick = gr.Dropdown([], label="Вопрос из test")
        schema = gr.Code(dbs[first]["schema"], language="sql", label="Схема (можно менять порядок таблиц)")
        question = gr.Textbox(label="Вопрос (на английском, как в Spider)")
        gold = gr.Textbox(label="Эталонный SQL (необязательно)")
        btn = gr.Button("Сгенерировать SQL", variant="primary")
        outputs = []
        with gr.Row():
            for nm in names:
                with gr.Column():
                    gr.Markdown(f"### {nm}")
                    sql_box = gr.Code(language="sql", label="SQL")
                    verdict = gr.Markdown()
                    res = gr.Dataframe(label="Результат (первые 20 строк)", wrap=True)
                    outputs += [sql_box, verdict, res]
        gold_res = gr.Dataframe(label="Результат эталонного SQL")
        db.change(questions_for, db, [q_pick, schema, question, gold])
        q_pick.change(pick_question, [db, q_pick], [question, gold])
        btn.click(run, [db, schema, question, gold], outputs + [gold_res])
        demo.load(questions_for, db, [q_pick, schema, question, gold])
    demo.queue().launch(share=a.share, server_port=a.port)


if __name__ == "__main__":
    main()
