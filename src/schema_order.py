"""Эксперимент участника №5: устойчивость к порядку таблиц в схеме БД.

В промпте каждого вопроса меняется только порядок строк CREATE TABLE
(вопрос, сами таблицы и столбцы те же). Если модель «понимает» схему,
точность и сами SQL-ответы не должны зависеть от порядка.

Условия:
  original  — исходный порядок (контроль; должен совпасть с замерами участника №2)
  reversed  — обратный порядок
  shuffle1, shuffle2 — две случайные перестановки (seed 1 и 2)

Метрики для каждой модели:
  * execution accuracy в каждом условии и разница с original;
  * flip rate — доля вопросов, где верность ответа изменилась относительно original;
  * same SQL — доля вопросов, где SQL совпал с original дословно;
  * стабильно верно / стабильно неверно / нестабильно по всем условиям;
  * то же в разрезе числа таблиц в базе.

Запуск генерации (нужен GPU):
  python -m src.schema_order run --test data/test.jsonl --db_root data/spider/database \
      --adapter sft=outputs/sft_original/final --adapter sft_expanded=outputs/sft_expanded/final \
      --out results/schema_order
Сводка (без GPU):
  python -m src.schema_order summarize --test data/test.jsonl --out results/schema_order
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from src.p5_common import (check, exact_match, extract_sql, find_db, generate, load_jsonl,
                           load_models, n_tables, permute_schema, write_jsonl)

CONDITIONS = {
    "original": ("original", 0),
    "reversed": ("reversed", 0),
    "shuffle1": ("shuffle", 1),
    "shuffle2": ("shuffle", 2),
}
DIFFICULTIES = ["easy", "medium", "hard", "extra"]
LABELS = {"base": "Base", "sft": "SFT original", "sft_expanded": "SFT expanded"}


def table_bucket(n: int) -> str:
    return "2–3 таблицы" if n <= 3 else ("4–5 таблиц" if n <= 5 else "6+ таблиц")


def run(a):
    tests = load_jsonl(a.test)
    if a.limit:
        tests = tests[:a.limit]
    db_root = Path(a.db_root)
    missing = sorted({t["db_id"] for t in tests if find_db(db_root, t["db_id"]) is None})
    if missing:
        raise SystemExit(f"Нет баз в {db_root}: {missing[:5]}... ({len(missing)})")
    adapters = dict(s.split("=", 1) for s in a.adapter)
    variants = a.variants.split(",") if a.variants else ["base", *adapters]
    conditions = a.conditions.split(",")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model, tok = load_models(adapters, a.model)
    for cond in conditions:
        mode, seed = CONDITIONS[cond]
        prompts = [permute_schema(t["prompt"], mode, seed) for t in tests]
        for var in variants:
            path = out / f"{var}__{cond}_eval.jsonl"
            if path.exists() and not a.overwrite and len(load_jsonl(path)) == len(tests):
                print(f"[skip] {path.name} уже есть", flush=True)
                continue
            t0 = time.time()
            print(f"[run] {var} / {cond}: {len(tests)} вопросов", flush=True)
            raws = generate(model, tok, prompts, var, a.max_new_tokens, a.batch_size)
            rows = []
            for t, p, raw in zip(tests, prompts, raws):
                pred = extract_sql(raw)
                c = check(find_db(db_root, t["db_id"]), pred, t["gold_sql"], a.timeout)
                rows.append({"id": t["id"], "db_id": t["db_id"], "difficulty": t["difficulty"],
                             "question": t["question"], "condition": cond, "variant": var,
                             "n_tables": n_tables(p), "raw_output": raw, "pred_sql": pred,
                             "gold_sql": t["gold_sql"], "exec_ok": c["exec_ok"],
                             "exec_match": c["exec_match"], "exec_error": c["error"],
                             "exact_match": exact_match(pred, t["gold_sql"])})
            write_jsonl(path, rows)
            ea = sum(r["exec_match"] for r in rows) / len(rows)
            print(f"[done] {var} / {cond}: EA={ea:.2%}  ({time.time() - t0:.0f} c)", flush=True)
    summarize(a)


def _pct(x):
    return f"{100 * x:.1f}%".replace(".", ",")


def summarize(a):
    out = Path(a.out)
    files = sorted(out.glob("*__*_eval.jsonl"))
    runs = defaultdict(dict)  # var -> cond -> {id: row}
    for f in files:
        var, cond = f.name[:-len("_eval.jsonl")].split("__")
        runs[var][cond] = {r["id"]: r for r in load_jsonl(f)}
    if not runs:
        raise SystemExit(f"В {out} нет файлов *__*_eval.jsonl")
    order = [v for v in ("base", "sft", "sft_expanded") if v in runs] + \
            [v for v in runs if v not in ("base", "sft", "sft_expanded")]
    conds_all = [c for c in CONDITIONS if any(c in runs[v] for v in runs)]
    summary = {}
    for var in order:
        rc = runs[var]
        if "original" not in rc:
            continue
        ids = sorted(set.intersection(*(set(d) for d in rc.values())))
        conds = [c for c in conds_all if c in rc]
        s = {"n": len(ids), "conditions": {}}
        orig = rc["original"]
        for c in conds:
            d = rc[c]
            ea = sum(d[i]["exec_match"] for i in ids) / len(ids)
            flips = sum(d[i]["exec_match"] != orig[i]["exec_match"] for i in ids)
            gained = sum(d[i]["exec_match"] and not orig[i]["exec_match"] for i in ids)
            lost = sum(orig[i]["exec_match"] and not d[i]["exec_match"] for i in ids)
            same = sum(d[i]["pred_sql"].strip() == orig[i]["pred_sql"].strip() for i in ids)
            by_bucket = {}
            for b in ("2–3 таблицы", "4–5 таблиц", "6+ таблиц"):
                bid = [i for i in ids if table_bucket(orig[i]["n_tables"]) == b]
                if bid:
                    by_bucket[b] = {"n": len(bid),
                                    "execution_accuracy": sum(d[i]["exec_match"] for i in bid) / len(bid),
                                    "flip_rate": sum(d[i]["exec_match"] != orig[i]["exec_match"]
                                                     for i in bid) / len(bid)}
            by_diff = {k: sum(d[i]["exec_match"] for i in ids if d[i]["difficulty"] == k) /
                       max(1, sum(1 for i in ids if d[i]["difficulty"] == k)) for k in DIFFICULTIES}
            s["conditions"][c] = {"execution_accuracy": ea, "delta_vs_original": ea - s["conditions"].get(
                "original", {"execution_accuracy": ea})["execution_accuracy"] if c != "original" else 0.0,
                                  "flip_rate": flips / len(ids), "gained": gained, "lost": lost,
                                  "same_sql_rate": same / len(ids), "by_tables": by_bucket,
                                  "by_difficulty": by_diff}
        corr = [[rc[c][i]["exec_match"] for c in conds] for i in ids]
        s["always_correct"] = sum(all(x) for x in corr) / len(ids)
        s["always_wrong"] = sum(not any(x) for x in corr) / len(ids)
        s["unstable"] = 1 - s["always_correct"] - s["always_wrong"]
        perturbed = [c for c in conds if c != "original"]
        if perturbed:
            eas = [s["conditions"][c]["execution_accuracy"] for c in perturbed]
            s["perturbed_mean_ea"] = sum(eas) / len(eas)
            s["worst_case_ea"] = min(eas + [s["conditions"]["original"]["execution_accuracy"]])
            s["mean_flip_rate"] = sum(s["conditions"][c]["flip_rate"] for c in perturbed) / len(perturbed)
        summary[var] = s
    (out / "schema_order_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                   encoding="utf-8")
    md = report(summary, conds_all)
    (out / "schema_order_report.md").write_text(md, encoding="utf-8")
    try:
        plot(summary, conds_all, out)
    except Exception as e:  # noqa: BLE001
        print("график не построен:", e)
    print(md)


def report(summary, conds) -> str:
    L = ["# Устойчивость к порядку таблиц в схеме", "",
         "Execution accuracy в каждом условии (в скобках — разница с исходным порядком, п.п.):", "",
         "| Модель | " + " | ".join(conds) + " | Худший случай | Нестабильных вопросов |",
         "|---|" + "---:|" * (len(conds) + 2)]
    for var, s in summary.items():
        cells = []
        for c in conds:
            if c not in s["conditions"]:
                cells.append("—")
                continue
            x = s["conditions"][c]
            d = x["delta_vs_original"] * 100
            cells.append(_pct(x["execution_accuracy"]) + ("" if c == "original" else
                                                         f" ({d:+.1f})".replace(".", ",")))
        worst = _pct(s["worst_case_ea"]) if "worst_case_ea" in s else "—"
        L.append(f"| {var} | " + " | ".join(cells) + f" | {worst} | {_pct(s['unstable'])} |")
    L += ["", "Насколько меняются ответы при перестановке (среднее по переставленным условиям):", "",
          "| Модель | Flip rate | Тот же SQL, что в original | Стабильно верно | Стабильно неверно |",
          "|---|---:|---:|---:|---:|"]
    for var, s in summary.items():
        pert = [c for c in s["conditions"] if c != "original"]
        same = sum(s["conditions"][c]["same_sql_rate"] for c in pert) / max(1, len(pert))
        flip = _pct(s["mean_flip_rate"]) if "mean_flip_rate" in s else "—"
        L.append(f"| {var} | {flip} | {_pct(same) if pert else '—'} | "
                 f"{_pct(s['always_correct'])} | {_pct(s['always_wrong'])} |")
    L += ["", "Flip rate по числу таблиц в базе (среднее по переставленным условиям):", "",
          "| Модель | 2–3 таблицы | 4–5 таблиц | 6+ таблиц |", "|---|---:|---:|---:|"]
    for var, s in summary.items():
        pert = [c for c in s["conditions"] if c != "original"]
        cells = []
        for b in ("2–3 таблицы", "4–5 таблиц", "6+ таблиц"):
            vals = [s["conditions"][c]["by_tables"][b]["flip_rate"] for c in pert
                    if b in s["conditions"][c]["by_tables"]]
            cells.append(_pct(sum(vals) / len(vals)) if vals else "—")
        L.append(f"| {var} | " + " | ".join(cells) + " |")
    L += ["", "*Flip rate* — доля вопросов, где ответ из верного стал неверным или наоборот.",
          "*Нестабильный вопрос* — хотя бы в одном условии верно и хотя бы в одном неверно."]
    return "\n".join(L) + "\n"


def plot(summary, conds, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(summary)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    w = 0.8 / len(conds)
    for k, c in enumerate(conds):
        xs = [i + (k - (len(conds) - 1) / 2) * w for i in range(len(names))]
        ax.bar(xs, [100 * summary[n]["conditions"].get(c, {}).get("execution_accuracy", 0) for n in names],
               w, label=c)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([LABELS.get(n, n) for n in names])
    ax.set_ylabel("Execution accuracy, %")
    ax.set_ylim(0, 62)
    ax.set_title("Порядок таблиц в схеме и точность")
    ax.legend(ncol=len(conds), fontsize=9, loc="upper center")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "schema_order_accuracy.png", dpi=150)
    plt.close(fig)
    # flip rate по числу таблиц
    buckets = ("2–3 таблицы", "4–5 таблиц", "6+ таблиц")
    fig, ax = plt.subplots(figsize=(7, 4))
    w = 0.8 / len(names)
    for k, n in enumerate(names):
        s = summary[n]
        pert = [c for c in s["conditions"] if c != "original"]
        vals = []
        for b in buckets:
            v = [s["conditions"][c]["by_tables"][b]["flip_rate"] for c in pert if b in s["conditions"][c]["by_tables"]]
            vals.append(100 * sum(v) / len(v) if v else 0)
        xs = [i + (k - (len(names) - 1) / 2) * w for i in range(len(buckets))]
        ax.bar(xs, vals, w, label=LABELS.get(n, n))
    ax.set_xticks(range(len(buckets)))
    ax.set_xticklabels(buckets)
    ax.set_ylabel("Flip rate, %")
    ax.set_title("Доля ответов, изменивших верность при перестановке таблиц")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "schema_order_flip_by_tables.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--test", required=True)
    r.add_argument("--db_root", required=True, help="папка database/ Spider: <db_id>/<db_id>.sqlite")
    r.add_argument("--adapter", action="append", default=[], help="имя=путь к LoRA (папка с adapter_config.json)")
    r.add_argument("--variants", default="", help="через запятую; по умолчанию base и все адаптеры")
    r.add_argument("--conditions", default="original,reversed,shuffle1,shuffle2")
    r.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    r.add_argument("--out", default="results/schema_order")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--batch_size", type=int, default=16)
    r.add_argument("--max_new_tokens", type=int, default=256)
    r.add_argument("--timeout", type=float, default=5.0)
    r.add_argument("--overwrite", action="store_true")
    s = sub.add_parser("summarize")
    s.add_argument("--test", default="")
    s.add_argument("--out", default="results/schema_order")
    a = ap.parse_args(argv)
    run(a) if a.cmd == "run" else summarize(a)


if __name__ == "__main__":
    main()
