"""Evaluate a full Qwen2.5 HF checkpoint on the official Spider 1.0 test in Kaggle.

This standalone runner uses the project v3 prompt, SQL parser and scoring code
from Pavel-V418/BaseModel-vs-SFT at 1bf6018f71a58551ca6f66077c7a1839a68f1f88.
Run with --help for the available phases and inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import zipfile
from collections import Counter
from contextlib import closing, contextmanager
from importlib.metadata import version
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Iterable
from urllib.request import urlopen

SOURCE_COMMIT = "1bf6018f71a58551ca6f66077c7a1839a68f1f88"
SPIDER_DRIVE_ID = "1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J"
SPIDER_SOURCE = f"https://drive.google.com/file/d/{SPIDER_DRIVE_ID}/view"
SPIDER_SHA = "00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b"
TEST_SHA = "29d5638dbe53dd36b24ddef2384b7a365f2af65c085d044ab7b032f4c1bdcf06"
BATCH_SIZE = 16
MAX_NEW_TOKENS = 256
QUERY_TIMEOUT = 5.0
EVALUATION_VERSION = 3
DIFFICULTIES = ("easy", "medium", "hard", "extra")


PROMPT_TEMPLATE = "Схема базы:\n{schema}\n\nВопрос: {question}\nSQL:"

TYPE_MAP = {"text": "TEXT", "number": "INT", "time": "DATETIME", "boolean": "BOOL", "others": "TEXT"}

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")



TEST_SIZE = 2147
TEST_DATABASES = 40
SMOKE_SIZE = 24
CHUNK = 128
SEED = 42
KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORK = Path("/kaggle/working/full_ft_spider_test_v3")
LOG = logging.getLogger("spider_test")

# The functions below retain the relevant project v3 code.
def db_path(db_id: str, spider_dir: Path) -> Path:
    """Путь к SQLite-базе: <spider_dir>/database/<db_id>/<db_id>.sqlite"""
    return Path(spider_dir) / "database" / db_id / f"{db_id}.sqlite"


def _q(name: str) -> str:
    """Имя как есть, а если в нём пробел или спецсимвол, то в двойных кавычках."""
    return name if _IDENT_RE.match(name) else '"' + name.replace('"', '""') + '"'


def _flatten(items) -> list[int]:
    out = []
    for x in items:
        out.extend(_flatten(x) if isinstance(x, (list, tuple)) else [x])
    return out


def clean_sql(sql: str) -> str:
    """Пробелы по краям и ; в конце убрать, пробельные последовательности схлопнуть.
    Регистр, кавычки и псевдонимы не трогаем."""
    sql = sql.strip().rstrip(";").strip()
    return re.sub(r"\s+", " ", sql)


def build_prompt(schema: str, question: str) -> str:
    return PROMPT_TEMPLATE.format(schema=schema, question=question.strip())


def build_completion(gold_sql: str) -> str:
    # Пробел в начале обязателен (после "SQL:"). EOS добавит TRL.
    return " " + clean_sql(gold_sql)


def schema_to_text(t: dict) -> str:
    """Render original Spider names, types, and keys as one CREATE TABLE per line."""
    tables = t["table_names_original"]
    cols = t["column_names_original"]  # [[table_idx, name], ...], cols[0] = [-1, "*"]
    types = t["column_types"]
    pks = set(_flatten(t["primary_keys"]))
    fks = t["foreign_keys"]  # [[col_idx, ref_col_idx], ...]

    lines = []
    for ti, table in enumerate(tables):
        col_ids = [ci for ci, (tj, _) in enumerate(cols) if tj == ti]
        table_pks = [ci for ci in col_ids if ci in pks]
        parts = []
        for ci in col_ids:
            part = f"{_q(cols[ci][1])} {TYPE_MAP.get(types[ci], 'TEXT')}"
            if len(table_pks) == 1 and ci in pks:
                part += " PRIMARY KEY"
            parts.append(part)
        if len(table_pks) > 1:
            parts.append("PRIMARY KEY (" + ", ".join(_q(cols[ci][1]) for ci in table_pks) + ")")
        for src, ref in fks:
            if cols[src][0] == ti:
                ref_table = tables[cols[ref][0]]
                parts.append(
                    f"FOREIGN KEY ({_q(cols[src][1])}) REFERENCES {_q(ref_table)}({_q(cols[ref][1])})"
                )
        lines.append(f"CREATE TABLE {_q(table)} (" + ", ".join(parts) + ");")

    return "\n".join(lines)


def make_test_records(raw: list[dict], tables: dict[str, dict]) -> list[dict]:
    schemas = {db_id: schema_to_text(table) for db_id, table in tables.items()}
    return [
        {
            "id": f"test_{index:04d}",
            "db_id": example["db_id"],
            "difficulty": eval_hardness(example["sql"]),
            "question": example["question"].strip(),
            "gold_sql": clean_sql(example["query"]),
            "prompt": build_prompt(schemas[example["db_id"]], example["question"]),
            "completion": build_completion(example["query"]),
        }
        for index, example in enumerate(raw, start=1)
    ]


AGG_OPS = ("none", "max", "min", "count", "sum", "avg")
WHERE_OPS = ("not", "between", "=", ">", "<", ">=", "<=", "!=", "in", "like", "is", "exists")


def has_agg(unit):
    return unit[0] != AGG_OPS.index("none")


def count_agg(units):
    return len([unit for unit in units if has_agg(unit)])


def get_nestedSQL(sql):
    nested = []
    for cond_unit in sql["from"]["conds"][::2] + sql["where"][::2] + sql["having"][::2]:
        if type(cond_unit[3]) is dict:
            nested.append(cond_unit[3])
        if type(cond_unit[4]) is dict:
            nested.append(cond_unit[4])
    if sql["intersect"] is not None:
        nested.append(sql["intersect"])
    if sql["except"] is not None:
        nested.append(sql["except"])
    if sql["union"] is not None:
        nested.append(sql["union"])
    return nested


def count_component1(sql):
    count = 0
    if len(sql["where"]) > 0:
        count += 1
    if len(sql["groupBy"]) > 0:
        count += 1
    if len(sql["orderBy"]) > 0:
        count += 1
    if sql["limit"] is not None:
        count += 1
    if len(sql["from"]["table_units"]) > 0:  # JOIN
        count += len(sql["from"]["table_units"]) - 1

    ao = sql["from"]["conds"][1::2] + sql["where"][1::2] + sql["having"][1::2]
    count += len([token for token in ao if token == "or"])
    cond_units = sql["from"]["conds"][::2] + sql["where"][::2] + sql["having"][::2]
    count += len([cond_unit for cond_unit in cond_units if cond_unit[1] == WHERE_OPS.index("like")])
    return count


def count_component2(sql):
    return len(get_nestedSQL(sql))


def count_others(sql):
    count = 0
    # number of aggregation
    agg_count = count_agg(sql["select"][1])
    agg_count += count_agg(sql["where"][::2])
    agg_count += count_agg(sql["groupBy"])
    if len(sql["orderBy"]) > 0:
        agg_count += count_agg(
            [unit[1] for unit in sql["orderBy"][1] if unit[1]]
            + [unit[2] for unit in sql["orderBy"][1] if unit[2]]
        )
    agg_count += count_agg(sql["having"])
    if agg_count > 1:
        count += 1
    # number of select columns
    if len(sql["select"][1]) > 1:
        count += 1
    # number of where conditions
    if len(sql["where"]) > 1:
        count += 1
    # number of group by clauses
    if len(sql["groupBy"]) > 1:
        count += 1
    return count


def eval_hardness(sql):
    c1 = count_component1(sql)
    c2 = count_component2(sql)
    others = count_others(sql)

    if c1 <= 1 and others == 0 and c2 == 0:
        return "easy"
    elif (others <= 2 and c1 <= 1 and c2 == 0) or (c1 <= 2 and others < 2 and c2 == 0):
        return "medium"
    elif (
        (others > 2 and c1 <= 2 and c2 == 0)
        or (2 < c1 <= 3 and others <= 2 and c2 == 0)
        or (c1 <= 1 and others == 0 and c2 <= 1)
    ):
        return "hard"
    else:
        return "extra"


_SQL_FENCE = re.compile(r"\x60{3}sql\s*(.*?)\s*(?:\x60{3}|$)", re.IGNORECASE | re.DOTALL)
_SQL_BOUNDARIES = re.compile(
    r"--[^\r\n]*|/\*.*?(?:\*/|$)"
    r"|'(?:''|[^'])*(?:'|$)"
    r'|"(?:""|[^"])*(?:"|$)'
    r"|`(?:``|[^`])*(?:`|$)|\[[^\]]*(?:\]|$)"
    r"|(?P<open>\()|(?P<close>\))|(?P<blank>\r?\n\r?\n)"
    r"|(?P<stop>;|Вопрос:|<\|endoftext\|>)",
    re.DOTALL,
)


def extract_sql(model_output: str) -> str:
    """Extract fenced SQL when present, then stop at the first end marker."""
    text = model_output or ""
    fenced = _SQL_FENCE.search(text)
    if fenced:
        text = fenced.group(1)

    depth = 0
    for token in _SQL_BOUNDARIES.finditer(text):
        kind = token.lastgroup
        if kind == "stop" or (kind == "blank" and depth == 0):
            return text[:token.start()].strip()
        if kind == "open":
            depth += 1
        elif kind == "close":
            depth = max(0, depth - 1)
    return text.strip()


def normalize_sql(sql: str) -> str:
    """Normalize case, whitespace, and terminal semicolons for exact match."""
    return re.sub(r"\s+", " ", clean_sql(sql)).strip().casefold()


def _canonical_value(value: Any) -> Any:
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        rounded = round(float(value), 6)
        return 0.0 if rounded == 0 else rounded
    return value


def _canonical_row(row: Iterable[Any]) -> tuple[Any, ...]:
    return tuple(_canonical_value(value) for value in row)


def results_match(
    predicted: Iterable[Iterable[Any]],
    gold: Iterable[Iterable[Any]],
    *,
    ordered: bool,
) -> bool:
    """Compare rows while retaining duplicates; optionally preserve row order."""
    pred_rows = [_canonical_row(row) for row in predicted]
    gold_rows = [_canonical_row(row) for row in gold]
    if ordered:
        return pred_rows == gold_rows
    return Counter(pred_rows) == Counter(gold_rows)


def metric_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute execution accuracy, exact match, validity, and stop rates."""
    def rates(group: list[dict[str, Any]]) -> dict[str, float]:
        total = len(group)
        if not total:
            return {
                "execution_accuracy": 0.0,
                "exact_match": 0.0,
                "valid_sql_rate": 0.0,
                "stop_rate": 0.0,
            }
        return {
            "execution_accuracy": sum(bool(row["exec_match"]) for row in group) / total,
            "exact_match": sum(bool(row["exact_match"]) for row in group) / total,
            "valid_sql_rate": sum(bool(row["exec_ok"]) for row in group) / total,
            "stop_rate": sum(bool(row["stopped"]) for row in group) / total,
        }

    return {
        "overall": rates(rows),
        "by_difficulty": {
            difficulty: rates([row for row in rows if row.get("difficulty") == difficulty])
            for difficulty in DIFFICULTIES
        },
    }


def _read_connection(database: Path, timeout: float = QUERY_TIMEOUT, *, text_errors="surrogateescape") -> sqlite3.Connection:
    """Open a read-only connection with an interrupt deadline for one query."""
    uri = f"{database.resolve().as_uri()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    # Keep invalid UTF-8 bytes distinct from each other and from SQLite BLOBs.
    connection.text_factory = lambda value: value.decode("utf-8", errors=text_errors)
    # Sort/group temporary tables stay in memory, including restricted runtimes.
    connection.execute("PRAGMA temp_store=MEMORY")
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
    connection.set_authorizer(
        lambda action, _a, _b, _database, _trigger:
        sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY
    )
    deadline = time.monotonic() + timeout
    connection.set_progress_handler(lambda: int(time.monotonic() > deadline), 1_000)
    return connection


def _query_rows(database: Path, sql: str, timeout: float = QUERY_TIMEOUT) -> list[tuple[Any, ...]]:
    connection = _read_connection(database, timeout)
    try:
        cursor = connection.execute(sql)
        if cursor.description is None:
            raise sqlite3.OperationalError("Expected a result-producing read query")
        return cursor.fetchall()
    finally:
        connection.close()


def _generation_eos_id(model: Any, tokenizer: Any) -> Any:
    """Use the model stop IDs, falling back to the tokenizer when unspecified."""
    configured = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    return tokenizer.eos_token_id if configured is None else configured


def _generate(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    batch_size: int = BATCH_SIZE,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> list[tuple[str, bool]]:
    import torch

    tokenizer.padding_side = "left"
    eos_id = _generation_eos_id(model, tokenizer)
    eos_ids = set(eos_id if isinstance(eos_id, (tuple, list)) else [eos_id]) if eos_id is not None else set()
    pad_id = tokenizer.pad_token_id
    if pad_id is None and eos_id is not None:
        pad_id = eos_id[0] if isinstance(eos_id, (tuple, list)) else eos_id

    model.eval()
    generated_results: list[tuple[str, bool]] = []
    started = time.monotonic()
    for start in range(0, len(prompts), batch_size):
        encoded = tokenizer(
            prompts[start : start + batch_size],
            return_tensors="pt",
            padding=True,
            truncation=False,
        )
        device = model.get_input_embeddings().weight.device
        encoded = {key: value.to(device) for key, value in encoded.items()}
        prompt_width = encoded["input_ids"].shape[1]
        with torch.inference_mode():
            output = model.generate(
                **encoded,
                do_sample=False,
                num_beams=1,
                max_new_tokens=max_new_tokens,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )

        for sequence in output[:, prompt_width:]:
            token_ids = sequence.tolist()
            eos_positions = [i for i, token_id in enumerate(token_ids) if token_id in eos_ids]
            stopped = bool(eos_positions and eos_positions[0] < max_new_tokens - 1)
            content_ids = token_ids[:eos_positions[0]] if eos_positions else token_ids
            generated_results.append(
                (tokenizer.decode(content_ids, skip_special_tokens=True), stopped)
            )
        completed = min(start + batch_size, len(prompts))
        elapsed = time.monotonic() - started
        remaining = elapsed / completed * (len(prompts) - completed)
        print(f"Generated {completed}/{len(prompts)} | elapsed {elapsed:.1f}s | remaining ~{remaining:.1f}s", flush=True)
    return generated_results


def evaluate_records(
    records: list[dict[str, Any]],
    generations: list[tuple[str, bool]],
    *,
    timeout: float = QUERY_TIMEOUT,
    database_resolver,
) -> list[dict[str, Any]]:
    """Execute predicted/gold SQL and return the requested per-example fields."""
    if len(records) != len(generations):
        raise ValueError("The number of generations must match the number of records.")

    evaluated = []
    for index, (example, (raw_output, stopped)) in enumerate(zip(records, generations)):
        pred_sql = extract_sql(raw_output)
        gold_sql = example.get("gold_sql", "")
        database = Path(database_resolver(example["db_id"]))

        try:
            pred_rows = _query_rows(database, pred_sql, timeout)
            exec_ok = True
        except (sqlite3.Error, OSError, TimeoutError):
            pred_rows = []
            exec_ok = False

        try:
            gold_rows = _query_rows(database, gold_sql, timeout)
            gold_ok = True
        except (sqlite3.Error, OSError, TimeoutError):
            gold_rows = []
            gold_ok = False

        ordered = bool(re.search(r"\bORDER\s+BY\b", gold_sql, re.IGNORECASE))
        exec_match = bool(
            exec_ok and gold_ok and results_match(pred_rows, gold_rows, ordered=ordered)
        )
        evaluated.append({
            "id": example.get("id", index),
            "difficulty": example.get("difficulty", "unknown"),
            "question": example.get("question", ""),
            "raw_output": raw_output,
            "pred_sql": pred_sql,
            "gold_sql": gold_sql,
            "exec_ok": exec_ok,
            "exec_match": exec_match,
            "exact_match": normalize_sql(pred_sql) == normalize_sql(gold_sql),
            "stopped": bool(stopped),
        })
    return evaluated


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_bytes("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8"))


def checked_spider_archive(explicit: Path | None, download: bool, work: Path) -> Path:
    if explicit is not None:
        archive = explicit
    elif download:
        archive = work / "spider_data.zip"
        if not archive.is_file():
            url = f"https://drive.usercontent.google.com/download?id={SPIDER_DRIVE_ID}&export=download&confirm=t"
            LOG.info("Downloading the archive linked by Yale LILY")
            with tempfile.TemporaryDirectory(dir=work) as temporary:
                candidate = Path(temporary) / archive.name
                with urlopen(url, timeout=60) as source, candidate.open("wb") as target:
                    shutil.copyfileobj(source, target)
                if sha256(candidate) != SPIDER_SHA:
                    raise ValueError("Google Drive did not return the expected archive. Use the official link and Kaggle Input.")
                candidate.replace(archive)
    else:
        matches = sorted(KAGGLE_INPUT.rglob("spider_data.zip"))
        if len(matches) != 1:
            raise ValueError(f"Found {len(matches)} copies under {KAGGLE_INPUT}. "
                             "Use --spider-archive PATH or --download-spider.")
        archive = matches[0]
    if not archive.is_file() or sha256(archive) != SPIDER_SHA:
        raise ValueError(f"Expected original Spider archive with SHA-256 {SPIDER_SHA}: {archive}")
    return archive


def prepare_test(archive: Path, folder: Path) -> tuple[list[dict], dict]:
    """Prepare only official test rows, preserving their order and v3 prompt bytes."""
    with zipfile.ZipFile(archive) as source:
        def read(name: str):
            return json.loads(source.read(f"spider_data/{name}"))

        test = read("test.json")
        databases = {row["db_id"] for row in test}
        excluded = {row["db_id"] for name in ("train_spider.json", "train_others.json", "dev.json")
                    for row in read(name)}
        if len(test) != TEST_SIZE or len(databases) != TEST_DATABASES or databases & excluded:
            raise ValueError("Unexpected Spider test count, database count or train/dev overlap")
        raw_tables = [table for table in read("test_tables.json") if table["db_id"] in databases]
        tables = {table["db_id"]: table for table in raw_tables}
        if len(raw_tables) != TEST_DATABASES or tables.keys() != databases:
            raise ValueError("Missing or duplicate schema for a Spider test database")
        database_hashes = {}
        for db_id in sorted(databases):
            target = db_path(db_id, folder)
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(f"spider_data/test_database/{db_id}/{db_id}.sqlite") as stream, target.open("wb") as file:
                shutil.copyfileobj(stream, file)
            database_hashes[db_id] = sha256(target)
            with closing(sqlite3.connect(f"{target.resolve().as_uri()}?mode=ro", uri=True)) as connection:
                if connection.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                    raise ValueError(f"SQLite quick_check failed: {db_id}")

    records = make_test_records(test, tables)
    test_path = folder / "test.jsonl"
    _write_jsonl(test_path, records)
    if sha256(test_path) != TEST_SHA:
        raise ValueError(f"Prepared prompts do not match the project v3 SHA-256 {TEST_SHA}")
    for row in records:
        try:
            _query_rows(db_path(row["db_id"], folder), row["gold_sql"])
        except (sqlite3.Error, OSError) as error:
            raise ValueError(f"Gold SQL failed for {row['id']} ({row['db_id']}): {error}") from error
    LOG.info("Verified %d questions, %d SQLite databases and all gold SQL", len(records), len(databases))
    return records, {
        "dataset_split": "Spider 1.0 test",
        "full_test_examples": len(records),
        "full_test_databases": len(databases),
        "full_test_sha256": TEST_SHA,
        "spider_archive_sha256": SPIDER_SHA,
        "spider_archive_source": SPIDER_SOURCE,
        "database_sha256": database_hashes,
    }


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def checkpoint_files(checkpoint: Path) -> dict[str, Path]:
    if not checkpoint.is_dir() or not (checkpoint / "config.json").is_file():
        raise ValueError("Use the HF checkpoint directory containing config.json and full safetensors weights.")
    if (checkpoint / "adapter_config.json").exists():
        raise ValueError("Export the full model to a clean HF directory. Found adapter_config.json.")
    config = read_json(checkpoint / "config.json")
    if config.get("model_type") != "qwen2" or config.get("quantization_config"):
        raise ValueError("Expected a Qwen2.5 causal LM export with model_type=qwen2 and unquantized weights.")

    names = {"config.json", "tokenizer_config.json"}
    if (checkpoint / "model.safetensors").is_file():
        names.add("model.safetensors")
    else:
        index = "model.safetensors.index.json"
        if not (checkpoint / index).is_file():
            raise ValueError("Expected model.safetensors or model.safetensors.index.json in the HF directory.")
        weight_map = read_json(checkpoint / index).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Missing weight_map in {index}")
        if any(not isinstance(name, str) or not re.fullmatch(r"[\w.-]+\.safetensors", name)
               for name in weight_map.values()):
            raise ValueError(f"Invalid shard filename in {index}")
        names.update(weight_map.values())
        names.add(index)
    if (checkpoint / "tokenizer.json").is_file():
        names.add("tokenizer.json")
    else:
        names.update({"vocab.json", "merges.txt"})
    for name in ("vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json", "generation_config.json"):
        if (checkpoint / name).is_file():
            names.add(name)
    files = {name: checkpoint / name for name in sorted(names)}
    missing = [name for name, path in files.items() if not path.is_file() or not path.stat().st_size]
    if missing:
        raise ValueError(f"Missing or empty checkpoint files: {', '.join(missing)}")
    return files


def gpu_settings(torch, requested: str) -> tuple[str, dict]:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Enable a Kaggle GPU and expose one device with CUDA_VISIBLE_DEVICES=0.")
    capability = torch.cuda.get_device_capability(0)
    bf16_supported = capability[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = ("bf16" if bf16_supported else "fp16") if requested == "auto" else requested
    if dtype == "bf16" and not bf16_supported:
        raise ValueError("This GPU does not support native BF16. Select --dtype fp16 or --dtype auto.")
    return dtype, {
        "gpu": torch.cuda.get_device_name(0),
        "gpu_compute_capability": list(capability),
        "cuda_version": torch.version.cuda,
        "dtype": dtype,
        "versions": {name: version(name) for name in ("torch", "transformers", "accelerate", "tokenizers", "safetensors")},
    }


def load_full_model(checkpoint: Path, dtype: str, torch):
    import numpy as np
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    if tokenizer.eos_token_id is None:
        raise ValueError("The checkpoint tokenizer has no EOS token.")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model, info = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        dtype=torch.bfloat16 if dtype == "bf16" else torch.float16,
        device_map={"": 0},
        use_safetensors=True,
        local_files_only=True,
        trust_remote_code=False,
        output_loading_info=True,
    )
    problems = {key: info[key] for key in ("missing_keys", "mismatched_keys", "unexpected_keys", "error_msgs")
                if info.get(key)}
    if problems or any(parameter.device.type != "cuda" for parameter in model.parameters()):
        raise RuntimeError(f"Full checkpoint did not load cleanly onto CUDA: {problems}")
    eos_id = _generation_eos_id(model, tokenizer)
    # Keep the v3 stop IDs and neutralize checkpoint-specific decoding overrides.
    model.generation_config = GenerationConfig(eos_token_id=eos_id, bos_token_id=model.config.bos_token_id)
    return model, tokenizer


def score(records: list[dict], generations: list[tuple[str, bool]], folder: Path) -> list[dict]:
    rows = evaluate_records(records, generations, database_resolver=lambda db: db_path(db, folder))
    for record, row in zip(records, rows):
        row["db_id"] = record["db_id"]
        if not row["pred_sql"]:
            row["error_category"] = "empty_sql"
        elif not row["exec_ok"]:
            row["error_category"] = "sqlite_error_or_timeout"
        elif not row["exec_match"]:
            row["error_category"] = "result_mismatch"
        else:
            row["error_category"] = None
    return rows


def run_model(checkpoint: Path, records: list[dict], folder: Path, output: Path,
              metadata: dict, torch) -> dict:
    chunks = output / "checkpoints"
    spec = chunks / "spec.json"
    chunks.mkdir(exist_ok=True)
    if spec.is_file():
        if read_json(spec) != metadata:
            raise ValueError(f"Run settings, code, environment or checkpoint differ. Choose a new --output-root: {output}")
    elif any(chunks.glob("[0-9]*.json")):
        raise ValueError(f"Checkpoint chunks exist without spec.json: {chunks}")
    else:
        _write_json(spec, metadata)

    model = tokenizer = None
    combined = []
    elapsed = 0.0
    peak = 0
    tokens = None
    for start in range(0, len(records), CHUNK):
        batch = records[start:start + CHUNK]
        chunk_path = chunks / f"{start:05d}.json"
        if chunk_path.is_file():
            saved = read_json(chunk_path)
            rows = saved["rows"]
            if len(rows) != len(batch) or any(
                any(row[key] != record[key] for key in ("id", "db_id", "question", "gold_sql", "difficulty"))
                for row, record in zip(rows, batch)
            ):
                raise ValueError(f"Saved chunk differs from test records: {chunk_path}")
        else:
            if model is None:
                torch.cuda.reset_peak_memory_stats()
                model, tokenizer = load_full_model(checkpoint, metadata["dtype"], torch)
                LOG.info("Full HF model loaded on %s", metadata["gpu"])
            torch.cuda.synchronize()
            began = time.perf_counter()
            generations = _generate(model, tokenizer, [row["prompt"] for row in batch])
            torch.cuda.synchronize()
            saved = {
                "inference_seconds": time.perf_counter() - began,
                "peak_vram_reserved_bytes": torch.cuda.max_memory_reserved(),
                "generation_tokens": {"eos_token_id": _generation_eos_id(model, tokenizer),
                                      "pad_token_id": tokenizer.pad_token_id},
                "rows": score(batch, generations, folder),
            }
            _write_json(chunk_path, saved)
        if tokens is not None and saved["generation_tokens"] != tokens:
            raise ValueError(f"Saved token settings differ: {chunk_path}")
        tokens = saved["generation_tokens"]
        combined.extend(saved["rows"])
        elapsed += saved["inference_seconds"]
        peak = max(peak, saved["peak_vram_reserved_bytes"])
        LOG.info("Saved %d/%d predictions", len(combined), len(records))

    predictions = output / "predictions.jsonl"
    temporary = predictions.with_suffix(".tmp")
    _write_jsonl(temporary, combined)
    temporary.replace(predictions)
    metrics = {
        **metadata,
        **metric_summary(combined),
        "execution_correct": sum(row["exec_match"] for row in combined),
        "difficulty_counts": dict(Counter(row["difficulty"] for row in combined)),
        "generation_tokens": tokens,
        "predictions_sha256": sha256(predictions),
        "inference_seconds": elapsed,
        "seconds_per_example": elapsed / len(combined),
        "peak_vram_reserved_bytes": peak,
    }
    _write_json(output / "metrics.json", metrics)
    LOG.info("Project v3 Execution Accuracy: %.2f%% (%d/%d)", metrics["overall"]["execution_accuracy"] * 100,
             metrics["execution_correct"], len(combined))
    return metrics


def verify_bundle(bundle: Path, sidecar: Path) -> dict:
    checksum = sidecar.read_text(encoding="utf-8").strip().split()
    if checksum != [sha256(bundle), bundle.name]:
        raise ValueError(f"ZIP SHA-256 check failed: {bundle}")
    with zipfile.ZipFile(bundle) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        files = manifest["files_sha256"]
        expected = {"test.jsonl", "predictions.jsonl", "metrics.json", "run.log"}
        if files.keys() != expected or sorted(archive.namelist()) != sorted(expected | {"manifest.json"}):
            raise ValueError("ZIP file list does not match the result manifest.")
        for name, digest in files.items():
            with archive.open(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"Member SHA-256 check failed: {name}")
    return manifest


def package(output: Path, metrics: dict) -> None:
    names = ("test.jsonl", "predictions.jsonl", "metrics.json", "run.log")
    manifest = {
        "format_version": 1,
        "phase": metrics["phase"],
        "num_examples": metrics["num_examples"],
        "source_commit": SOURCE_COMMIT,
        "runner_sha256": metrics["runner_sha256"],
        "spider_archive_sha256": SPIDER_SHA,
        "full_test_sha256": TEST_SHA,
        "checkpoint_sha256": metrics["checkpoint_sha256"],
        "files_sha256": {name: sha256(output / name) for name in names},
    }
    manifest_path = output / "manifest.json"
    _write_json(manifest_path, manifest)
    bundle = output / f"spider_test_{metrics['phase']}.zip"
    sidecar = bundle.with_suffix(".zip.sha256")
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        temporary_bundle = Path(temporary) / bundle.name
        temporary_sidecar = Path(temporary) / sidecar.name
        with zipfile.ZipFile(temporary_bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name in (*names, manifest_path.name):
                archive.write(output / name, name)
        temporary_sidecar.write_bytes(f"{sha256(temporary_bundle)}  {bundle.name}\n".encode("ascii"))
        verify_bundle(temporary_bundle, temporary_sidecar)
        temporary_bundle.replace(bundle)
        temporary_sidecar.replace(sidecar)
    print(f"Verified {bundle} and {sidecar}", flush=True)


@contextmanager
def lock_output(output: Path):
    """Allow restart after interruption, but prevent parallel writers to one phase."""
    with (output / ".run.lock").open("a+b") as stream:
        try:
            if sys.platform == "win32":
                import msvcrt

                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Cannot lock {output}. Check for another run using this output.") from error
        yield


def run_phase(args, output: Path) -> None:
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    archive = checked_spider_archive(args.spider_archive, args.download_spider, work)
    with tempfile.TemporaryDirectory(prefix="spider-test-", dir=work) as temporary:
        folder = Path(temporary)
        records, metadata = prepare_test(archive, folder)
        if args.phase == "smoke":
            records = records[:SMOKE_SIZE]
        dataset = output / "test.jsonl"
        temporary_dataset = dataset.with_suffix(".tmp")
        _write_jsonl(temporary_dataset, records)
        temporary_dataset.replace(dataset)
        metadata.update({
            "phase": args.phase,
            "source_commit": SOURCE_COMMIT,
            "runner_sha256": sha256(Path(__file__)),
            "dataset_sha256": sha256(dataset),
            "num_examples": len(records),
            "evaluation_version": EVALUATION_VERSION,
            "sqlite_version": sqlite3.sqlite_version,
            "python_version": sys.version.split()[0],
            "query_timeout_seconds": QUERY_TIMEOUT,
        })
        checkpoint = args.checkpoint.resolve() if args.checkpoint is not None else None
        if checkpoint is not None:
            files = checkpoint_files(checkpoint)
            LOG.info("Hashing full checkpoint files at %s", checkpoint)
            metadata["checkpoint_sha256"] = {name: sha256(path) for name, path in files.items()}
            config = read_json(files["config.json"])
            metadata["checkpoint_config_origin"] = config.get("_name_or_path")
        if args.phase == "prepare":
            _write_json(output / "manifest.json", metadata)
            return

        import torch

        _, gpu = gpu_settings(torch, args.dtype)
        metadata.update(gpu)
        LOG.info("%s inference on %s (%s)", args.phase, metadata["gpu"], metadata["dtype"])
        metadata.update({
            "model": checkpoint.name,
            "fine_tuning": "full",
            "mode": "zero",
            "chat_template": False,
            "tokenizer_source": "local_checkpoint",
            "generation": {"do_sample": False, "num_beams": 1, "max_new_tokens": MAX_NEW_TOKENS,
                           "batch_size": BATCH_SIZE, "padding_side": "left", "seed": SEED,
                           "chunk_size": CHUNK},
        })
        metrics = run_model(checkpoint, records, folder, output, metadata, torch)
        package(output, metrics)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("prepare", "smoke", "full", "verify"))
    data = parser.add_mutually_exclusive_group()
    data.add_argument("--spider-archive", type=Path, help="Original spider_data.zip, e.g. under /kaggle/input")
    data.add_argument("--download-spider", action="store_true", help="Download from the official Yale LILY link")
    parser.add_argument("--checkpoint", type=Path, help="HF directory with full safetensors and the saved tokenizer")
    parser.add_argument("--dtype", choices=("auto", "fp16", "bf16"), default="auto")
    parser.add_argument("--work-dir", type=Path, default=KAGGLE_WORK / "work")
    parser.add_argument("--output-root", type=Path, default=KAGGLE_WORK / "results",
                        help="Output root with one subdirectory per phase")
    parser.add_argument("--bundle", type=Path, help="Result ZIP for verify; requires its adjacent .zip.sha256")
    args = parser.parse_args(argv)
    if args.phase == "verify":
        if args.bundle is None:
            parser.error("--phase verify requires --bundle")
        manifest = verify_bundle(args.bundle, args.bundle.with_suffix(".zip.sha256"))
        print(f"Verified {args.bundle}: {manifest['phase']}, {manifest['num_examples']} examples")
        return 0
    if args.bundle is not None:
        parser.error("--bundle is only used in verify")
    if args.phase in {"smoke", "full"} and args.checkpoint is None:
        parser.error("smoke and full require --checkpoint")

    output = args.output_root.resolve() / args.phase
    output.mkdir(parents=True, exist_ok=True)
    with lock_output(output), closing(logging.FileHandler(output / "run.log", encoding="utf-8")) as log_file:
        console = logging.StreamHandler()
        formatter = logging.Formatter("%(asctime)s %(message)s")
        LOG.setLevel(logging.INFO)
        LOG.propagate = False
        for handler in (console, log_file):
            handler.setFormatter(formatter)
            LOG.addHandler(handler)
        try:
            run_phase(args, output)
        except Exception:
            LOG.exception("%s failed", args.phase)
            return 1
        finally:
            LOG.removeHandler(console)
            LOG.removeHandler(log_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
