"""Проверка архива spider_expanded_restored.zip без распаковки."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from zipfile import BadZipFile, ZipFile

REQUIRED_FIELDS = ("id", "db_id", "question", "gold_sql", "prompt", "completion")


def read_rows(archive, name):
    rows = {}
    for number, line in enumerate(archive.read(name).splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or any(
            not isinstance(row.get(key), str) or not row[key].strip()
            for key in REQUIRED_FIELDS
        ):
            raise ValueError(f"{name}:{number}: отсутствует обязательное поле")
        if row["id"] in rows:
            raise ValueError(f"{name}:{number}: повтор ID {row['id']}")
        rows[row["id"]] = row
    return rows


def example_key(row, normalize=False):
    question, sql = row["question"], row["gold_sql"]
    if normalize:
        question = " ".join(question.casefold().split())
        sql = " ".join(sql.casefold().split())
    return row["db_id"], question, sql


def duplicates(keys):
    return sum(count - 1 for count in Counter(keys).values())


def audit(path):
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        expected_counts = manifest["raw_counts"]
        names = [f"{split}.jsonl" for split in ("train", "val", "test", "val_used_300")]
        for name in names:
            if name not in manifest["files"]:
                raise ValueError(f"Нет контрольной суммы для {name}")
        for name, expected in manifest["files"].items():
            content = archive.read(name)
            if len(content) != expected["bytes"] or sha256(content).hexdigest() != expected["sha256"]:
                raise ValueError(f"Размер или SHA-256 не совпадает для {name}")
        train, val, dev, validation_used = (read_rows(archive, name) for name in names)

    splits = {"train": train, "val": val, "test": dev}
    counts = {split: len(rows) for split, rows in splits.items()}
    if counts != expected_counts:
        raise ValueError(f"Размеры сплитов {counts} не совпадают с манифестом")
    expected_val = manifest["parameters"]["model_val_size"]
    if len(validation_used) != expected_val or any(
        val.get(row_id) != row for row_id, row in validation_used.items()
    ):
        raise ValueError("val_used_300.jsonl должен быть подвыборкой из val.jsonl")

    databases = {}
    normalized_keys = {}
    statistics = {}
    for split, rows in splits.items():
        db_ids = {row["db_id"] for row in rows.values()}
        normalized = [example_key(row, normalize=True) for row in rows.values()]
        databases[split] = db_ids
        normalized_keys[split] = set(normalized)
        statistics[split] = {
            "rows": len(rows),
            "databases": len(db_ids),
            "exact_duplicate_rows": duplicates(example_key(row) for row in rows.values()),
            "normalized_duplicate_rows": duplicates(normalized),
        }

    overlaps = {}
    for left, right in combinations(splits, 2):
        common_databases = sorted(databases[left] & databases[right])
        common_examples = len(normalized_keys[left] & normalized_keys[right])
        overlaps[f"{left}/{right}"] = {
            "shared_databases": common_databases,
            "shared_normalized_examples": common_examples,
        }
    return {
        "archive_sha256": sha256(path.read_bytes()).hexdigest(),
        "splits": statistics,
        "archive_test_split": "Spider dev",
        "validation_used": len(validation_used),
        "overlaps": overlaps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    try:
        result = audit(args.archive)
    except (BadZipFile, KeyError, OSError, ValueError) as error:
        parser.exit(1, f"Аудит завершился с ошибкой: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(any(
        entry["shared_databases"] or entry["shared_normalized_examples"]
        for entry in result["overlaps"].values()
    ))


if __name__ == "__main__":
    raise SystemExit(main())
