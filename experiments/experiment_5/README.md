# Эксперимент 5. Анализ ошибок и порядок таблиц

Участник №5 сравнил Base, SFT Original и SFT Expanded на 1 034 вопросах **Spider dev**. Для каждой модели проверены четыре порядка таблиц в промпте. Всего сохранено 12 408 результатов генерации.

| Модель | Исходный | Обратный | Перестановка 1 | Перестановка 2 |
| --- | ---: | ---: | ---: | ---: |
| Base | 24,9% | 24,6% | 24,1% | 25,6% |
| SFT Original | 49,3% | 48,3% | 46,1% | 48,9% |
| SFT Expanded | 48,7% | 47,3% | 48,7% | 47,1% |

В анализе ошибок отдельно показаны проблемы с JOIN, WHERE, агрегатами, столбцами и синтаксисом. В эксперименте с перестановкой таблиц показатель flip rate измеряет, как часто меняется верность ответа на отдельный вопрос.

- [Отчёт участника](docs/participant5.md) и [классификация ошибок](results/participant5/error_analysis_3models/report.md).
- [Сверка с замерами участника №2](results/participant5/error_analysis_vs_participant2/report.md).
- [Устойчивость к перестановке](results/participant5/schema_order/schema_order_report.md) и [график](results/participant5/schema_order/schema_order_accuracy.png).

Новые модули лежат в `src/` этого эксперимента. Из корня `experiment_5/` доступны команды `python -m src.error_analysis --help` и `python -m src.schema_order --help`. Входной `test.jsonl` с 1 034 вопросами dev есть в [общем архиве Expanded](../../data/spider_expanded_restored.zip). Серия использует собственную проверку SQL участника №5. Для общей таблицы на 2 147 вопросах см. [эксперимент 3](../experiment_3/README.md).

Gradio-демо и полный Kaggle-ноутбук доступны в [исходном коммите](https://github.com/Pavel-V418/BaseModel-vs-SFT/tree/4fad1ae210ba3b873c2be6ec0f70b4ccef0b6ab6).

## Воспроизведение

### Пересчёт по сохранённым ответам

GPU, веса моделей и SQLite-файлы для этого шага не нужны. Для графиков нужен `matplotlib`. Выполните команды в Bash из папки `experiments/experiment_5/`. Они сохранят новый отчёт во временную папку.

```bash
WORK="$(mktemp -d)"
python -m zipfile -e ../../data/spider_expanded_restored.zip "$WORK/input"

SOURCE=results/participant5/schema_order
mkdir -p "$WORK/schema_order"
cp "$SOURCE/"*__*_eval.jsonl "$WORK/schema_order/"
python -m src.schema_order summarize --out "$WORK/schema_order"

python -m src.error_analysis --test "$WORK/input/test.jsonl" \
  --run "Base=$SOURCE/base__original_eval.jsonl" \
  --run "SFT original=$SOURCE/sft__original_eval.jsonl" \
  --run "SFT expanded=$SOURCE/sft_expanded__original_eval.jsonl" \
  --out "$WORK/error_analysis"

echo "$WORK"
```

Сверьте `schema_order/schema_order_summary.json` и `error_analysis/summary.json` с [сохранённой сводкой перестановок](results/participant5/schema_order/schema_order_summary.json) и [сводкой ошибок](results/participant5/error_analysis_3models/summary.json). Входной `test.jsonl` содержит 1 034 вопроса Spider dev. При локальной проверке на Windows сводка перестановок совпала полностью, а два ответа SFT Original в анализе ошибок попали в категорию «несуществующий столбец» вместо «ошибка выполнения». Execution Accuracy сохранилась.

### Новый прогон моделей

Для новой генерации понадобятся GPU, PyTorch, Transformers, PEFT, базовая `Qwen/Qwen2.5-0.5B`, два адаптера и настоящие SQLite-базы Spider dev. Из корня репозитория подготовьте базы с помощью [скрипта скачивания](../../scripts/download_spider.sh) или распакуйте официальный Spider вручную. Вернитесь в `experiments/experiment_5/` и используйте переменную `WORK` с предыдущего шага. В переменных адаптеров укажите их фактические каталоги `final/`.

```bash
SFT_ORIGINAL=/path/to/sft_original/final
SFT_EXPANDED=/path/to/sft_expanded/final

CUDA_VISIBLE_DEVICES=0 python -m src.schema_order run \
  --test "$WORK/input/test.jsonl" --db_root ../../data/spider/database \
  --adapter "sft=$SFT_ORIGINAL" --adapter "sft_expanded=$SFT_EXPANDED" \
  --conditions original,reversed,shuffle1,shuffle2 --out "$WORK/new_schema_order"
python -m src.schema_order summarize --out "$WORK/new_schema_order"
```

Для классификации ошибок новой генерации повторите команду `src.error_analysis` с тремя файлами `*__original_eval.jsonl` из `$WORK/new_schema_order`. Полная серия даёт 12 файлов предсказаний. Ячейка Gradio для пересчёта метрик не требуется.
