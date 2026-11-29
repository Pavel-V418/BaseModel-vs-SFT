# Эксперимент 2. Оценка моделей и способов генерации

Участник №2 оценил пять конфигураций Qwen2.5‑0.5B на Spider dev (1 034 вопроса) и Spider 1.0 test (2 147 вопросов, 40 баз). Для каждого запуска сохранены ответы по вопросам и проектные метрики оценщика v3.

| Конфигурация | Spider dev | Spider test |
| --- | ---: | ---: |
| Base zero-shot | 24,56% (254 / 1 034) | 22,08% (474 / 2 147) |
| Base 4-shot | 20,21% (209 / 1 034) | 18,07% (388 / 2 147) |
| Instruct zero-shot | 23,31% (241 / 1 034) | 24,64% (529 / 2 147) |
| SFT Original zero-shot | 49,42% (511 / 1 034) | 50,95% (1 094 / 2 147) |
| SFT Expanded zero-shot | 48,65% (503 / 1 034) | 46,30% (994 / 2 147) |

В этой серии SFT Original показала наибольшую Execution Accuracy на test. Base 4-shot выполнила верно 388 запросов, Base zero-shot — 474. Instruct оценивалась с чат-шаблоном, как зафиксировано в её метриках.

## Материалы

- [Spider dev](results/README.md) и [официальный Spider test](results/spider_test/README.md) — сводки, JSON с метриками и JSONL с ответами.
- [Аудит пересчёта и метрик Spider](results/evaluation_review.json) и [методика оценки](docs/evaluation.md).
- [Сравнение базовых 0.5B, 1.5B и 3B](docs/participant2_report.md) и [ноутбук Kaggle](evaluation/notebooks/kaggle_spider_base_sizes.ipynb) — дополнительная серия Base; она также используется в эксперименте 3.
- [Прогон Spider test в Colab](notebooks/colab_spider_test.ipynb) и [ноутбук дополнительных замеров](notebooks/colab_followup.ipynb).

## Повторный запуск

Используйте отдельный checkout [оценщика v3](https://github.com/Pavel-V418/BaseModel-vs-SFT/tree/1bf6018f71a58551ca6f66077c7a1839a68f1f88) и следуйте [инструкции](docs/evaluation.md). Для повторения нужны официальный архив Spider с SQLite и, для новой генерации SFT, соответствующие адаптеры. Команды из отчёта выполняются из корня checkout v3.

[Исходная ветка участника №2, коммит 5ebcb92](https://github.com/Pavel-V418/BaseModel-vs-SFT/tree/5ebcb9296e5c14a046f7bb68d9e604ebef35f1f2)
