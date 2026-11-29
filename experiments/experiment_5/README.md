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
