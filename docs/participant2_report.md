# Сравнение Qwen2.5 Base на Spider test

На одних и тех же **2147 вопросах Spider 1.0 test** Base 0.5B получил 22,08% по проектной Execution Accuracy, Base 1.5B — 47,69%, Base 3B — 55,29%. У 3B на 713 совпавших результатов больше, чем у 0.5B (**+33,21 п. п.**), и на 163 больше, чем у 1.5B (**+7,59 п. п.**).

В контрольном прогоне 3B Base NF4 получил **51,37%**. Опубликованный SFT 3B при такой же загрузке весов получил **59,76%**. Разница составила **+8,38 п. п.** [Метрики и протокол контрольного прогона](#контрольный-прогон-qwen25-3b-base-в-nf4)

## Результаты

| Base-модель | Проектная Execution Accuracy | Прирост к 0.5B | Текстовый Exact Match | Valid SQL | Stop Rate |
|---|---:|---:|---:|---:|---:|
| [Qwen2.5-0.5B](../results/spider_test/base_0.5b_zero_eval_metrics.json) | 22,08% (474/2147) | — | 9,87% | 64,69% | 75,87% |
| [Qwen2.5-1.5B](../results/spider_test/base_1.5b_zero_eval_metrics.json) | 47,69% (1024/2147) | +25,62 п. п. | 14,72% | 81,93% | 51,56% |
| [Qwen2.5-3B](../results/spider_test/base_3b_zero_eval_metrics.json) | **55,29% (1187/2147)** | **+33,21 п. п.** | **17,98%** | **89,01%** | **99,49%** |

**Проектная Execution Accuracy** измеряет долю совпавших результатов выполнения SQL на исходных базах. **Текстовый Exact Match** проверяет совпадение нормализованного SQL. **Valid SQL** показывает долю запросов, выполнившихся без ошибки за отведённое время. **Stop Rate** показывает долю генераций, завершившихся по EOS до лимита токенов. [Методика оценщика](evaluation.md)

## Проектная Execution Accuracy по сложности

| Сложность | Вопросов | Base 0.5B | Base 1.5B | Base 3B |
|---|---:|---:|---:|---:|
| easy | 470 | 48,94% | 72,77% | **78,30%** |
| medium | 857 | 20,42% | 52,74% | **60,09%** |
| hard | 463 | 9,94% | 31,53% | **41,68%** |
| extra | 357 | 6,44% | 23,53% | **31,09%** |

## Метрики оценщиков Spider

| Base-модель | Spider legacy Execution Accuracy | Структурный Exact Match Spider |
|---|---:|---:|
| Qwen2.5-0.5B | 18,40% | 16,58% |
| Qwen2.5-1.5B | 37,49% | 30,79% |
| Qwen2.5-3B | **49,98%** | **40,29%** |

Legacy Execution Accuracy сопоставляет результаты с учётом разобранной структуры SQL и порядка значений. Структурный Exact Match сравнивает компоненты SQL по правилам Spider. Их значения рассчитаны на тех же ответах, что и проектные метрики. Для Test Suite Accuracy нужны дополнительные SQLite-базы. Эта метрика не вычислялась. [Аудит 0.5B](../results/evaluation_review.json) · [Аудит 1.5B и 3B](../results/spider_test/base_size_audit.json)

## Протокол и воспроизводимость

- Набор Spider 1.0 test содержит 2147 вопросов из 40 SQLite-баз. Для всех трёх размеров сверены порядок, ID, вопросы, сложность и эталонный SQL. Контрольная сумма подготовленного набора по SHA-256 — `29d5638dbe53dd36b24ddef2384b7a365f2af65c085d044ab7b032f4c1bdcf06`.
- Во всех замерах применены zero-shot и greedy-генерация с batch 16, левым padding, лимитом 256 новых токенов и seed 42. SQL выполняется в SQLite только на чтение с лимитом 5 секунд на запрос. [Оценщик v3, коммит `1bf6018`](https://github.com/Pavel-V418/BaseModel-vs-SFT/commit/1bf6018f71a58551ca6f66077c7a1839a68f1f88)
- 0.5B использует сохранённые ответы полного прогона в Colab, пересчитанные оценщиком v3. 1.5B и 3B прогнаны в Kaggle на Tesla T4 в FP16 по одному разу. [Ноутбук Kaggle](../evaluation/notebooks/kaggle_spider_base_sizes.ipynb) · [Журнал версии Kaggle](https://www.kaggle.com/code/shlalpha/spider-base-1-5b-and-3b-v3?scriptVersionId=375753321)
- Локальная проверка повторила исполнение SQL для всех 4294 сохранённых ответов 1.5B и 3B. Флаги и метрики совпали с Kaggle. Для 0.5B по v3 пересчитаны все 2147 ответов. Независимые повторы генерации 0.5B на Spider test охватывали первые 16 вопросов.

## Контрольный прогон Qwen2.5-3B Base в NF4

Для отделения эффекта обученного адаптера от различия в загрузке весов оценён Base 3B в NF4. Использована ревизия `3aab1f1954e9cc14eb9509a215f9e5ca08227a9b` и та же схема, что в замере SFT 3B, с 4-битным NF4, двойным квантованием и вычислениями FP16. Контрольный прогон выполнен без адаптера и без обучения. Сверены все 2147 вопросов, эталонные SQL, порядок, ревизия токенизатора, оценщик v3 и параметры генерации, включая сохранение каждых 128 вопросов. [Результаты команды](https://github.com/Pavel-V418/BaseModel-vs-SFT/tree/86b7580670544dafdcb9d44f0fd221ad0b26b598/results/comparison_results) · [Прогон Kaggle](https://www.kaggle.com/code/shlalpha/spider-base-3b-nf4-v3-control)

| Qwen2.5-3B | Проектная Execution Accuracy | Текстовый Exact Match | Valid SQL | Stop Rate |
|---|---:|---:|---:|---:|
| Base FP16 | 55,29% (1187/2147) | 17,98% | 89,01% | 99,49% |
| Base NF4 | 51,37% (1103/2147) | 14,16% | 85,28% | 95,20% |
| SFT NF4, опубликованный замер команды | 59,76% (1283/2147) | 40,38% | 82,21% | 99,95% |

При одинаковом NF4 инференсе разница **SFT − Base составила +8,38 п. п.** по проектной Execution Accuracy. Правильный результат был только у SFT на **398** вопросах и только у Base на **218**. Обе вернули правильный результат на 885 вопросах и ошиблись на 646. При переходе Base FP16 → Base NF4 изменение составило -3,91 п. п.

У SFT выросла доля правильных результатов и текстовых совпадений. Доля выполнившихся запросов изменилась с 85,28% до 82,21%. Для этой задачи результат запроса важнее, чем сам факт его выполнения.

| Сложность | Вопросов | Base FP16 | Base NF4 | SFT NF4 | SFT − Base NF4 |
|---|---:|---:|---:|---:|---:|
| easy | 470 | 78,30% | 73,83% | 85,74% | +11,91 п. п. |
| medium | 857 | 60,09% | 56,83% | 58,46% | +1,63 п. п. |
| hard | 463 | 41,68% | 37,58% | 52,48% | +14,90 п. п. |
| extra | 357 | 31,09% | 26,61% | 38,10% | +11,48 п. п. |

| Qwen2.5-3B | Spider legacy Execution Accuracy | Структурный Exact Match Spider |
|---|---:|---:|
| Base NF4 | 45,09% | 35,63% |
| SFT NF4 | 61,11% | 55,52% |

Локальный пересчёт SQL всех 2147 ответов Base NF4 воспроизвёл метрики Kaggle.
Версии Python, SQLite, CUDA и библиотек у двух NF4-конфигураций совпали.

[Предсказания Base NF4](../results/spider_test/base_3b_nf4_zero_eval.jsonl) · [Метрики Base NF4](../results/spider_test/base_3b_nf4_zero_eval_metrics.json) · [Аудит сравнения](../results/spider_test/base_3b_nf4_audit.json) · [Ноутбук NF4](../evaluation/notebooks/kaggle_spider_base_3b_nf4.ipynb)

## Файлы для команды

| Размер | Предсказания по вопросам | Метрики |
|---|---|---|
| 0.5B | [JSONL](../results/spider_test/base_0.5b_zero_eval.jsonl) | [JSON](../results/spider_test/base_0.5b_zero_eval_metrics.json) |
| 1.5B | [JSONL](../results/spider_test/base_1.5b_zero_eval.jsonl) | [JSON](../results/spider_test/base_1.5b_zero_eval_metrics.json) |
| 3B | [JSONL](../results/spider_test/base_3b_zero_eval.jsonl) | [JSON](../results/spider_test/base_3b_zero_eval_metrics.json) |

[Все результаты на GitHub](https://github.com/Pavel-V418/BaseModel-vs-SFT/tree/participant-2/evaluation/results/spider_test) · [Ноутбук на GitHub](https://github.com/Pavel-V418/BaseModel-vs-SFT/blob/participant-2/evaluation/evaluation/notebooks/kaggle_spider_base_sizes.ipynb)
