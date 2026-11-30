# Spider 1.0 test

[Итоговый отчёт по Base](../../docs/participant2_report.md) · [Индивидуальный PDF](../../docs/participant2_report.pdf) · [ZIP со всеми четырьмя замерами, ноутбуками и отчётами](Qwen2.5-Base-Spider-test.zip)

## Сравнение размеров Base на Spider test

Qwen2.5-1.5B Base и Qwen2.5-3B Base прогнаны в Kaggle на Tesla T4 в FP16. Для генерации использовались исходные веса, zero-shot, greedy, батчи по 16, левый padding, лимит 256 новых токенов и seed 42. Оба замера выполнены на тех же 2147 вопросах из 40 SQLite-баз. Код оценщика v3 закреплён на коммите `1bf6018`. Сравнение использует ранее опубликованный Base 0.5B с пересчётом SQL по v3. [Журнал Kaggle](https://www.kaggle.com/code/shlalpha/spider-base-1-5b-and-3b-v3?scriptVersionId=375753321) · [Ноутбук](https://github.com/Pavel-V418/BaseModel-vs-SFT/blob/participant-2/evaluation/evaluation/notebooks/kaggle_spider_base_sizes.ipynb)

| Base-модель | Проектная Execution Accuracy | Текстовый Exact Match | Valid SQL | Stop Rate |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B Base | 22,08% (474/2147) | 9,87% | 64,69% | 75,87% |
| Qwen2.5-1.5B Base | 47,69% (1024/2147) | 14,72% | 81,93% | 51,56% |
| Qwen2.5-3B Base | 55,29% (1187/2147) | 17,98% | 89,01% | 99,49% |

### Проектная Execution Accuracy по сложности

| Сложность | Вопросов | Base 0.5B | Base 1.5B | Base 3B |
|---|---:|---:|---:|---:|
| easy | 470 | 48,94% | 72,77% | 78,30% |
| medium | 857 | 20,42% | 52,74% | 60,09% |
| hard | 463 | 9,94% | 31,53% | 41,68% |
| extra | 357 | 6,44% | 23,53% | 31,09% |

### Сопоставление с оценщиками Spider

| Base-модель | Legacy Execution Accuracy | Структурный Exact Match |
|---|---:|---:|
| Qwen2.5-0.5B Base | 18,40% | 16,58% |
| Qwen2.5-1.5B Base | 37,49% | 30,79% |
| Qwen2.5-3B Base | 49,98% | 40,29% |

Метрики Spider рассчитаны из тех же ответов. Test Suite Accuracy требует дополнительных SQLite-баз и в этой серии не вычислялась.

1.5B и 3B прогнаны по одному разу на полном test. Независимые повторы генерации Base 0.5B на test охватывали первые 16 вопросов.

Повторно выполнил сохранённый SQL для всех 4294 новых ответов. Локальная проверка воспроизвела все флаги и метрики.

В этой серии наибольшая проектная Execution Accuracy у **Qwen2.5-3B Base**. Прирост к Base 0.5B составил **33,21 п. п.**

[JSONL и JSON метрик](https://github.com/Pavel-V418/BaseModel-vs-SFT/tree/participant-2/evaluation/results/spider_test) · [Проверка и метрики Spider](https://github.com/Pavel-V418/BaseModel-vs-SFT/blob/participant-2/evaluation/results/spider_test/base_size_audit.json)

## Контрольный прогон Qwen2.5-3B Base в NF4

Base 3B NF4 получил **51,37%** (1103/2147). SFT 3B при той же загрузке NF4 получил 59,76% (1283/2147), разница +8,38 п. п.

[JSONL](base_3b_nf4_zero_eval.jsonl) · [Метрики](base_3b_nf4_zero_eval_metrics.json) · [Аудит](base_3b_nf4_audit.json) · [Наблюдения в отчёте](../../docs/participant2_report.md)

## Ранее опубликованные конфигурации

Пять конфигураций на 2147 вопросах из 40 баз. Проектные метрики пересчитаны оценщиком v3 из сохранённых ответов.

| Конфигурация | Проектная Execution Accuracy | Текстовый Exact Match | Valid SQL | Stop Rate |
|---|---:|---:|---:|---:|
| [Base zero-shot](base_0.5b_zero_eval_metrics.json) | 22,08% (474/2147) | 9,87% | 64,69% | 75,87% |
| [Base 4-shot](base_0.5b_few_eval_metrics.json) | 18,07% (388/2147) | 8,80% | 46,11% | 1,35% |
| [Исходный SFT zero-shot](sft_0.5b_zero_eval_metrics.json) | 50,95% (1094/2147) | 36,47% | 75,55% | 100,00% |
| [SFT на расширенном датасете, zero-shot](sft_0.5b_expanded_zero_eval_metrics.json) | 46,30% (994/2147) | 32,60% | 70,84% | 99,58% |
| [Instruct zero-shot](instruct_0.5b_zero_eval_metrics.json) | 24,64% (529/2147) | 4,94% | 52,54% | 80,16% |

На первых 16 вопросах два независимых запуска Base zero-shot и исходного SFT совпали с соответствующими строками полных прогонов. SQL всех 2147 ответов каждого варианта проверен повторно.

У Base 4-shot запрос `test_0447` выполнился в пределах лимита в Colab и превысил его при пересчёте на Windows. Это изменило Valid SQL на один пример.

[Официальные метрики и методика](../../docs/evaluation.md) · [JSON аудита](../evaluation_review.json) · [Colab](../../notebooks/colab_spider_test.ipynb)
