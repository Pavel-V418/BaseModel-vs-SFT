# Эксперимент 3. Сравнение Qwen2.5 разных размеров

**Генерация SQL с Qwen2.5 на Spider 1.0**

Проектная практика НИЯУ МИФИ

По вопросу на естественном языке и схеме базы модель пишет SQL. Мы сравнили базовые и дообученные Qwen2.5-0.5B, 1.5B и 3B на одних и тех же **2 147 вопросах из 40 SQLite-баз**.

[Результаты сравнения](results/comparison_results) · [Запуск оценки в Kaggle](notebooks/kaggle_compare_three_sft_spider_test_v3.ipynb) · [Подготовка данных](../../docs/data.md)

## Что показал эксперимент

### Что меняет SFT у Qwen2.5-0.5B

Исторический zero-shot замер на официальном Spider 1.0 test. Все три варианта перепроверены оценщиком v3.

| Конфигурация | Execution Accuracy | Совпавшие результаты |
| --- | ---: | ---: |
| Base | 22,08% | 474 / 2 147 |
| SFT Original · 6 563 примера | **50,95%** | **1 094 / 2 147** |
| SFT Expanded · 8 222 примера | 46,30% | 994 / 2 147 |

SFT Original дал прирост **28,88 п. п.** к Base. Результат Expanded оказался на **4,66 п. п.** ниже Original. [Исходные результаты Base и SFT](https://github.com/Pavel-V418/BaseModel-vs-SFT/blob/1bf6018f71a58551ca6f66077c7a1839a68f1f88/results/spider_test/README.md)

### Base и SFT Expanded по размерам

| Модель | Base | SFT Expanded | Прирост |
| --- | ---: | ---: | ---: |
| Qwen2.5-0.5B | 22,08% (474 / 2 147) | 46,30% (994 / 2 147) | **+24,22 п. п.** |
| Qwen2.5-1.5B | 47,69% (1 024 / 2 147) | 61,57% (1 322 / 2 147) | **+13,88 п. п.** |
| Qwen2.5-3B · NF4 → NF4 | 51,37% (1 103 / 2 147) | 59,76% (1 283 / 2 147) | **+8,38 п. п.** |
| Qwen2.5-3B · FP16 → NF4 | 55,29% (1 187 / 2 147) | 59,76% (1 283 / 2 147) | +4,47 п. п. |

Base 3B показала наибольшую Execution Accuracy среди базовых моделей. После SFT лидировала 1.5B с 1 322 совпавшими результатами. У 0.5B наибольший прирост. У 3B SFT остался лучший текстовый Exact Match (40,38%). [Сводка Base и SFT](results/comparison_results/base_vs_sft.csv) · [Разбивка по сложности](results/comparison_results/base_vs_sft_by_difficulty.csv) · [Сравнение моделей после SFT](results/comparison_results/comparison.csv)

Для каждого размера совпадают ревизия базовой модели, порядок вопросов и настройки генерации v3. Base 0.5B взята из предыдущего прогона с пересчётом SQL оценщиком v3. В сводке, разбивке по сложности и на графике для 3B используется пара NF4 → NF4. Замер Base 3B в FP16 приведён в таблице для справки. [Отчёт участника №2](results/comparison_results/base/report.md) · [Исходный ZIP](https://github.com/Pavel-V418/BaseModel-vs-SFT/blob/5ebcb9296e5c14a046f7bb68d9e604ebef35f1f2/results/spider_test/Qwen2.5-Base-Spider-test.zip)

В контрольном прогоне 3B Base и SFT использовали одну ревизию, 4-битный NF4 с двойным квантованием и вычислениями в FP16. Проверены те же 2 147 вопросов с оценщиком v3 и одинаковыми параметрами zero-shot генерации. Base запускалась без адаптера. SFT дала **+8,38 п. п.** по проектной Execution Accuracy. Только SFT ответила верно на 398 вопросах, только Base — на 218. [Метрики Base NF4](results/comparison_results/base/results/base_3b_nf4_zero_eval_metrics.json) · [Предсказания](results/comparison_results/base/results/base_3b_nf4_zero_eval.jsonl) · [Аудит](results/comparison_results/base/results/base_3b_nf4_audit.json) · [Коммит участника №2](https://github.com/Pavel-V418/BaseModel-vs-SFT/tree/1991e9551dfc9ef8c108d54bbb85d1efc67f3d56)

![Execution Accuracy на Spider test, обе конфигурации 3B в NF4](results/comparison_results/base_vs_sft.png)

## Данные и протокол

| Выборка | Вопросов | Назначение |
| --- | ---: | --- |
| Spider Original train | 6 563 | Обучение исходного SFT 0.5B |
| Spider Expanded train | 8 222 | Обучение трёх моделей. Включает 1 659 примеров из `train_others.json` |
| Validation | 434 → 300 | Базы выделены из обучающей части, 300 вопросов использованы для выбора чекпоинта |
| Официальный Spider dev | 1 034 | Отдельный исторический замер. `src.data` сохраняет dev под именем `test.jsonl` |
| **Официальный Spider test** | **2 147** | Итоговый замер на 40 базах из `test_database/` |

Для трёх запусков Expanded использовались две эпохи, seed 42, learning rate `1e-4` и ранг адаптера 16. Ошибка обучения считалась по SQL-ответу. Для 3B набор Expanded восстановлен по коду и сверён по составу сплитов и статистикам. Побайтовая идентичность исходным историческим файлам train/val не подтверждена. [Документация по данным](../../docs/data.md) · [Официальный Spider 1.0](https://yale-lily.github.io/spider/)

При итоговой оценке модель получает схему и исходный вопрос в русском шаблоне `Схема базы / Вопрос / SQL`. Для всех моделей применяются zero-shot и greedy-генерация, до 256 новых токенов, batch 16, левый padding и seed 42. Предсказание и эталон выполняются в отдельных read-only соединениях SQLite с лимитом 5 секунд на запрос.

- **Execution Accuracy** — совпадение результатов выполнения SQL на исходной базе.
- **Exact Match** — текстовое совпадение SQL после нормализации регистра и пробелов.
- **Valid SQL** — доля запросов, которые SQLite выполнила с результатом в пределах лимита.

В таблицах приведены проектные метрики v3. Для лидерборда Spider предусмотрена отдельная метрика Test Suite Accuracy. [Описание оценщика v3](https://github.com/Pavel-V418/BaseModel-vs-SFT/blob/1bf6018f71a58551ca6f66077c7a1839a68f1f88/docs/evaluation.md)

## Воспроизведение в Kaggle

1. **Обучение.** Откройте ноутбук нужной модели, включите T4 и Internet, затем выполните smoke по инструкции в первой ячейке. Для 3B подключите восстановленный набор `spider_expanded_restored.zip` через Add Input.

   | Модель | Ноутбук | Validation loss до → после |
   | --- | --- | ---: |
   | 0.5B | [Обучение LoRA](notebooks/kaggle_train.ipynb) | 0,7540 → 0,2841 |
   | 1.5B | [Обучение LoRA](notebooks/kaggle_train_1.5b.ipynb) | 0,6558 → 0,2072 |
   | 3B | [Обучение QLoRA](notebooks/kaggle_train_3b_qlora.ipynb) | 0,6924 → 0,2059 |

2. **Оценка 0.5B и 1.5B.** Подключите адаптеры и запустите [ноутбук оценки двух моделей](notebooks/kaggle_evaluate_sft_spider_test.ipynb). Начните со smoke на 24 вопросах, затем включите `RUN_FULL`. [Подробная инструкция](notebooks/kaggle_evaluate_sft_spider_test.md)
3. **Сравнение трёх моделей после SFT.** В [ноутбуке сравнения](notebooks/kaggle_compare_three_sft_spider_test_v3.ipynb) подключите сохранённые результаты 0.5B и 1.5B и архив адаптера 3B. Ноутбук проверяет предыдущие результаты, генерирует ответы 3B и собирает общие таблицы и графики. Исходники оценщика v3 включены в ноутбук и проверяются по хешам Git.
4. **Замеры Base.** [Ноутбук участника №2](results/comparison_results/base/kaggle_spider_base_sizes.ipynb) воспроизводит полные прогоны 1.5B и 3B. Отчёт и сохранённые предсказания всех трёх размеров лежат в [папке Base](results/comparison_results/base).

Для локальной подготовки Expanded распакуйте содержимое `spider_data/` из официального архива в `data/spider/` и выполните команды из [корня проекта](../../README.md).

```bash
python -m pip install -r requirements.txt
python -m src.data --spider_dir data/spider --out_dir data/spider_others --val_size 400 --seed 42 --include_others
```

Зависимости Kaggle-прогонов описаны в соответствующих ноутбуках. Для итоговой оценки используйте их зафиксированный v3. Локальные `src/evaluate.py` и `src/parse.py` в этой ветке содержат заготовки.

## Карта репозитория

| Папка | Содержимое |
| --- | --- |
| [`configs/`](../../configs) | Конфигурации LoRA, QLoRA и отдельного эксперимента Full Fine-Tuning |
| [`src/`](../../src) | Подготовка данных, обучение, графики и запуск Kaggle-оценки |
| [`notebooks/`](notebooks) | Ноутбуки обучения и оценки |
| [`results/training_0.5b/`](results/training_0.5b) · [`training_1.5b/`](results/training_1.5b) · [`training_3b/`](results/training_3b) | Отчёты, история обучения и графики по моделям |
| [`results/comparison_results/`](results/comparison_results) | Метрики, предсказания по каждому вопросу, графики и [манифест SHA‑256](results/comparison_results/manifest.json) |
| [`tests/`](../../tests) | Тесты подготовки данных и парсера |

Исходные SQLite-базы и веса адаптеров подключаются отдельно. В `results/` хранятся отчёты обучения и результаты оценки.
