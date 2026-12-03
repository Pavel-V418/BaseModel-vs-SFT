# Эксперимент 3. Размер Qwen2.5 и эффект LoRA

Сравниваем Qwen2.5 Base и SFT Expanded для 0.5B, 1.5B и 3B на официальном Spider 1.0 test. Все три SFT-модели обучены обычной LoRA с базой в FP16 на Tesla T4.

## Обучение

| Модель | Ноутбук | Артефакты | Шагов | Лучший чекпоинт | Validation loss | Время |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 0.5B | [Kaggle](notebooks/lora_experiment/kaggle_train.ipynb) | [Логи и метрики](results/training_0.5b) | 1 018 | 450 | 0,28610 | 56 мин |
| 1.5B | [Kaggle](notebooks/lora_experiment/kaggle_train_1.5b.ipynb) | [Логи и метрики](results/training_1.5b) | 1 018 | 400 | 0,20716 | 1 ч 43 мин |
| 3B | [Kaggle](notebooks/lora_experiment/kaggle_train_3b_lora.ipynb) | [Логи и метрики](results/training_3b) | 1 018 | 450 | 0,19130 | 3 ч 3 мин |

Параметры обучения: Spider Expanded, 8 222 train и 300 validation, две эпохи, обучающий микробатч 2 × накопление 8, контекст 1 024 токена, learning rate `1e-4`, cosine, 50 шагов разогрева, seed 42. Настройки LoRA: `r=16`, `alpha=32`, `dropout=0.05`, `all-linear`. Loss считался по SQL-ответу. Валидация и сохранение чекпоинтов выполнялись каждые 50 шагов. Batch валидации 2. Итоговый адаптер выбирался по минимальному validation loss.

У новых прогонов 0.5B и 3B побайтово совпадают манифесты обучающих данных. Для исторической 1.5B совпадают размеры выборок и настройки, а побайтовое совпадение исходных файлов train/validation с восстановленным архивом не подтверждено. Для повторного обучения новых 0.5B и 3B подключите [spider_expanded_restored.zip](../../data/spider_expanded_restored.zip) как Kaggle Input.

## Execution Accuracy на Spider test

| Модель | Base, zero-shot | LoRA Expanded | Прирост, п. п. |
| --- | ---: | ---: | ---: |
| 0.5B | 22,08% (474/2 147) | 49,23% (1 057/2 147) | **+27,15** |
| 1.5B | 47,69% (1 024/2 147) | 61,57% (1 322/2 147) | +13,88 |
| 3B | 55,29% (1 187/2 147) | **67,21%** (1 443/2 147) | +11,92 |

В серии LoRA наибольшая Execution Accuracy у 3B. Она решила на 121 вопрос больше, чем 1.5B. Наибольший прирост относительно своей Base у 0.5B.

![Execution Accuracy моделей Qwen2.5 Base и LoRA Expanded на Spider test](results/comparison_results/base_vs_lora.png)

[Таблица Base и LoRA](results/comparison_results/base_vs_lora.csv) · [Разбивка по сложности](results/comparison_results/base_vs_lora_by_difficulty.csv) · [Метрики и предсказания](results/comparison_results) · [Манифест SHA‑256](results/comparison_results/manifest.json)

Все адаптеры оценены в FP16 на Tesla T4 через v3 на одном тесте из 2 147 вопросов и 40 SQLite-баз. Из [базовых замеров участника №2](results/comparison_results/base/report.md) для 0.5B использован пересчёт сохранённых ответов оценщиком v3, а для 1.5B и 3B — замеры FP16 на T4.

## Как провести общий замер

1. Импортируйте [ноутбук сравнения трёх моделей](notebooks/kaggle_compare_three_sft_spider_test_v3.ipynb). Включите GPU T4 и Internet.
2. Через Add Input подключите три ZIP полного обучения. Подойдут и автоматически распакованные Kaggle папки с `outputs/<run>/final/`.

   - `results_sft_0.5b_lora_nfull_others_r16_lr1e-4_s42_2ep_eval50_b2.zip`
   - `results_sft_1.5b_nfull_others_r16_lr1e-4_s42_2ep.zip`
   - `results_sft_3b_lora_nfull_others_r16_lr1e-4_s42_2ep.zip`

3. Ноутбук проверяет официальный `spider_data.zip` по SHA‑256 и использует оценщик v3 на коммите `1bf6018f71a58551ca6f66077c7a1839a68f1f88`. Можно подключить исходный ZIP через Add Input. Если он не подключён, ноутбук попробует скачать архив с зеркала. Вход для оценки содержит официальный test из 2 147 вопросов. Обучающий архив Expanded содержит dev из 1 034 вопросов.
4. Сначала выполните Run All с `RUN_FULL = False`. Smoke проверяет 24 вопроса для каждой модели. Затем установите `RUN_FULL = True` в последней ячейке и выполните её или запустите Save Version → Save & Run All. Протокол генерации: zero-shot, исходный русский промпт, greedy, максимум 256 новых токенов, batch 16 и seed 42. SQLite открывается в read-only с лимитом 5 секунд на запрос.
5. Скачайте из Output `lora_three_spider_test_v3_full.zip` и `.zip.sha256`. Архив содержит JSONL предсказаний, метрики, сводку Base и LoRA, разбивку по сложности, график и проверяемый манифест.
