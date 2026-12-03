# Эксперимент 1: Влияние объёма Spider Expanded на качество Text-to-SQL

## Контрольная серия с фиксированным числом шагов

Пирмагомедов Марат повторил сравнение вложенных подвыборок Spider Expanded. Каждый адаптер Qwen2.5‑0.5B LoRA оценён из `checkpoint-500` после **500 фактических обновлений оптимизатора**. В исходной серии всем моделям давали две эпохи, поэтому бюджет шагов зависел от объёма данных.

| Записей в train | EA за две эпохи | EA после 500 обновлений | Верных после 500 обновлений |
| ---: | ---: | ---: | ---: |
| 500 | 32,79% | 33,81% | 726/2 147 |
| 2 000 | 41,78% | 44,76% | 961/2 147 |
| 6 563 | 47,97% | 46,02% | 988/2 147 |

При 500 обновлениях прирост между крайними подвыборками составил **+12,20 п. п.** и **262 верных ответа**. Между 2 000 и 6 563 записями прирост составил **+1,26 п. п.**. Из-за фильтрации TRL фактическое число подач составило 8 000, 7 992 и 7 985. Каждый размер проверен одним запуском.

![Execution Accuracy при двух эпохах и при 500 обновлениях](results/control/execution_accuracy.png)

[Методика и команды запуска](results/fixed_steps.md) · [Таблица метрик](results/control/comparison.csv) · [Архив оценок и предсказаний](results/control/control-eval.zip) · [Архив журналов](results/control/training-details.zip) · [Графики обучения](results/control/training_curves.png) · [Отчёт PDF](results/control/personal_report_participant_1.pdf) · [PR №2](https://github.com/Pavel-V418/BaseModel-vs-SFT/pull/2).

[Скрипт запуска](scripts/run_spider_fixed_steps.py) и [версия тренера](src/train.py) сохранены как исходники этой серии. В тренере добавлена опциональная настройка начального масштаба FP16 GradScaler. Для запуска используется зафиксированный checkout из инструкции к контрольной серии.

## Постановка исходной серии

Обучены три LoRA-адаптера для Qwen2.5-0.5B Base на 500, 2 000 и 6 563
примерах из `spider_expanded_restored.zip`. Для всех запусков использовались
две эпохи, seed 42, LoRA rank 16 и один набор из 300 примеров для валидации.
Подвыборки вложены друг в друга. Во всех трёх случаях модель начинала
дообучение с базовых весов. Подвыборка на 6 563 примера сформирована из Expanded.
В историческом SFT Original столько же примеров, но они отобраны из исходного Spider train.

## Аудит датасета

Между train, validation и Spider dev из архива не найдено общих `db_id`
и совпадающих троек «база, вопрос, SQL». В train обнаружено 8 повторных записей
при точном сравнении и 24 при сравнении без учёта регистра и пробелов.
Второе число включает первое. Для эксперимента использован опубликованный
архив с исходным составом записей.

`src/data.py` собирает original без `--include_others` и expanded с этим
флагом. Для этих запусков использовано готовое разбиение из
[опубликованного архива](https://github.com/Pavel-V418/BaseModel-vs-SFT/tree/dataset/spider-expanded-restored/datasets/spider-expanded-restored).

## Оценка

Все адаптеры оценены на одних и тех же 2 147 вопросах Spider 1.0 test
[оценщиком v3](https://github.com/Pavel-V418/BaseModel-vs-SFT/tree/1bf6018f71a58551ca6f66077c7a1839a68f1f88).
Режим zero-shot, greedy decoding, максимум 256 новых токенов.

| Примеров в train | Верных результатов SQL | Execution Accuracy |
|---:|---:|---:|
| 500 | 704 / 2 147 | 32,79% |
| 2 000 | 897 / 2 147 | 41,78% |
| 6 563 | 1 030 / 2 147 | 47,97% |

При увеличении выборки с 500 до 6 563 примеров Execution Accuracy выросла
на 15,18 п. п., или на 326 верных результатов. При фиксированных двух эпохах
вместе с объёмом данных росло число шагов обучения. Эксперимент проведён
с одним seed.

Полные метрики доступны в [comparison.csv](results/comparison.csv) и `*_eval_metrics.json`.

## Справочный результат для полного expanded train

| Источник результата | Примеров в train | Верных результатов SQL | Execution Accuracy |
|---|---:|---:|---:|
| [Ранее опубликованный прогон команды](https://github.com/Pavel-V418/BaseModel-vs-SFT/blob/1bf6018f71a58551ca6f66077c7a1839a68f1f88/results/spider_test/sft_0.5b_expanded_zero_eval_metrics.json) | 8 222 | 994 / 2 147 | 46,30% |

Сверили идентификаторы вопросов, их порядок, тексты и эталонный SQL
в сохранённых предсказаниях. У справочного прогона те же 2 147 вопросов
Spider test и оценщик v3. На графике это отдельная точка. В `comparison.csv` и
`*_eval_metrics.json` сохранены результаты трёх новых запусков.

В справочном прогоне верно решено на 36 вопросов меньше, чем при 6 563
обучающих примерах (−1,68 п. п. по точным долям). У справочного прогона было
[50 шагов разогрева и валидация каждые 100 шагов](https://github.com/Pavel-V418/BaseModel-vs-SFT/blob/05d54db627d95832ec3c8295e32b993712aee1d9/results/sft_0.5b_nfull_others_r16_lr1e-4_s42_2ep_train.json),
а в новой серии интервалы заданы долями от общего числа шагов. Побайтовое
совпадение исторического обучающего файла с восстановленным набором
не подтверждено. Поэтому это сравнение двух наблюдаемых результатов, и по
нему нельзя оценить эффект одного лишь увеличения выборки.

![Execution Accuracy по объёму обучающих данных](results/spider_execution_accuracy_by_train_size.png)

## Воспроизведение

### Данные и аудит

Используйте [архив Expanded из репозитория](../../data/spider_expanded_restored.zip).
Запускайте команды из корня репозитория.

```bash
python experiments/experiment_1/scripts/audit_spider_restored.py data/spider_expanded_restored.zip
mkdir -p data/expanded_restored
unzip -o data/spider_expanded_restored.zip -d data/expanded_restored
```

Проверка сверяет файлы с манифестом архива, проверяет фиксированную
валидационную подвыборку и выводит пересечения и число дублей.
Результат проверки опубликован в [dataset_audit.json](results/dataset_audit.json).
Нормализация регистра и пробелов нужна для поиска кандидатов в дубли.
Она может объединять SQL с различающимися строковыми литералами.

### Обучение адаптеров

Окружение обучения и установка зависимостей описаны в
[ноутбуке Kaggle](../experiment_3/notebooks/lora_experiment/kaggle_train.ipynb). Используйте
поставляемый Kaggle PyTorch и одну GPU T4. Вместо пересборки данных
используйте распакованные файлы `expanded_restored`.

```bash
for n in 500 2000 6563; do
  CUDA_VISIBLE_DEVICES=0 python -m src.train --config configs/sft_0.5b.yaml \
    --set "run_name=sft_0.5b_expanded_n${n}_s42_2ep" \
    --set data.train=data/expanded_restored/train.jsonl \
    --set data.val=data/expanded_restored/val_used_300.jsonl \
    --set "train_size=$n" --set val_size=null --set seed=42 --set report_to=none \
    --set training.num_train_epochs=2 \
    --set training.per_device_train_batch_size=2 \
    --set training.gradient_accumulation_steps=8 \
    --set training.warmup_steps=0.05 --set training.eval_steps=0.5 || break
done
```

Остальные параметры берутся из `configs/sft_0.5b.yaml`. `src.train`
перемешивает полный train с одним seed и берёт первые `n` записей.
Сохранённый адаптер лежит в `outputs/<run_name>/final/`.
Для повторной оценки готового адаптера нужны `adapter_config.json`
и `adapter_model.safetensors` из этой папки. Адаптеры переданы команде
архивами запусков.

### Оценка на Spider test

Для оценки используйте отдельный checkout
[оценщика v3](https://github.com/Pavel-V418/BaseModel-vs-SFT/tree/1bf6018f71a58551ca6f66077c7a1839a68f1f88)
и его зависимости. Задайте в `SPIDER_ARCHIVE` абсолютный путь к официальному
`spider_data.zip`, а в `ADAPTERS` путь к каталогу `outputs` из обучающего checkout.

```bash
python -m src.spider_test --archive "$SPIDER_ARCHIVE" \
  --data-dir data/spider-test --prepare-only
```

Скачайте ревизию `060db6499f32faf8b98477b0a26969ef7d8b9987` модели
`Qwen/Qwen2.5-0.5B`. Укажите абсолютный путь к снимку модели в
`QWEN_SNAPSHOT`. Оцените три адаптера одной командой из корня checkout v3.

```bash
for n in 500 2000 6563; do
  CUDA_VISIBLE_DEVICES=0 python -m src.evaluate --model "$QWEN_SNAPSHOT" \
    --adapter "$ADAPTERS/sft_0.5b_expanded_n${n}_s42_2ep/final" \
    --mode zero --spider-dir data/spider-test --data data/spider-test/test.jsonl \
    --run_name "n${n}" --results_dir results/volume-eval || break
done
```

Готовые предсказания по вопросам и метрики доступны в
[volume-eval.zip](results/volume-eval.zip). Идентификаторы, порядок, тексты вопросов
и эталонный SQL сверены с командным Base 0.5B (474 из 2 147, 22,08%).
Вопросы и эталонный SQL в архиве взяты из
[Spider 1.0, Yale LILY](https://yale-lily.github.io/spider/),
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
