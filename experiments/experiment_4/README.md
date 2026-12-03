# Эксперимент 4. Full Fine-Tuning и LoRA для Qwen2.5‑0.5B

Участник №4 Айвазян Арман сравнил Full Fine-Tuning и LoRA по одному протоколу. Оба запуска использовали ту же ревизию Qwen2.5‑0.5B, 8 222 примера Spider Expanded и 300 validation. Начальные веса загружались в FP32, обучение выполнялось с FP16 AMP на одной Tesla T4.

## Контролируемый протокол

У обоих методов learning rate `2e-5`, микробатч 2, накопление 8, эффективный батч 16, batch валидации 2, две эпохи, 1 018 шагов оптимизатора и seed 42. Контекст ограничен 1 024 токенами. Использованы cosine scheduler, разогрев 50 шагов и выбор чекпоинта по minimum validation loss с проверкой каждые 100 шагов. Для LoRA применены `r=16`, `alpha=32`, `dropout=0.05` и `all-linear`.

## Результаты

| Метрика | LoRA | Full Fine-Tuning |
| --- | ---: | ---: |
| Execution Accuracy | 40,20% (863/2 147) | **45,69% (981/2 147)** |
| Текстовый Exact Match | **31,49%** | 30,79% |
| Valid SQL Rate | 65,25% | **68,42%** |
| Validation loss лучшего чекпоинта | **0,29734** | 0,33557 |
| Лучший чекпоинт | шаг 600 | шаг 400 |
| Время обучения | 58 мин 9 с | 44 мин 44 с |
| Пик зарезервированной VRAM при обучении | **2,57 ГиБ** | 9,66 ГиБ |

Full Fine-Tuning дал 118 дополнительных верных ответов, или **+5,50 п. п.** по Execution Accuracy. LoRA потребовала меньше видеопамяти и показала немного больший текстовый Exact Match. Вывод относится к одному seed и одному общему learning rate. Время обучения включает промежуточную валидацию и сохранение чекпоинтов.

Оценка выполнена через v3 на одних и тех же 2 147 вопросах из 40 SQLite-баз Spider test. В обоих случаях использованы FP16, zero-shot, greedy и до 256 новых токенов. LoRA предварительно объединена с Base. В исходных метриках поле `fine_tuning=full` обозначает загрузку полного HF-каталога, в том числе объединённой LoRA. Фактический метод указан в JSON обучения.

[Отчёт PDF](docs/otchet_uchastnika_4_full_vs_lora.pdf) · [Исходник LaTeX](docs/otchet_uchastnika_4_full_vs_lora.tex) · [Таблица сравнения](results/participant4_controlled/comparison.csv) · [Метрики и предсказания](results/participant4_controlled) · [График обучения Full FT](results/participant4_controlled/full_training_curves.png)

## Воспроизведение

1. Импортируйте [ноутбук контролируемого обучения](notebooks/participant4_controlled_train_kaggle.ipynb) в Kaggle. Включите T4 и Internet. Укажите в ячейке подготовки фактический путь к Kaggle Input с распакованным Spider Expanded. Ноутбук сверяет SHA‑256 `train.jsonl` и `val_used_300.jsonl`. Общие параметры записаны в [конфиге](configs/sft_0.5b_controlled.yaml).
2. Запустите `SMOKE = True`, затем `SMOKE = False`. Для `METHOD = 'lora'` и `METHOD = 'full'` используйте отдельные сессии. Сохраните оба каталога `final`.
3. Подключите эти каталоги в [ноутбуке оценки](notebooks/participant4_controlled_eval_kaggle.ipynb). Он объединяет LoRA с базой и оценивает обе модели через v3. Сначала запустите `PHASE = 'smoke'` на 24 вопросах, затем `PHASE = 'full'`.
4. Сверьте выходы с [метриками LoRA](results/participant4_controlled/lora_metrics.json) и [метриками Full FT](results/participant4_controlled/full_metrics.json). SHA‑256 и размеры весов указаны в [манифесте весов](results/participant4_controlled/downloaded_weights_manifest.json).

Ноутбуки восстановлены участником по ячейкам и метрикам завершённых запусков. Исходная [запись сессии](results/participant4_controlled/kaggle_session_record.txt) сохранена вместе с результатами. Ноутбуки клонируют ветку участника. Для проверки воспроизводимости доступны [копии скрипта обучения](src/train.py), [загрузчика модели](src/utils.py), [оценщика](src/kaggle_full_ft_eval.py) и исходный коммит. [Описание артефактов](docs/participant4_artifacts.md) · [Коммит контролируемой серии](https://github.com/Pavel-V418/BaseModel-vs-SFT/commit/ad48556687ba364466ae8f96e598997a72e56d48).

## Предыдущая серия

В прежнем сравнении LoRA получила 46,30%, Full Fine-Tuning — 37,26%. Запуски различались learning rate и микробатчем. [Архивный отчёт](docs/archive/participant4_report_20261130.pdf) · [Прежние метрики и предсказания](results/participant4_spider_test) · [Прежний ноутбук обучения](notebooks/participant4_full_ft_kaggle.ipynb).
