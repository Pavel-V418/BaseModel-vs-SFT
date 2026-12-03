# Работа участника №4

Актуальная серия выполнена 2 декабря 2026 года. Full FT получил 981/2147 (45.69%), LoRA 863/2147 (40.20%). Общие LR 2e-5, microbatch 2, accumulation 8, seed 42, две эпохи, одна T4. Вывод относится к этому протоколу и одному seed.

## Файлы

- `configs/sft_0.5b_controlled.yaml` содержит общий протокол. Ноутбук фиксирует ревизию модели через локальный snapshot.
- `notebooks/participant4_controlled_train_kaggle.ipynb` воспроизводит обучение выбранного метода.
- `notebooks/participant4_controlled_eval_kaggle.ipynb` подготавливает модели и оценивает обе на общем тесте.
- `results/participant4_controlled/` содержит исходные метрики, предсказания, сравнение и запись присланной Kaggle-сессии.
- `docs/otchet_uchastnika_4_full_vs_lora.pdf` и `.tex` содержат актуальный отчёт.
- `docs/archive/participant4_report_20261130.pdf` сохраняет прежний отчёт с другим протоколом.

Ноутбуки контролируемой серии восстановлены из присланных ячеек и метрик. Полный экспорт текущего Kaggle `.ipynb` не был предоставлен. Восстановленные ячейки проверены синтаксически, повторный GPU-запуск не выполнялся. `participant4_full_ft_kaggle.ipynb` относится к прежней серии.

## Использование

В Kaggle импортировать ноутбук обучения, включить одну T4 и Internet, подключить `spider-expanded-restored`. Выполнить smoke, затем изменить SMOKE на False. METHOD выбирает lora или full. Для второго метода использовать отдельную сессию после скачивания первого результата. Запуски сохраняют final и метрики, упаковка проверяет наличие весов. Для Full FT требуется около 14 GiB свободного места.

Для оценки подключить обе папки final как Input, выполнить ноутбук оценки с PHASE=smoke, затем PHASE=full. Результаты находятся в каталоге controlled_spider_*/full_ft/full и controlled_spider_*/lora/full.

Веса моделей находятся отдельно от Git в соответствии с `.gitignore`. Размеры и SHA-256 скачанных Full FT и LoRA сохранены в `results/participant4_controlled/downloaded_weights_manifest.json`. В метриках оценки `fine_tuning=full` является историческим полем оценщика для HF-каталогов, включая объединённую LoRA. Исходные JSON сохранены без исправления этого поля.
