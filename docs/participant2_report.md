# Отчёт участника №2 по BaseModel-vs-SFT

29 ноября 2026 года. Версия оценщика v3. [Коммит 1bf6018](https://github.com/Pavel-V418/BaseModel-vs-SFT/commit/1bf6018f71a58551ca6f66077c7a1839a68f1f88).

На 2147 вопросах Spider test проектная Execution Accuracy составила **47,69% у Base 1.5B** и **55,29% у Base 3B**. Ранее Base 0.5B набрал 22,08%. [Замер на Kaggle](https://www.kaggle.com/code/shlalpha/spider-base-1-5b-and-3b-v3?scriptVersionId=375753321)

Ранее на Spider test SFT из архива `results_sft_0.5b_nfull_others_r16_lr1e-4_s42_2ep.zip` набрал 46,30% по проектной Execution Accuracy. Base zero-shot набрал 22,08%. Прирост составил 24,22 процентного пункта. Хеш весов совпал с метаданными замера. [Результаты](https://github.com/Pavel-V418/BaseModel-vs-SFT/tree/participant-2/evaluation/results)

## Что сделано

- Реализовал `extract_sql()` в `src/parse.py`. Парсер извлекает SQL из блока с пометкой `sql` и обрезает ответ по первому из маркеров `;`, пустой строки, `Вопрос:` или `<|endoftext|>`. Добавил тесты парсера.
- Доработал `src/evaluate.py`. Base и SFT загружаются через `load_model()`. Поддерживаются zero-shot, few-shot и повторная проверка сохранённых ответов через `--predictions`.
- Настроил исполнение предсказанного и эталонного SQL в SQLite только на чтение с таймаутом около пяти секунд на запрос. При сравнении результатов сохраняются дубликаты, порядок строк учитывается при `ORDER BY` в эталоне, вещественные числа округляются до шести знаков.
- Добавил четыре метрики в целом и по уровням easy, medium, hard и extra. Execution accuracy измеряет совпадение результатов SQL, Exact match — совпадение нормализованного текста SQL, Valid SQL rate — долю успешно выполненных запросов, Stop rate — долю ответов, завершённых по EOS до лимита.
- Добавил `src/spider_test.py` для 2147 вопросов из 40 баз официального Spider 1.0 test. Скрипт проверяет контрольные суммы данных и адаптеров, выполняет все эталонные запросы и сохраняет контрольные точки каждые 128 вопросов.
- Проверил присланные архивы, экспорт чата и отчёты обучения. Для оценки использовал готовые LoRA-адаптеры. Собрал ZIP с результатами и ноутбуками для команды.

[Исходники](https://github.com/Pavel-V418/BaseModel-vs-SFT/tree/participant-2/evaluation/src) · [Тесты](https://github.com/Pavel-V418/BaseModel-vs-SFT/tree/participant-2/evaluation/tests) · [Методика и окружение](https://github.com/Pavel-V418/BaseModel-vs-SFT/blob/participant-2/evaluation/docs/evaluation.md)

## Пересчёт сохранённых предсказаний

Оценщик v3 обработал все 15 905 сохранённых ответов пяти конфигураций, по 1034 на Spider dev и по 2147 на Spider 1.0 test. Для обоих наборов сверили порядок вопросов, `db_id` и эталонный SQL с исходным Spider. Переобучение и новая генерация для этого пересчёта не выполнялись. Исходные JSONL и метрики доступны в [коммите 673d902](https://github.com/Pavel-V418/BaseModel-vs-SFT/tree/673d90294d93bce27c549604e52c5cc1558bcb26/results). В [JSON аудита](https://github.com/Pavel-V418/BaseModel-vs-SFT/blob/participant-2/evaluation/results/evaluation_review.json) перечислены изменившиеся поля, метрики до и после пересчёта и версии оценщиков.

- В `wta_1` SQLite возвращала ошибку декодирования `last_name` для двух эталонных запросов dev. Декодирование через UTF-8 с `surrogateescape` сохраняет различия между повреждёнными значениями TEXT и между TEXT и BLOB. Проектная Execution Accuracy выросла на один правильный ответ у Base zero-shot и на два у каждой из остальных четырёх конфигураций dev.
- Парсер учитывает строковые литералы, quoted identifiers, комментарии и вложенные запросы. На двух выборках изменились четыре значения `pred_sql`, остальные флаги у этих четырёх строк совпали.
- На test проектная Execution Accuracy всех конфигураций совпала с исходной. На Windows один запрос Base 4-shot, `test_0447`, превысил пятисекундный лимит. Он успевал выполниться в Colab, поэтому Valid SQL изменился с 46,16% до 46,11%. Новый пересчёт выполнен на SQLite 3.50.4.

## Сравнение с реализациями Spider

**Проектная Execution Accuracy** сравнивает результаты на одной исходной SQLite-базе, сохраняет дубликаты и округляет вещественные значения. **Текстовый Exact Match** сравнивает SQL после нормализации регистра и пробелов. **Spider legacy Execution Accuracy** использует `eval_exec_match` из первоначального оценщика Spider, коммит `b7b5b8c`. Он сопоставляет столбцы по разобранным компонентам SQL и сравнивает последовательности значений. Предикт, который не удалось разобрать, получает ноль по legacy execution. Выполнение настроено только на чтение, с тем же таймаутом и обработкой UTF-8, что и в проектном оценщике. [Исходный оценщик Spider](https://github.com/taoyds/spider/blob/b7b5b8c890cd30e35427348bb9eb8c6d1350ca7c/evaluation.py)

**Официальный Exact Match** выполнен через `Evaluator.eval_exact_match` из `test-suite-sql-eval`, коммит `e97acc5`. Он сопоставляет структуру SQL по частям запроса, применяет карты внешних ключей и игнорирует значения и DISTINCT в структурном сравнении при настройках по умолчанию. Поэтому отличающийся текст может получить зачёт, а одинаковый текст, который парсер Spider не смог разобрать, — ноль. Оба оценщика разобрали все эталонные SQL на dev и test. [Официальная реализация](https://github.com/taoyds/test-suite-sql-eval/blob/e97acc546ecbee8fa27fa8dbf025ef61493a876c/evaluation.py)

**Test Suite Accuracy** — метрика исполнения лидерборда Spider с дополнительными SQLite-базами. Её значение не рассчитано. Официальный архив этих баз вернул сообщение об исчерпании лимита скачиваний Google Drive. В таблицах приведена legacy Execution Accuracy на исходных базах. [Протокол Spider](https://yale-lily.github.io/spider/) · [Архив дополнительных баз](https://drive.google.com/file/d/1mkCx2GOFIqNesD4y8TDAO1yX1QZORP5w/view)

### Spider dev

| Конфигурация | Проектная Execution Accuracy | Spider legacy Execution Accuracy | Текстовый Exact Match | Официальный Exact Match |
|---|---:|---:|---:|---:|
| Base zero-shot | 24,56% | 21,18% | 7,93% | 16,83% |
| Base 4-shot | 20,21% | 18,09% | 8,90% | 13,83% |
| Исходный SFT zero-shot | 49,42% | 50,00% | 31,62% | 45,07% |
| SFT на расширенном датасете, zero-shot | 48,65% | 48,65% | 30,56% | 44,29% |
| Instruct zero-shot | 23,31% | 9,28% | 2,90% | 7,16% |

### Spider test

| Конфигурация | Проектная Execution Accuracy | Spider legacy Execution Accuracy | Текстовый Exact Match | Официальный Exact Match |
|---|---:|---:|---:|---:|
| Base zero-shot | 22,08% | 18,40% | 9,87% | 16,58% |
| Base 4-shot | 18,07% | 15,88% | 8,80% | 14,44% |
| Исходный SFT zero-shot | 50,95% | 51,79% | 36,47% | 47,04% |
| SFT на расширенном датасете, zero-shot | 46,30% | 46,67% | 32,60% | 42,43% |
| Instruct zero-shot | 24,64% | 12,34% | 4,94% | 10,43% |

Различие особенно заметно у Instruct на test. Проектный оценщик засчитал 529 ответов, legacy Spider — 265. Legacy опирается на структуру запроса и последовательности значений, поэтому совпадение результата в SQLite оценивается по-разному. По структурному Exact Match исходный SFT на test получил 47,04% при текстовом совпадении 36,47%. Дополнительные счётчики согласия по каждому варианту есть в [JSON аудита](https://github.com/Pavel-V418/BaseModel-vs-SFT/blob/participant-2/evaluation/results/evaluation_review.json).

## Проверка Base 4-shot

Промпт измерен токенизатором той же ревизии Qwen2.5-0.5B. Четыре примера добавили 768 токенов. На test длина без примеров составила 61–606 токенов, медиана 153. С примерами — 829–1374, медиана 921. С учётом 256 токенов генерации все входы помещались в контекст модели в 32 768 токенов.

На test до лимита завершились 29 из 2147 генераций, Stop Rate — 1,35%. Среди ответов без раннего EOS 982 содержали SQL, который выполнился при пересчёте. Проверили реальные ответы из [JSONL Base 4-shot](https://github.com/Pavel-V418/BaseModel-vs-SFT/blob/participant-2/evaluation/results/spider_test/base_0.5b_few_eval.jsonl).

- `test_0001` продолжил выдавать схемы после готового `SELECT COUNT(*) FROM club;`. Парсер извлёк законченный SQL, результат совпал с эталоном.
- `test_0005` дошёл до лимита на длинной цепочке JOIN. Извлечённый SQL не выполнился.
- `test_0016` завершился до лимита, но вернул SQL с некорректными ссылками на колонки. EOS сам по себе не подтверждает корректность SQL.

С этими четырьмя демонстрационными примерами, базовой Qwen2.5-0.5B и указанными настройками проектная Execution Accuracy на test составила 18,07% против 22,08% у zero-shot. Этот вывод относится к проверенной конфигурации Base 4-shot.

## Воспроизводимость

- **Spider dev, 1034 вопроса.** В двух первоначальных полных генерациях Base zero-shot и исходного SFT совпали сохранённые ответы. В v3 повторно проверен SQL всех сохранённых ответов пяти конфигураций.
- **Spider 1.0 test, 2147 вопросов.** У каждой из пяти конфигураций есть полный набор ответов. В v3 повторно проверен SQL по всем вопросам. Две независимые генерации для проверки воспроизводимости Base zero-shot и исходного SFT охватывали первые 16 вопросов. Их ответы совпали с соответствующими строками полных прогонов.
- **Тесты.** `pytest` — 43 прошли, включая проверку сложности по исходному скрипту Spider. Добавлены регрессии для некорректного UTF-8, строк, комментариев, вложенных запросов и повторного запуска с выбранным каталогом SQLite.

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

Каждую из двух новых моделей прогнали один раз на полном test. Проверка воспроизводимости на 16 примерах выше относится к прежним запускам Base 0.5B и исходного SFT.

Повторно выполнил сохранённый SQL для всех 4294 новых ответов. Локальная проверка воспроизвела все флаги и метрики.

В этой серии наибольшая проектная Execution Accuracy у **Qwen2.5-3B Base**. Прирост к Base 0.5B составил **33,21 п. п.**

[JSONL и JSON метрик](https://github.com/Pavel-V418/BaseModel-vs-SFT/tree/participant-2/evaluation/results/spider_test) · [Проверка и метрики Spider](https://github.com/Pavel-V418/BaseModel-vs-SFT/blob/participant-2/evaluation/results/spider_test/base_size_audit.json)

## Попарное сравнение Base и SFT Expanded

Base и SFT для каждого размера оценены на 2147 вопросах Spider 1.0 test с проектным оценщиком v3. В опубликованных замерах использовались zero-shot, greedy, batch 16, левый padding, лимит 256 токенов и seed 42. [Отчёт команды по SFT](https://github.com/Pavel-V418/BaseModel-vs-SFT/blob/0db7ce9/README.md)

| Размер | Base, проектная Execution Accuracy | SFT Expanded, проектная Execution Accuracy | Разница SFT − Base |
|---|---:|---:|---:|
| 1.5B | 47,69% (1024/2147) | 61,57% (1322/2147) | +13,88 п. п. (+298) |
| 3B | 55,29% (1187/2147) | 59,76% (1283/2147) | +4,47 п. п. (+96) |

| Размер | Текстовый Exact Match, Base → SFT | Valid SQL, Base → SFT |
|---|---:|---:|
| 1.5B | 14,72% → 39,96% | 81,93% → 84,21% |
| 3B | 17,98% → 40,38% | 89,01% → 82,21% |

Оба замера 1.5B выполнены с базой FP16. Для 3B исторический SFT-замер выполнен с базой NF4, Base — с FP16. Поэтому разница для 3B включает влияние режима инференса. Значения SFT в этой таблице взяты из сводки команды. [Результаты Base](https://github.com/Pavel-V418/BaseModel-vs-SFT/tree/2fc97118e6e9af5b2b0b0c5297684a3f94a59bf2/results/spider_test)

## Материалы

[Методика и команды запуска](https://github.com/Pavel-V418/BaseModel-vs-SFT/blob/participant-2/evaluation/docs/evaluation.md) · [Ноутбуки Colab](https://github.com/Pavel-V418/BaseModel-vs-SFT/tree/participant-2/evaluation/notebooks) · [Ветка оценщика](https://github.com/Pavel-V418/BaseModel-vs-SFT/tree/participant-2/evaluation)
