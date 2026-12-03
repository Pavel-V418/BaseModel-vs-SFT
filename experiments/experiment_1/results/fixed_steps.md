# Spider Expanded при фиксированном числе обновлений

В контрольной серии проверяем, как меняется Execution Accuracy Qwen2.5-0.5B
Base с LoRA при увеличении числа доступных обучающих записей и одинаковом
бюджете в 500 обновлений оптимизатора. Исходная серия с двумя эпохами
описана в [README](../README.md).

| Размер вложенной подвыборки | Записей после токенизации | Запланировано подач | Фактически подано | Обновлений Adam |
|---:|---:|---:|---:|---:|
| 500 | 496 | 8 000 | 8 000 | 500 |
| 2 000 | 1 978 | 8 000 | 7 992 | 500 |
| 6 563 | 6 492 | 8 000 | 7 985 | 500 |

Подвыборки получены из одной перестановки полного train с seed 42. Размер
считает записи архива с разными `id`. Скрипт подготавливает 8 000 строк
повторами подвыборки. При токенизации TRL отбрасывает строки, у которых
после обрезки до 1 024 токенов не осталось токенов ответа для расчёта loss.
Колонки с фактическими размерами получены повторной токенизацией и сверкой
с батчами в логах. Фактическое число подач различается максимум на 15
(0,19% от 8 000). Число токенов зависит от длины записей.
Подробности описаны в [коде TRL 1.18.1](https://github.com/huggingface/trl/blob/v1.18.1/trl/trainer/sft_trainer.py#L1484-L1509).

Каждый запуск стартует с одной ревизии Qwen2.5-0.5B Base. Фиксированы LoRA
без 4-битного квантования, rank 16, alpha 32, dropout 0,05, SQL-only loss,
learning rate 1e-4, 25 шагов разогрева, cosine scheduler, max length 1024,
microbatch 2 и gradient accumulation 8 на одной GPU. Валидация проводится на
тех же 300 записях каждые 100 шагов. Для теста берётся `checkpoint-500`.
Скрипт сверяет число строк и счётчик фактических обновлений Adam и собирает
адаптер только после успешной проверки. Сводка `*_train.json` содержит `eval_after`
для лучшего чекпоинта, а валидация нужного чекпоинта записана под
`validation_at_checkpoint` в `control_manifest.json`.

## Проверенные результаты

| Размер подвыборки | Верных из 2 147 | Execution Accuracy | Текстовый Exact Match | Valid SQL Rate | Validation loss на шаге 500 |
|---:|---:|---:|---:|---:|---:|
| 500 | 726 | 33,81% | 22,87% | 57,20% | 0,7088 |
| 2 000 | 961 | 44,76% | 31,07% | 66,88% | 0,3547 |
| 6 563 | 988 | 46,02% | 33,49% | 68,05% | 0,2882 |

По тем же 2 147 вопросам при 500 обновлениях переход от 500 до 2 000 записей
дал 235 верных результатов (+10,95 п. п.), а дальнейший рост до 6 563 дал ещё
27 (+1,26 п. п.). Это наблюдение по одному запуску на размер.

Повторное исполнение сохранённых SQL с оценщиком v3 на официальных базах
в SQLite 3.46.1 подтвердило все метрики и оценки по вопросам. В SQLite
3.53.1 два неверных SQL варианта на 500 записях стали исполнимыми, но
Execution Accuracy совпала для всех адаптеров в обеих версиях SQLite.
Совпадают вопросы, их порядок и эталонный SQL в обеих сериях.

- [Таблица метрик](control/comparison.csv) и [предсказания с метриками JSON](control/control-eval.zip).
- [Манифесты запусков](control/training) и [архив журналов обучения и идентификаторов подвыборок](control/training-details.zip).
- [Личный отчёт участника № 1](control/personal_report_participant_1.pdf).

Вопросы и эталонный SQL в архиве предсказаний взяты из
[Spider 1.0, Yale LILY](https://yale-lily.github.io/spider/) и распространяются
на условиях [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

![Execution Accuracy в исходной и контрольной сериях](control/execution_accuracy.png)

![Динамика контрольного обучения и валидации](control/training_curves.png)

## Обучение в Kaggle

Создайте отдельный Notebook с GPU и Internet. Для всей серии используйте
один тип GPU и одинаковые версии библиотек. Достаточно одной GPU даже при
выборе T4 ×2. Сохраняйте установку PyTorch, поставляемую Kaggle.

**1. Установка зависимостей.** В отдельной ячейке:

```python
%pip install -q 'transformers==5.20.2' 'trl==1.18.1' 'peft==0.21.3' 'datasets==4.8.5' accelerate pyyaml
%pip uninstall -y torchao
```

Kaggle может поставлять `torchao` 0.10.0. В PEFT 0.21.3 эта версия
вызывает `ImportError` при создании обычного LoRA-адаптера. В этой серии
`torchao` не используется, поэтому удаляем его из окружения ноутбука.
Если установка уже выполнена и пробный запуск упал с этой ошибкой,
выполните вторую строку в отдельной ячейке и повторите пробный запуск.

**2. Код и готовый архив.** В следующей ячейке:

```bash
%%bash
set -euo pipefail
cd /kaggle/working
if [ ! -d spider-control-repo/.git ]; then
  git clone --single-branch --branch experiment/spider-train-size \
    https://github.com/Pavel-V418/BaseModel-vs-SFT.git spider-control-repo
fi
git -C spider-control-repo fetch --depth 1 origin c41c7a426df3851bdfaa8e9ffaf13feeabe52ca2
git -C spider-control-repo checkout --detach c41c7a426df3851bdfaa8e9ffaf13feeabe52ca2
git -C spider-control-repo rev-parse HEAD
curl -fL 'https://raw.githubusercontent.com/Pavel-V418/BaseModel-vs-SFT/47e9575c6288ef881b6f8fb6286daa2eda37bcdc/datasets/spider-expanded-restored/spider_expanded_restored.zip' \
  -o /kaggle/working/spider_expanded_restored.zip
nvidia-smi -L
```

**3. Пробный запуск.** Два обновления и 8 строк валидации проверяют путь
от чтения архива до упаковки адаптера. В конце должен появиться
`/kaggle/working/control/spider_control_n500_s2.zip`.

```python
!python /kaggle/working/spider-control-repo/scripts/run_spider_fixed_steps.py --archive /kaggle/working/spider_expanded_restored.zip --out /kaggle/working/control --size 500 --smoke
```

**4. Три основных запуска.** Вставьте ячейку и выполните её трижды, сначала
с `N = 500`, затем с `N = 2000`, потом с `N = 6563`. К следующему запуску
переходите после появления ZIP предыдущего. При сбое сохраните последние
строки вывода ячейки. Повторный запуск с тем же именем в той же сессии
останавливается, если каталог тренировки уже существует.

```python
import subprocess
import sys

N = 500
subprocess.run([
    sys.executable, '/kaggle/working/spider-control-repo/scripts/run_spider_fixed_steps.py',
    '--archive', '/kaggle/working/spider_expanded_restored.zip',
    '--out', '/kaggle/working/control', '--size', str(N),
], check=True)
```

Из `/kaggle/working/control/` скачайте `spider_control_n500_s500.zip`,
`spider_control_n2000_s500.zip` и `spider_control_n6563_s500.zip` через Output.
В каждом архиве должны быть `adapter/`, `control_manifest.json`,
`subset_ids.txt`, сводка и история обучения. Поле `actual_optimizer_steps`
должно быть равно `500`.

## Общий тест

Оцените три адаптера на официальном Spider 1.0 test из 2 147 вопросов
оценщиком v3. Используйте тот же `spider_data.zip` с SQLite-базами, который
использовался для `volume-eval.zip`. В параметре `SPIDER_ARCHIVE` ниже замените
путь на путь вашего Kaggle Input. Путь можно скопировать в панели Input.
Если оценка идёт в новой сессии, выполните ячейку установки зависимостей,
подключите три ZIP как Input и задайте `CONTROL` путь к каталогу архивов.

```bash
%%bash
set -euo pipefail
WORK=/kaggle/working
SPIDER_ARCHIVE=/kaggle/input/REPLACE_ME/spider_data.zip
CONTROL="$WORK/control"
if [ ! -d "$WORK/spider-v3/.git" ]; then
  git init "$WORK/spider-v3"
  git -C "$WORK/spider-v3" remote add origin https://github.com/Pavel-V418/BaseModel-vs-SFT.git
fi
cd "$WORK/spider-v3"
git fetch --depth 1 origin 1bf6018f71a58551ca6f66077c7a1839a68f1f88
git checkout --detach FETCH_HEAD
python -m src.spider_test --archive "$SPIDER_ARCHIVE" \
  --data-dir "$WORK/spider-official-test" --prepare-only

QWEN_SNAPSHOT=$(python - <<'PY'
from huggingface_hub import snapshot_download

print(snapshot_download(
    'Qwen/Qwen2.5-0.5B', revision='060db6499f32faf8b98477b0a26969ef7d8b9987',
    allow_patterns=['*.json', '*.safetensors', 'vocab.*', 'merges.*', '*.jinja'],
))
PY
)
for n in 500 2000 6563; do
  run="spider_control_n${n}_s500"
  mkdir -p "$WORK/control-adapters/$run"
  unzip -oq "$CONTROL/$run.zip" 'adapter/*' -d "$WORK/control-adapters/$run"
  CUDA_VISIBLE_DEVICES=0 python -m src.evaluate --model "$QWEN_SNAPSHOT" \
    --adapter "$WORK/control-adapters/$run/adapter" --mode zero \
    --spider-dir "$WORK/spider-official-test" --data "$WORK/spider-official-test/test.jsonl" \
    --run_name "$run" --results_dir "$WORK/control-eval"
done
cd "$WORK"
zip -q -r control-eval.zip control-eval
```

Скачайте `control-eval.zip`. В каталоге `control-eval` должно быть три
сводки `*_eval_metrics.json` и три файла `*_eval.jsonl`. Сверьте версию
оценки 3, размер 2 147 и общий порядок вопросов. Главная метрика —
`overall.execution_accuracy`. Для сравнения оформите таблицу и график
для одинаковых 500 шагов. В выводе укажите наблюдаемую величину изменения
в процентных пунктах и ограничения одного seed и одной тройки подвыборок.
