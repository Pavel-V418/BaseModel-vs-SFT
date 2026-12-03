# Spider Expanded при фиксированном числе обновлений

Вопрос контрольной серии: как меняется Execution Accuracy Qwen2.5-0.5B
Base с LoRA при увеличении числа доступных обучающих записей и одинаковом
бюджете в 500 обновлений оптимизатора? Исходная серия с двумя эпохами
описана в [README](README.md).

| Размер вложенной подвыборки | Шагов оптимизатора | Подач записей | Сколько раз подаётся каждая запись |
|---:|---:|---:|---|
| 500 | 500 | 8 000 | 16 |
| 2 000 | 500 | 8 000 | 4 |
| 6 563 | 500 | 8 000 | 1 или 2 |

Подвыборки — префиксы одной перестановки полного train с seed 42. Размер
считает строки архива с разными `id`. Аудит исходного архива выявил
повторяющиеся записи по содержанию. Чтобы все строки самых больших
подвыборок успели встретиться в обучении, скрипт формирует 8 000 подач
полными проходами по подвыборке и добирает нужный остаток. Trainer перемешивает
полученный список. Число токенов и время работы могут различаться из-за
разной длины записей.

Каждый запуск стартует с одной ревизии Qwen2.5-0.5B Base. Фиксированы LoRA
без 4-битного квантования, rank 16, alpha 32, dropout 0,05, SQL-only loss,
learning rate 1e-4, 25 шагов разогрева, cosine scheduler, max length 1024,
microbatch 2 и gradient accumulation 8 на одной GPU. Валидация проводится на
тех же 300 записях каждые 100 шагов. Для теста берётся `checkpoint-500`.
Скрипт сверяет число строк и счётчик фактических обновлений Adam и собирает
адаптер только после успешной проверки. Сводка `*_train.json` содержит `eval_after`
для лучшего чекпоинта, а валидация нужного чекпоинта записана под
`validation_at_checkpoint` в `control_manifest.json`.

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
