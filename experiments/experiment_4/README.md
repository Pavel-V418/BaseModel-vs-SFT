# Эксперимент 4. Full Fine-Tuning и LoRA для Qwen2.5‑0.5B

Участник №4 сравнил полное обновление весов Qwen2.5‑0.5B с SFT на LoRA. Оба запуска обучались две эпохи на Spider Expanded (8 222 примера, 300 для валидации). Для оценки LoRA объединили с базовой моделью. Оба чекпоинта запускались на Tesla T4 в FP16 одним оценщиком v3 с zero-shot генерацией на 2 147 вопросах из 40 баз Spider test.

| Метрика | SFT с LoRA | Full Fine-Tuning |
| --- | ---: | ---: |
| Execution Accuracy | **46,30%** (994 / 2 147) | 37,26% (800 / 2 147) |
| Текстовый Exact Match | 32,70% | 22,08% |
| Valid SQL Rate | 70,89% | 59,01% |

LoRA дала на **194 правильных результата больше**, или **+9,04 п. п.** по Execution Accuracy. У запусков различались learning rate и размер микробатча. Термин SFT описывает обучение на размеченных примерах. В этом эксперименте сравниваются два способа SFT — обучение адаптера LoRA и обновление всех весов.

## Материалы

- [Отчёт участника №4 в PDF](docs/otchet_uchastnika_4_full_vs_lora.pdf) и [исходник LaTeX](docs/otchet_uchastnika_4_full_vs_lora.tex).
- [Метрики Full Fine-Tuning](results/sft_0.5b_full_others_r16_lr2e-5_s42_test_metrics.json) и [метрики объединённого LoRA-чекпоинта](results/sft_0.5b_nfull_others_r16_lr1e-4_s42_2ep_test_metrics.json).
- [Итог обучения Full Fine-Tuning](results/sft_0.5b_full_others_r16_lr2e-5_s42_train.json), [история по шагам](results/sft_0.5b_full_others_r16_lr2e-5_s42_log_history.json) и [графики](results/sft_0.5b_full_others_r16_lr2e-5_s42_curves.png).
- [Общий конфиг Full Fine-Tuning](../../configs/sft_0.5b_full.yaml). Для сравнения использован исходный адаптер 0.5B LoRA `sft_0.5b_nfull_others_r16_lr1e-4_s42_2ep`.

В [коммите 39e4f59](https://github.com/Pavel-V418/BaseModel-vs-SFT/commit/39e4f596de0be98d15af3c6f9d6b46d5e4f2141b) опубликованы отчёт и логи обучения. [Ветка участника №4](https://github.com/Pavel-V418/BaseModel-vs-SFT/tree/3628d33b617eccd78ce1b0a796b1a89dbc240e3c) содержит дополнительные материалы.

- [Исходный ноутбук Kaggle](notebooks/participant4_full_ft_kaggle.ipynb) с фактическим запуском обучения Full FT.
- [Самостоятельный оценщик](src/kaggle_full_ft_eval.py) и [описание артефактов](docs/participant4_artifacts.md).
- [Предсказания Full FT](results/participant4_spider_test/full_ft_predictions.jsonl) и [манифест](results/participant4_spider_test/full_ft_manifest.json).
- [Предсказания LoRA](results/participant4_spider_test/lora_predictions.jsonl) и [манифест](results/participant4_spider_test/lora_manifest.json).
- [Тестовые вопросы и промпты](results/participant4_spider_test/test.jsonl) на 2 147 примеров.

Веса и журналы инференса из исходных Kaggle-архивов хранятся отдельно.

## Воспроизведение

### Обучение

Для Full Fine-Tuning откройте [ноутбук участника](notebooks/participant4_full_ft_kaggle.ipynb) в Kaggle и выберите Tesla T4. Распакуйте [Spider Expanded](../../data/spider_expanded_restored.zip) и подключите файлы train.jsonl и val.jsonl. В ячейке подготовки данных замените переменную source на путь к своему Kaggle Input. Сначала выполните пробное обучение с SMOKE = True. Для полного прогона выставьте SMOKE = False. Ниже приведён альтернативный запуск из терминала.

Для повторной оценки готовых моделей понадобятся каталог Full Fine-Tuning и объединённый LoRA-чекпоинт. Если веса уже сохранены, переходите к оценке. Чтобы повторить обучение, используйте Kaggle с одной Tesla T4, зависимости из [ноутбука обучения 0.5B](../experiment_3/notebooks/lora_experiment/kaggle_train.ipynb) и [архив Spider Expanded](../../data/spider_expanded_restored.zip). Команды ниже выполняются в Bash из корня проекта.

```bash
python -m zipfile -e data/spider_expanded_restored.zip data/expanded_restored

CUDA_VISIBLE_DEVICES=0 python -m src.train --config configs/sft_0.5b_full.yaml \
  --set run_name=sft_0.5b_full_others_r16_lr2e-5_s42 \
  --set data.train=data/expanded_restored/train.jsonl \
  --set data.val=data/expanded_restored/val_used_300.jsonl \
  --set val_size=null --set report_to=none

CUDA_VISIBLE_DEVICES=0 python -m src.train --config configs/sft_0.5b.yaml \
  --set run_name=sft_0.5b_nfull_others_r16_lr1e-4_s42_2ep \
  --set data.train=data/expanded_restored/train.jsonl \
  --set data.val=data/expanded_restored/val_used_300.jsonl \
  --set val_size=null --set report_to=none \
  --set training.per_device_train_batch_size=2 \
  --set training.gradient_accumulation_steps=8
```

Результат каждого обучения сохраняется в `outputs/<run_name>/final/`. Full FT уже является полным Hugging Face-чекпоинтом. Для оценки LoRA используйте сохранённый объединённый чекпоинт или подготовьте свой из папки адаптера следующей командой. Замените первый путь, если адаптер распакован в другое место.

```bash
python - outputs/sft_0.5b_nfull_others_r16_lr1e-4_s42_2ep/final outputs/lora_merged <<'PY'
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

adapter_dir, merged_dir = sys.argv[1:]
base = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-0.5B",
    revision="060db6499f32faf8b98477b0a26969ef7d8b9987",
    torch_dtype=torch.float16,
)
merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
merged.save_pretrained(merged_dir, safe_serialization=True)
AutoTokenizer.from_pretrained(adapter_dir).save_pretrained(merged_dir)
PY
```

### Оценка на Spider test

Используйте [оценщик из эксперимента](src/kaggle_full_ft_eval.py). Он принимает два полных Hugging Face-чекпоинта по очереди: каталог Full FT и каталог LoRA после объединения с базой. Для каждого нужны `config.json`, веса в `safetensors` и файлы токенизатора. Подключите [официальный `spider_data.zip`](https://yale-lily.github.io/spider/) с тестовыми SQLite-базами.

Для оценки используйте одну Tesla T4 и PyTorch из окружения Kaggle. В опубликованных замерах установлены Transformers 4.57.6 и Accelerate 1.15.0. Полный список версий записан в [метриках](results/participant4_spider_test/full_ft_metrics.json). Обучение и оценку удобно запускать в отдельных сессиях с их версиями библиотек.

В Bash-ячейке замените пути на свои и запустите оценку. `prepare` проверяет 2 147 вопросов и 40 баз, `smoke` оценивает первые 24 вопроса, `full` — весь test.

```bash
set -e
PROJECT=/kaggle/working/BaseModel-vs-SFT
RUNNER="$PROJECT/experiments/experiment_4/src/kaggle_full_ft_eval.py"
SPIDER_ARCHIVE=/path/to/spider_data.zip
FULL_CHECKPOINT=/path/to/full/final
LORA_MERGED=/path/to/lora_merged
OUTPUT=/kaggle/working/experiment_4_eval

python "$RUNNER" --phase prepare --spider-archive "$SPIDER_ARCHIVE" \
  --output-root "$OUTPUT"

run_eval() {
  CUDA_VISIBLE_DEVICES=0 python "$RUNNER" --phase "$1" \
    --spider-archive "$SPIDER_ARCHIVE" --checkpoint "$2" \
    --dtype fp16 --output-root "$OUTPUT/$3"
}

run_eval smoke "$FULL_CHECKPOINT" full_ft
run_eval smoke "$LORA_MERGED" lora
run_eval full "$FULL_CHECKPOINT" full_ft
run_eval full "$LORA_MERGED" lora
```

В `full_ft/full/` и `lora/full/` под `$OUTPUT` появятся `metrics.json`, `predictions.jsonl`, манифест и архив `spider_test_full.zip` с файлом SHA‑256. Проверить обе пары можно командой:

```bash
for run in full_ft lora; do
  python "$RUNNER" --phase verify --bundle "$OUTPUT/$run/full/spider_test_full.zip"
done
```

Сверьте новые результаты с сохранёнными [метриками Full FT](results/participant4_spider_test/full_ft_metrics.json) и [метриками LoRA](results/participant4_spider_test/lora_metrics.json). SHA‑256 опубликованного оценщика (`89fc5d7c23aa42c9d6df43f68c0ccd1f949a8e6b87f3d15523d3ff5fc4dd8d88`) отличается от записанного в манифестах исходного прогона (`75dd31cfff0a403b526aba00ee04c9eeedea55c8e8b478b4d3e1837383942c92`). Для побайтового повтора нужны файл раннера с исходной контрольной суммой, те же веса и окружение.
