# Практика 2: настройка обучения PandaPickCube

**Студент:** Кунавин Кирилл Витальевич  
**Группа:** M8O-403Б-23  
**Вуз:** МАИ

Пять экспериментов с PPO: сравнение длительности обучения и весов компонентов награды. Обучение выполнено в Google Colab на T4; для каждой политики оценены десять эпизодов с одинаковыми seed 42–51. Успех означает, что расстояние от куба до цели **в конце эпизода** меньше 0.05 м.

| Эксперимент | Единственное изменение относительно baseline | mean_reward обучения | SR (k/10) | Δ SR, п.п. |
|---|---|---:|---:|---:|
| baseline | Нет | 1347.14 | 10/10 | — |
| scale_half | max_iters: 1001 → 500 | 684.87 | 0/10 | −100 |
| box_target_strong | box_target: 8 → 40 | 4777.92 | 10/10 | 0 |
| qpos_strong | robot_target_qpos: 0.3 → 30 | 4337.97 | 0/10 | −100 |
| box_target_4 | box_target: 8 → 4 | 999.09 | 10/10 | 0 |

![Сравнение результатов](figures/experiment_comparison.png)

Полный анализ, поиск параметров, гипотеза и ограничения — в [REPORT.md](REPORT.md). Исходные числа — в [results/summary.csv](results/summary.csv), результаты каждого из 50 оценочных эпизодов — в `results/<experiment>/evaluation.json`. Источники кода и помощь ИИ описаны в [SOURCE.md](SOURCE.md).

Сверка по урокам и границы сохранённых материалов — в [REQUIREMENTS_AUDIT.md](REQUIREMENTS_AUDIT.md). Полная таблица наблюдений в формате заданий — [results/observations.csv](results/observations.csv).

## Главные результаты

При 500 итерациях политика не решила ни одного из десяти тестовых эпизодов. Сильное увеличение вспомогательной награды `robot_target_qpos` дало высокую награду обучения, но SR = 0/10. Уменьшение `box_target` снизило награду, сохранив SR = 10/10: самостоятельная гипотеза подтвердилась только по награде.

## Графики и видео

[Кривая baseline](figures/baseline_curve.png) · [Четыре сохранённые кривые обучения](figures/available_training_curves.png)

Видео первого оценочного эпизода: [baseline](videos/baseline.mp4) · [box_target_strong](videos/box_target_strong.mp4) · [qpos_strong](videos/qpos_strong.mp4).

## Воспроизведение

Нужна Linux/Colab-среда с NVIDIA GPU. Это инструкция для нового воспроизведения, а не требование повторять готовые обучения.

```bash
python -m pip install -r requirements.txt
python run_experiment.py --experiment baseline
python evaluate.py --checkpoint logs/baseline/model_1000.pt --episodes 10 --seed 42
```

В Colab при конфликте предустановленных плагинов JAX сначала удаляются `jax`, `jaxlib`, `jax-cuda12-plugin`, `jax-cuda12-pjrt`, `jax-cuda13-plugin`, `jax-cuda13-pjrt`, затем устанавливаются зависимости. Для первого импорта после смены пакетов может потребоваться перезапуск сеанса. Полный фактический список пакетов последней оценки сохранён в `evidence/requirements-evaluation.txt`.

Другие условия запускаются заменой имени в `--experiment` на `scale_half`, `box_target_strong`, `qpos_strong`, `box_target_4`. Каждое обучение начинается заново с дефолтной конфигурации среды и одним изменением. Чекпоинты сохраняются каждые 50 итераций. Последний чекпоинт сокращённого опыта — `model_499.pt`, остальных — `model_1000.pt`.

```bash
python run_experiment.py --experiment baseline --resume logs/baseline/model_100.pt
```

После прерывания продолжение загружает модель и оптимизатор, но не восстанавливает состояние симулятора. Файл `timing.json` описывает последний завершённый отрезок; это не полное время прерывавшегося обучения.

Готовые модели, доступные в этой сборке, можно проверить без нового обучения:

```bash
python evaluate.py --checkpoint checkpoints/baseline/model_1000.pt --output logs/baseline_check/evaluation.json
python evaluate.py --checkpoint checkpoints/box_target_4/model_1000.pt --output logs/box4_check/evaluation.json
```

`inference.py` из учебного проекта позволяет записать видео через `--record video.mp4`. Для оценки SR используется `evaluate.py`: результаты пишутся после каждого эпизода в локальный JSON. CPU поддерживается для оценки через `--device cpu`, но потребует больше времени.

## Состав и сохранность материалов

- `results/` — условия, сводка и 50 оценочных эпизодов.
- `figures/` — сравнение всех опытов, кривая baseline и четыре доступные тренировочные кривые, PNG и SVG.
- `evidence/` — логи baseline, выводы сохранённых блокнотов и сведения об источниках.
- `checkpoints/` — четыре финальные модели: baseline, box_target_strong, qpos_strong и box_target_4; SHA-256 в `manifest.json`.
- `notebooks/` — выполненные блокноты как дополнительное подтверждение.
- `videos/` — просмотренные видео первых оценочных эпизодов baseline, box_target_strong и qpos_strong.

Материалы с Google Диска добавлены в `evidence/source_drive/`: полные логи и конфигурации четырёх обучений, TensorBoard-файлы, оценки и видео. Единственный опыт без сохранённого полного тренировочного ряда и модели — `scale_half`: его метрики и все десять оценочных эпизодов восстановлены из сохранённого вывода Colab. Поэтому форма его кривой не выдумывается. Сравнение baseline/scale_half ограничено финальными метриками, временем и измеренными признаками поведения. Статус артефактов — `evidence/inventory.json`.
