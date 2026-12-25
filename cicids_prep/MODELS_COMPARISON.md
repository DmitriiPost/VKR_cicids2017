# Сравнение моделей на полной выборке: Random Forest, XGBoost, MLP, MLP-2, SCN, DeepSCN

Документ сравнивает шесть моделей в одинаковых условиях — тех же, что у полного запуска DeepSCN `time_full_4x175sum` (`DSCN_RESULTS.md`, раздел 3.7). MLP-2 — тот же MLP из `15_baselines.py`, но с подобранными гиперпараметрами (главное — веса классов `sqrt` вместо `balanced`); исходный MLP оставлен для сравнения.

## 1. Общие условия

| Параметр | Значение |
|---|---|
| Данные | основной набор `data/processed-dedup-on` (`--dedup-on model`): 68 признаков без `Destination Port`, 15 классов |
| Разбиение | протокол C (stratified temporal split), файл `split_time.parquet` — одно и то же для всех сидов |
| Ограничение на класс | нет (`--cap 0`): train 1 538 928, val 308 248, test 305 966 потоков |
| Предобработка | `exp_data.DataProvider`, общая для всех моделей: пропуски — медиана train, `slog` для столбцов с max > 1000, min-max в [0, 1] по полному train; матрицы признаков — `float32` |
| Сиды | 0, 1, 2. Разбиение от сида не зависит, сид меняет только `random_state` модели |
| Выбор модели | по macro-F1 на val (классы с ≥ 50 потоков в val), при равенстве — меньшая модель; test — при выбранном L\* |
| Метрики на test | macro-F1 по всем классам test; macro-F1 по классам с ≥ 50 потоков; F1 PortScan; accuracy |
| Время | `train_time_s` — только обучение, без подготовки данных и оценки на val; одна машина (AMD Ryzen 7 7435HS, на ней же выполнен DeepSCN) |

`float32`: у всех моделей на вход подаются одни и те же матрицы `float32`. У SCN и DeepSCN `--dtype float32` дополнительно задаёт точность внутренних вычислений (экономный режим полного запуска). Random Forest и XGBoost внутри и так работают в `float32`, MLP и MLP-2 (scikit-learn) считают в типе входных данных, то есть тоже в `float32`.

## 2. Модели и параметры

| Модель | Скрипт | Параметры | Что такое L\* |
|---|---|---|---|
| Random Forest | `15_baselines.py --model rf` | 60 деревьев, `class_weight = balanced_subsample`, глубина не ограничена (как в `08_rf_seeds.py`) | выбора нет: L\* = 60 деревьев |
| XGBoost | `15_baselines.py --model xgb` | `hist`, `eta = 0.1`, `max_depth = 8`, `subsample = 0.8`, `colsample_bytree = 0.8`, `lambda = 1`, `max_bin = 256`; веса классов `balanced`; до 1000 раундов, остановка, если macro-F1 на val не растёт 50 раундов | число раундов |
| MLP | `15_baselines.py --model mlp` | 2 скрытых слоя 256-128, ReLU, Adam (`lr = 1e-3`), батч 1024, L2 `alpha = 1e-4`; веса классов `balanced`; до 100 эпох, остановка, если macro-F1 на val не растёт 10 эпох | число эпох |
| MLP-2 | `15_baselines.py --model mlp` | те же данные и протокол, другие гиперпараметры (подобраны на val, сид 0, полный train): 2 скрытых слоя 512-256, ReLU, Adam (`lr = 3e-4`), батч 16384, L2 `alpha = 1e-4`; веса классов `sqrt`; до 60 эпох, остановка, если macro-F1 на val не растёт 12 эпох | число эпох |
| SCN | `11_scn_experiments.py` | `L_max = 700`, `T_max = 100`, `λ` из архива (0.5 … 200), `solver = gram`, `float32`, чекпойнты каждые 50 узлов | число узлов |
| DeepSCN | `13_dscn_experiments.py` | 4 слоя по 175 узлов, `--constraint sum`, остальное как у SCN | число узлов (и архитектура) |

Веса классов `balanced`: вес примера класса k равен n / (K · n_k), средний вес примера — 1. Веса `sqrt`: w_k ~ 1 / sqrt(n_k), средний вес примера — 1. SCN и DeepSCN обучаются без весов (МНК по one-hot). Решающая разница между MLP и MLP-2 — именно веса: `balanced` завышает веса редких классов в сотни раз, из-за чего точность BENIGN (85% train) проседает и val-кривая сильно осциллирует; `sqrt` сглаживает это.

## 3. Результаты (протокол C, без ограничения, test при L\*)

| Модель | сидов | L* | val macro-F1 (≥ порога) | macro-F1 | macro-F1 (≥ порога) | F1 PortScan | accuracy | обучение, с | предсказание test, с |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 3 (0, 1, 2) | 60 ± 0 | 0.750 ± 0.028 | 0.642 ± 0.027 | 0.658 ± 0.011 | 0.232 ± 0.012 | 0.9733 ± 0.0007 | 68.7 ± 1.0 | 0.7 ± 0.0 |
| XGBoost | 3 (0, 1, 2) | 98 ± 8 | 0.767 ± 0.005 | 0.708 ± 0.029 | 0.716 ± 0.003 | 0.160 ± 0.003 | 0.9717 ± 0.0023 | 188.6 ± 14.4 | 0.7 ± 0.1 |
| MLP | 3 (0, 1, 2) | 21 ± 6 | 0.543 ± 0.004 | 0.380 ± 0.006 | 0.455 ± 0.022 | 0.111 ± 0.015 | 0.9210 ± 0.0146 | 288.6 ± 69.5 | 0.3 ± 0.0 |
| MLP-2 | 3 (0, 1, 2) | 42 ± 19 | 0.712 ± 0.013 | 0.606 ± 0.004 | 0.656 ± 0.011 | 0.349 ± 0.288 | 0.9704 ± 0.0025 | 556.9 ± 154.6 | 0.7 ± 0.0 |
| SCN | 3 (0, 1, 2) | 667 ± 29 | 0.623 ± 0.006 | 0.446 ± 0.013 | 0.557 ± 0.016 | 0.551 ± 0.027 | 0.9511 ± 0.0117 | 4421.9 ± 36.7 | 2.5 ± 0.0 |
| DeepSCN | 3 (0, 1, 2) | 683 ± 29 | 0.628 ± 0.016 | 0.457 ± 0.003 | 0.572 ± 0.003 | 0.617 ± 0.056 | 0.9506 ± 0.0074 | 4007.9 ± 34.9 | 3.5 ± 0.0 |

Значения — среднее ± стандартное отклонение по сидам. «≥ порога» — классы с ≥ 50 потоков (в val для столбца val, в test для столбцов test). Порог 50 потоков в test проходят 12 классов из 15.

F1 по классам на test (L\*, среднее по сидам):

| Класс | test, потоков | Random Forest | XGBoost | MLP | MLP-2 | SCN | DeepSCN |
|---|---:|---:|---:|---:|---:|---:|---:|
| BENIGN | 274 385 | 0.987 | 0.988 | 0.960 | 0.986 | 0.974 | 0.974 |
| DoS Hulk | 14 088 | 0.857 | 0.919 | 0.757 | 0.630 | 0.303 | 0.298 |
| DDoS | 14 045 | 0.882 | 0.844 | 0.944 | 0.994 | 0.994 | 0.994 |
| FTP-Patator | 787 | 0.994 | 0.992 | 0.962 | 0.986 | 0.947 | 0.967 |
| DoS GoldenEye | 776 | 0.916 | 0.904 | 0.602 | 0.844 | 0.806 | 0.769 |
| DoS slowloris | 705 | 0.584 | 0.856 | 0.461 | 0.478 | 0.409 | 0.416 |
| SSH-Patator | 457 | 0.950 | 0.940 | 0.329 | 0.862 | 0.905 | 0.917 |
| Bot | 204 | 0.054 | 0.776 | 0.098 | 0.780 | 0.000 | 0.000 |
| Web Attack - Brute Force | 193 | 0.747 | 0.622 | 0.083 | 0.777 | 0.784 | 0.803 |
| PortScan | 185 | 0.232 | 0.160 | 0.111 | 0.349 | 0.551 | 0.617 |
| DoS Slowhttptest | 76 | 0.502 | 0.338 | 0.117 | 0.170 | 0.009 | 0.109 |
| Web Attack - XSS | 54 | 0.194 | 0.252 | 0.034 | 0.012 | 0.000 | 0.000 |
| Web Attack - Sql Injection | 5 | 0.492 | 0.742 | 0.008 | 0.091 | 0.000 | 0.000 |
| Infiltration | 4 | 0.578 | 0.289 | 0.034 | 0.468 | 0.000 | 0.000 |
| Heartbleed | 2 | 0.667 | 1.000 | 0.208 | 0.667 | 0.000 | 0.000 |

## 4. Как запускать

Все команды — из папки `cicids_prep`. Перед первым запуском нужно поставить зависимости: `pip install -r ../requirements.txt`. Добавились `xgboost`, а для весов классов в MLP нужен `scikit-learn` не ниже 1.7.

Модели запускайте по одной: время обучения сравнивается между моделями, а параллельные запуски его искажают. Шаг пропускается, если его результат уже есть; чтобы перезапустить, задайте `FORCE=1`.

| Шаг | Команда | Результат в `data/processed-dedup-on/checks/` |
|---|---|---|
| проверка (≈ 1 мин) | `bash run_compare_full.sh data/processed-dedup-on smoke` | `rf_smoke*`, `xgb_smoke*`, `mlp_smoke*` |
| Random Forest | `bash run_compare_full.sh data/processed-dedup-on rf` | `rf_time_full_s3*.csv` |
| XGBoost | `bash run_compare_full.sh data/processed-dedup-on xgb` | `xgb_time_full_s3*.csv` |
| MLP | `bash run_compare_full.sh data/processed-dedup-on mlp` | `mlp_time_full_s3*.csv` |
| MLP-2 | `bash run_compare_full.sh data/processed-dedup-on mlp2` | `mlp_time_full_s3_sqrt*.csv` |
| SCN, сиды 1–2 | `bash run_compare_full.sh data/processed-dedup-on scn` | `scn_time_full_s12*.csv` |
| DeepSCN | уже выполнен; повтор: `FORCE=1 bash run_compare_full.sh data/processed-dedup-on dscn` | `dscn_time_full_4x175sum*.csv` |
| сводная таблица | `bash run_compare_full.sh data/processed-dedup-on summary` | markdown в stdout — заменить им таблицы раздела 3 |

SCN: сид 0 уже посчитан на этой же машине (`scn_time_full.csv`, `DSCN_RESULTS.md`, раздел 3.7). Поэтому шаг `scn` считает только сиды 1–2, а сводка объединяет оба файла. Чтобы пересчитать все три сида под одним тегом, используйте `SCN_SEEDS="0 1 2"` (тег будет `time_full_s012`; в сводке тогда повтор сида 0 берётся из нового файла).

Те же запуски напрямую (без `run_compare_full.sh`):

```bash
D="--clean data/processed-dedup-on/clean.parquet --protocol time --split data/processed-dedup-on/split_time.parquet --cap 0 --outdir data/processed-dedup-on/checks"
python 15_baselines.py --model rf  $D --tag time_full_s3 --seeds 0 1 2
python 15_baselines.py --model xgb $D --tag time_full_s3 --seeds 0 1 2
python 15_baselines.py --model mlp $D --tag time_full_s3 --seeds 0 1 2
python 15_baselines.py --model mlp $D --tag time_full_s3_sqrt --seeds 0 1 2 \
    --class-weight sqrt --mlp-hidden 512 256 --mlp-batch 16384 --mlp-lr 3e-4 \
    --mlp-alpha 1e-4 --mlp-epochs 60 --mlp-patience 12
python 11_scn_experiments.py $D --tag time_full_s12 --seeds 1 2 --L-max 700 --T-max 100 \
    --lambdas 0.5 1 3 5 7 9 15 25 50 100 150 200 --dtype float32 --eval-every 50
python 13_dscn_experiments.py $D --tag time_full_4x175sum --seeds 0 1 2 --layers 175 175 175 175 --constraint sum \
    --T-max 100 --lambdas 0.5 1 3 5 7 9 15 25 50 100 150 200 --dtype float32 --eval-every 50
python 16_compare_models.py --checks data/processed-dedup-on/checks
```

`15_baselines.py` поддерживает те же условия, что и остальные скрипты: `--protocol random --dedup-on model`, `--cap N` (0 — без ограничения), `--seeds`, `--min-support`. Кроме того, у него есть `--class-weight balanced|sqrt|none` и параметры моделей (`--rf-trees`, `--xgb-*`, `--mlp-*`, см. `python 15_baselines.py -h`). Например, протокол A с ограничением 20 000 на 5 сидах, как `random_cap20000` у SCN и DeepSCN:

```bash
python 15_baselines.py --model xgb --clean data/processed-dedup-on/clean.parquet --protocol random --dedup-on model \
    --tag random_cap20000 --cap 20000 --outdir data/processed-dedup-on/checks
```

Файлы `15_baselines.py` имеют тот же формат, что у SCN и DeepSCN. `<model>_<tag>.csv` содержит строку на сид: метрики test для итоговой модели (`test_final_*`) и при L\* (`test_best_*`), а также время. Рядом лежат `_perclass.csv` (P/R/F1 по классам) и `_curve.csv` (кривая на val: по раундам у XGBoost, по эпохам у MLP). Внимание: `rf_time_base.csv` и другие файлы из `08_rf_seeds.py` имеют другой формат (строка на класс), поэтому для новых запусков нужны новые теги.

Ориентировочное время на сид (замер на i7-8550U, 8 потоков, полный train; на AMD должно быть быстрее):
- XGBoost — ≈ 3 с на раунд; при 1000 раундах это до ≈ 50 мин, ранняя остановка сокращает время;
- MLP — ≈ 13 с на эпоху, до 100 эпох — до ≈ 22 мин;
- MLP-2 — ≈ 11–13 с на эпоху (батч 16384), до 60 эпох — до ≈ 12 мин; на AMD (Ryzen 7 7435HS) фактический прогон — 380–665 с на сид;
- Random Forest — ≈ 2 мин;
- SCN и DeepSCN — ≈ 70–75 мин.

## 5. Оговорки

- **Подбор гиперпараметров.** У Random Forest, XGBoost и MLP гиперпараметры не подбирались: взяты распространённые значения, а у RF — значения из `08_rf_seeds.py`. У MLP-2 они подобраны по val macro-F1 на полном train, сид 0 (семь конфигураций: варианты весов `balanced`/`sqrt`, размера сети, батча и lr): решающий фактор — веса `sqrt`, вклад архитектуры 512-256 и батча 16384 меньше. У SCN и DeepSCN конфигурация подобрана на val при ограничении 20 000 (`SCN_CAP_ANALYSIS.md`, раздел 6; `DSCN_RESULTS.md`, раздел 2). Ранняя остановка XGBoost и MLP по val — аналог выбора L\* у SCN и DeepSCN. У RF по val ничего не выбирается.
- **Веса классов.** RF, XGBoost и MLP обучаются с весами классов (`balanced`), MLP-2 — с `sqrt`, SCN и DeepSCN — без них. На полной выборке BENIGN составляет 85% train, поэтому выбор схемы весов заметно влияет на macro-F1 (см. строку MLP и MLP-2 в таблицах). Если нужно сравнение «без весов», запустите `15_baselines.py` с `--class-weight none` и другим тегом.
- **Время XGBoost.** В `train_time_s` XGBoost входит пересчёт предсказаний на val после каждого раунда (его делает сама библиотека, он мал). Подсчёт macro-F1 вынесен в `eval_val_time_s`. У MLP оценка на val целиком вынесена в `eval_val_time_s`.
- **Предсказание test.** У SCN и DeepSCN `predict_test_time_s` замеряется для итоговой модели, у моделей из `15_baselines.py` — для модели при L\*.
- **Число сидов.** Три сида — небольшая выборка: разброс по сидам (± в таблице) нужно учитывать при сравнении.
