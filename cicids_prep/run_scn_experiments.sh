#!/usr/bin/env bash
# Эксперименты с SCN (см. processed/SCN_EXPERIMENTS.md).
# Пример: bash run_scn_experiments.sh data/processed-dedup-on "selfcheck smoke"
#   $1 - папка основного прогона с --dedup-on model (clean.parquet, split_time.parquet); результаты пишутся в $1/checks
#   $2 - какие шаги выполнить (через пробел). Шаги: selfcheck smoke tune main cap summary. По умолчанию: "main".
# Гиперпараметры основных запусков (после подбора на val можно переопределить переменными окружения):
#   LMAX=500 TMAX=100 LAMBDAS="1 5 15 30 50 100 150 200" bash run_scn_experiments.sh data/processed-dedup-on main
set -e
DIR=${1:-data/processed-dedup-on}; STEPS=${2:-main}
LMAX=${LMAX:-500}; TMAX=${TMAX:-100}; LAMBDAS=${LAMBDAS:-"1 5 15 30 50 100 150 200"}
OUT=$DIR/checks; mkdir -p $OUT
CLEAN=$DIR/clean.parquet; SPLIT=$DIR/split_time.parquet
run() { python 11_scn_experiments.py --clean $CLEAN "$@" --outdir $OUT; }
has() { [[ " $STEPS " == *" $1 "* ]]; }

# 0) проверка кода на синтетических данных (~1 мин)
has selfcheck && python scn_selfcheck.py

# 1) быстрая проверка на реальных данных: ограничение 2 000, 20 узлов, 1 сид (~1-2 мин)
has smoke && run --protocol time --split $SPLIT --tag smoke_time --cap 2000 --L-max 20 --seeds 0 --eval-every 5

# 2) подбор гиперпараметров на val: сид 0, протокол C, ограничение 20 000, длинная кривая (до 1000 узлов).
#    Сравниваются T_max и набор lambda; по кривым val (scn_tune_*_curve.csv) выбирают L_max, T_max, lambda для основных запусков.
if has tune; then
  for T in 50 100 200; do
    run --protocol time --split $SPLIT --tag tune_T${T}_lamPaper --cap 20000 --L-max 1000 --T-max $T --seeds 0 --eval-every 50 \
        --lambdas 1 5 15 30 50 100 150 200
    run --protocol time --split $SPLIT --tag tune_T${T}_lamArchive --cap 20000 --L-max 1000 --T-max $T --seeds 0 --eval-every 50 \
        --lambdas 0.5 1 3 5 7 9 15 25 50 100 150 200
  done
fi

# 3) основные запуски: протокол C и протокол A, ограничение 20 000, 5 сидов
if has main; then
  run --protocol time   --split $SPLIT --tag time_cap20000   --cap 20000 --L-max $LMAX --T-max $TMAX --lambdas $LAMBDAS
  run --protocol random --dedup-on model --tag random_cap20000 --cap 20000 --L-max $LMAX --T-max $TMAX --lambdas $LAMBDAS
fi

# 4) ограничение на класс и время обучения: протокол C, 3 сида (20 000 берётся из шага main; для честного сравнения
#    времени запускайте на одной машине и по одному)
if has cap; then
  for CAP in 5000 60000; do
    run --protocol time --split $SPLIT --tag time_cap${CAP}_s3 --cap $CAP --L-max $LMAX --T-max $TMAX --lambdas $LAMBDAS --seeds 0 1 2
  done
  run --protocol time --split $SPLIT --tag time_cap20000_s3 --cap 20000 --L-max $LMAX --T-max $TMAX --lambdas $LAMBDAS --seeds 0 1 2
fi

# 5) сводные таблицы и сравнение с Random Forest (csv из 08_rf_seeds.py лежат в тех же checks)
if has summary; then
  python 12_summarize_scn.py --checks $OUT \
      --compare time_cap20000=$OUT/rf_time_base.csv random_cap20000=$OUT/rf_random_base.csv
fi
