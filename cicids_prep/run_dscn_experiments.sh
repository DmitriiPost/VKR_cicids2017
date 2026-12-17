#!/usr/bin/env bash
# Эксперименты с DeepSCN (см. DSCN_IMPLEMENTATION.md, раздел 5).
# Пример: bash run_dscn_experiments.sh data/processed-dedup-on "selfcheck smoke"
#   $1 - папка основного прогона с --dedup-on model (clean.parquet, split_time.parquet); результаты пишутся в $1/checks
#   $2 - какие шаги выполнить (через пробел). Шаги: selfcheck smoke tune tune2 main cap scnref full summary. По умолчанию: "main".
# Архитектура и параметры основных запусков (выбираются по шагу tune, переопределяются переменными окружения):
#   ARCH="175 175 175 175" ARCHTAG=4x175 EXTRA="--lambdas-deep 3 5 7 9 15 25 50 100 150 200" \
#       bash run_dscn_experiments.sh data/processed-dedup-on "main cap scnref summary"
#   TMAX, LAMBDAS - как у SCN; EXTRA - дополнительные флаги 13_dscn_experiments.py для шагов main, cap, full
#   (в шагах tune и scnref EXTRA не используется: там параметры заданы явно).
# Время на этой машине (Intel i7-8550U, 4 ядра) для 4 x 175 при ограничении 20 000: ~6 мин на сид (~3.5 мин с --lambdas-deep).
set -e
DIR=${1:-data/processed-dedup-on}; STEPS=${2:-main}
ARCH=${ARCH:-"175 175 175 175"}; ARCHTAG=${ARCHTAG:-4x175}; TMAX=${TMAX:-100}
LAMBDAS=${LAMBDAS:-"0.5 1 3 5 7 9 15 25 50 100 150 200"}; EXTRA=${EXTRA:-}
LAMDEEP="3 5 7 9 15 25 50 100 150 200"      # набор lambda для слоёв 2, 3, ... в варианте tune_*_ld3 (без 0.5 и 1)
OUT=$DIR/checks; mkdir -p $OUT
CLEAN=$DIR/clean.parquet; SPLIT=$DIR/split_time.parquet
run0() { python 13_dscn_experiments.py --clean $CLEAN "$@" --T-max $TMAX --lambdas $LAMBDAS --outdir $OUT; }
run()  { run0 "$@" $EXTRA; }
has() { [[ " $STEPS " == *" $1 "* ]]; }

# 0) проверка кода на синтетических данных (несколько секунд)
has selfcheck && python dscn_selfcheck.py

# 1) быстрая проверка на реальных данных: ограничение 2 000, 2 слоя по 10 узлов, 1 сид (<1 мин)
has smoke && run0 --protocol time --split $SPLIT --tag smoke_time --cap 2000 --layers 10 10 --seeds 0 --eval-every 5

# 2) подбор на val: сид 0, протокол C, ограничение 20 000, всего 700 узлов (как L_max у SCN); ~45 мин.
#    1x700 - та же сеть, что SCN (для сравнения ранга и времени на этой машине); 4x175 дополнительно: с ослабленным
#    ограничением, с mu по сети и с отдельным набором lambda для слоёв 2-4. Выбор - по val macro-F1 при L*
#    (14_summarize_dscn.py --tune), test не используется.
if has tune; then
  run0 --protocol time --split $SPLIT --tag tune_1x700 --cap 20000 --layers 700 --seeds 0
  run0 --protocol time --split $SPLIT --tag tune_2x350 --cap 20000 --layers 350 350 --seeds 0
  run0 --protocol time --split $SPLIT --tag tune_4x175 --cap 20000 --layers 175 175 175 175 --seeds 0
  run0 --protocol time --split $SPLIT --tag tune_7x100 --cap 20000 --layers 100 100 100 100 100 100 100 --seeds 0
  run0 --protocol time --split $SPLIT --tag tune_4x175_sum --cap 20000 --layers 175 175 175 175 --constraint sum --seeds 0
  run0 --protocol time --split $SPLIT --tag tune_4x175_muglobal --cap 20000 --layers 175 175 175 175 --mu global --seeds 0
  run0 --protocol time --split $SPLIT --tag tune_4x175_ld3 --cap 20000 --layers 175 175 175 175 --lambdas-deep $LAMDEEP --seeds 0
  run0 --protocol time --split $SPLIT --tag tune_7x100_ld3 --cap 20000 --layers 100 100 100 100 100 100 100 --lambdas-deep $LAMDEEP --seeds 0
fi

# 2a) проверка лидеров подбора на 3 сидах (разброс по сидам у SCN на val ~0.01-0.02, сравнимо с разницей конфигураций)
#     и сочетание двух лучших изменений (ослабленное ограничение + отдельный набор lambda); ~45 мин
if has tune2; then
  run0 --protocol time --split $SPLIT --tag tune2_1x700 --cap 20000 --layers 700 --seeds 0 1 2
  run0 --protocol time --split $SPLIT --tag tune2_4x175_sum --cap 20000 --layers 175 175 175 175 --constraint sum --seeds 0 1 2
  run0 --protocol time --split $SPLIT --tag tune2_4x175_ld3 --cap 20000 --layers 175 175 175 175 --lambdas-deep $LAMDEEP --seeds 0 1 2
  run0 --protocol time --split $SPLIT --tag tune2_4x175_sum_ld3 --cap 20000 --layers 175 175 175 175 --constraint sum --lambdas-deep $LAMDEEP --seeds 0 1 2
fi

# 3) основные запуски: протокол C и протокол A, ограничение 20 000, 5 сидов (как time_cap20000 / random_cap20000 у SCN)
if has main; then
  run --protocol time   --split $SPLIT --tag time_cap20000_$ARCHTAG   --cap 20000 --layers $ARCH
  run --protocol random --dedup-on model --tag random_cap20000_$ARCHTAG --cap 20000 --layers $ARCH
fi

# 4) ограничение на класс: протокол C, 3 сида (как time_cap*_s3 у SCN)
if has cap; then
  for CAP in 5000 20000 60000; do
    run --protocol time --split $SPLIT --tag time_cap${CAP}_s3_$ARCHTAG --cap $CAP --layers $ARCH --seeds 0 1 2
  done
fi

# 5) время SCN на этой машине (запуски SCN в checks/ сделаны на другой машине, их время не сравнимо): один слой из
#    700 узлов - та же сеть, что SCN; сид 0, ограничения 5 000, 20 000, 60 000. Качество SCN берётся из scn_*.csv.
if has scnref; then
  for CAP in 5000 20000 60000; do
    run0 --protocol time --split $SPLIT --tag scnref_cap$CAP --cap $CAP --layers 700 --seeds 0
  done
fi

# 6) без ограничения на класс: экономный режим float32, 1 сид (пробный запуск: FULL_ARCH="25 25 25 25"); несколько часов
if has full; then
  run --protocol time --split $SPLIT --tag time_full_$ARCHTAG --cap 0 --dtype float32 --layers ${FULL_ARCH:-$ARCH} --seeds 0 --eval-every 50
fi

# 7) сводные таблицы: подбор, сравнение с SCN по качеству (scn_*.csv) и по времени на этой машине (scnref_*, сид 0)
if has summary; then
  CMP=""
  for P in time_cap20000 random_cap20000 time_cap5000_s3 time_cap20000_s3 time_cap60000_s3 time_full; do
    [[ -f $OUT/dscn_${P}_$ARCHTAG.csv && -f $OUT/scn_$P.csv ]] && CMP="$CMP ${P}_$ARCHTAG=$P"
  done
  for CAP in 5000 20000 60000; do
    [[ -f $OUT/dscn_time_cap${CAP}_s3_$ARCHTAG.csv && -f $OUT/dscn_scnref_cap$CAP.csv ]] && CMP="$CMP time_cap${CAP}_s3_$ARCHTAG=scnref_cap$CAP"
  done
  python 14_summarize_dscn.py --checks $OUT --tune ${CMP:+--compare $CMP}
fi
