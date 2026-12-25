#!/usr/bin/env bash
# Сравнение шести моделей на полной выборке протокола C (см. MODELS_COMPARISON.md): те же условия, что у полного запуска
# DeepSCN time_full_4x175sum - разбиение split_time.parquet, без ограничения на класс (--cap 0), сиды 0 1 2.
# Пример: bash run_compare_full.sh data/processed-dedup-on "rf"
#   $1 - папка основного прогона с --dedup-on model (clean.parquet, split_time.parquet); результаты пишутся в $1/checks
#   $2 - шаги через пробел: smoke rf xgb mlp mlp2 scn dscn summary. По умолчанию: "summary".
# Шаги моделей запускайте по одному (время обучения сравнивается, параллельные запуски его искажают).
# Готовые результаты не перезаписываются: шаг пропускается, если csv уже есть (FORCE=1 - перезапустить).
# SCN_SEEDS - сиды SCN (по умолчанию "1 2": сид 0 уже есть в scn_time_full.csv, сделан на той же машине).
set -e
DIR=${1:-data/processed-dedup-on}; STEPS=${2:-summary}
SEEDS=${SEEDS:-"0 1 2"}; SCN_SEEDS=${SCN_SEEDS:-"1 2"}
OUT=$DIR/checks; mkdir -p $OUT
CLEAN=$DIR/clean.parquet; SPLIT=$DIR/split_time.parquet
DATA="--clean $CLEAN --protocol time --split $SPLIT --cap 0 --outdir $OUT"
LAMBDAS="0.5 1 3 5 7 9 15 25 50 100 150 200"     # набор lambda из архива (SCN_CAP_ANALYSIS.md, раздел 6)
has() { [[ " $STEPS " == *" $1 "* ]]; }
fresh() { if [[ -f $1 && -z $FORCE ]]; then echo "пропуск: $1 уже есть (FORCE=1 - перезапустить)"; return 1; fi; }

# 0) быстрая проверка трёх новых моделей: ограничение 2 000, сид 0, мало раундов/эпох (~1 мин; результаты smoke_*)
if has smoke; then
  S="--clean $CLEAN --protocol time --split $SPLIT --cap 2000 --seeds 0 --outdir $OUT --tag smoke"
  python 15_baselines.py --model rf  $S
  python 15_baselines.py --model xgb $S --xgb-rounds 30
  python 15_baselines.py --model mlp $S --mlp-epochs 3
fi

# 1) Random Forest: 60 деревьев, balanced_subsample (как 08_rf_seeds.py)
has rf  && fresh $OUT/rf_time_full_s3.csv  && python 15_baselines.py --model rf  $DATA --tag time_full_s3 --seeds $SEEDS
# 2) XGBoost: до 1000 раундов, остановка по macro-F1 на val (терпение 50 раундов)
has xgb && fresh $OUT/xgb_time_full_s3.csv && python 15_baselines.py --model xgb $DATA --tag time_full_s3 --seeds $SEEDS
# 3) MLP 256-128: до 100 эпох, остановка по macro-F1 на val (терпение 10 эпох)
has mlp && fresh $OUT/mlp_time_full_s3.csv && python 15_baselines.py --model mlp $DATA --tag time_full_s3 --seeds $SEEDS
# 3b) MLP-2 (подобранные гиперпараметры: веса sqrt, 512-256, батч 16384, lr 3e-4): до 60 эпох, терпение 12
has mlp2 && fresh $OUT/mlp_time_full_s3_sqrt.csv && python 15_baselines.py --model mlp $DATA --tag time_full_s3_sqrt --seeds $SEEDS \
    --class-weight sqrt --mlp-hidden 512 256 --mlp-batch 16384 --mlp-lr 3e-4 --mlp-alpha 1e-4 --mlp-epochs 60 --mlp-patience 12

# 4) SCN: параметры scn_time_full (L_max 700, T_max 100, lambda из архива, float32, чекпойнты каждые 50 узлов); ~75 мин на сид
SCN_TAG=time_full_s$(echo $SCN_SEEDS | tr -d ' ')
has scn && fresh $OUT/scn_$SCN_TAG.csv && python 11_scn_experiments.py $DATA --tag $SCN_TAG --seeds $SCN_SEEDS \
    --L-max 700 --T-max 100 --lambdas $LAMBDAS --dtype float32 --eval-every 50

# 5) DeepSCN: уже выполнен (dscn_time_full_4x175sum.csv); команда - для воспроизведения; ~70 мин на сид
has dscn && fresh $OUT/dscn_time_full_4x175sum.csv && python 13_dscn_experiments.py $DATA --tag time_full_4x175sum --seeds $SEEDS \
    --layers 175 175 175 175 --constraint sum --T-max 100 --lambdas $LAMBDAS --dtype float32 --eval-every 50

# 6) сводная таблица (markdown в stdout; вставить в MODELS_COMPARISON.md, раздел 3)
has summary && python 16_compare_models.py --checks $OUT \
    --runs "Random Forest=rf_time_full_s3.csv" "XGBoost=xgb_time_full_s3.csv" "MLP=mlp_time_full_s3.csv" "MLP-2=mlp_time_full_s3_sqrt.csv" \
           "SCN=scn_time_full.csv+scn_$SCN_TAG.csv" "DeepSCN=dscn_time_full_4x175sum.csv"
exit 0
