# Changelog

Записи сверху вниз, от свежих к старым. Внутри даты коммиты объединены (уточняющие — в общую запись). Файлы: код, скрипты и документы; результаты прогонов (csv, png, json, docx-выгрузки прогонов) не перечисляются.

## 2026-12-25

В сравнение моделей добавлена MLP-2 — тот же MLP из `15_baselines.py`, но с гиперпараметрами, подобранными на val macro-F1 (полный train, протокол C, сид 0): 2 скрытых слоя 512-256, Adam `lr = 3e-4`, батч 16384, L2 `alpha = 1e-4`, веса классов `sqrt` (решающий фактор — они; `balanced` завышал веса редких классов и рушил точность BENIGN), до 60 эпох, терпение 12. Выполнен полный прогон на 3 сидах (`time_full_s3_sqrt`): test macro-F1 0.606 против 0.380 у исходного MLP, по классам с ≥ 50 потоков — 0.656 против 0.455 (уровень RF, чуть ниже XGBoost); исходный MLP оставлен в таблицах для сравнения. В `run_compare_full.sh` добавлен шаг `mlp2`, в `16_compare_models.py` — MLP-2 в сводке по умолчанию, `MODELS_COMPARISON.md` переписан под шесть моделей (таблицы, команды, оговорки про подбор гиперпараметров и веса).

- `cicids_prep/MODELS_COMPARISON.md` — MLP-2: параметры, результаты, команды, оговорки; «пять моделей» → «шесть»
- `cicids_prep/run_compare_full.sh` — шаг `mlp2` и MLP-2 в сводке `summary`
- `cicids_prep/16_compare_models.py` — `MLP-2=mlp_time_full_s3_sqrt.csv` в `DEFAULT_RUNS`

## 2026-12-23

Добавлено сравнение пяти моделей (Random Forest, XGBoost, MLP, SCN, DeepSCN) на полной выборке в условиях DeepSCN `time_full_4x175sum`: скрипт бейзлайнов `15_baselines.py` с теми же данными, разбиением и предобработкой, что у SCN/DeepSCN, сводная таблица `16_compare_models.py` и обёртка `run_compare_full.sh` (smoke-проверка, прогоны моделей по одной, summary). Обновлены зависимости: `xgboost`, для весов классов в MLP нужен scikit-learn ≥ 1.7. Выполнены прогоны RF, XGBoost, MLP (сид 0–2) и SCN (сиды 1–2; сид 0 взят из более раннего запуска), таблицы результатов в `MODELS_COMPARISON.md` заполнены. Попутно исправлен вызов `precision_recall_fscore_support` в `08_rf_seeds.py` (явный `average=None` — совместимость с новой версией scikit-learn).

- `cicids_prep/15_baselines.py` — новый: RF, XGBoost, MLP в условиях SCN/DeepSCN (веса классов, ранняя остановка по val, кривые `_curve.csv`)
- `cicids_prep/16_compare_models.py` — новый: сводная таблица пяти моделей (markdown в stdout)
- `cicids_prep/run_compare_full.sh` — новый: пошаговый запуск сравнения
- `cicids_prep/MODELS_COMPARISON.md` — новый: условия, параметры, результаты, команды, оговорки
- `cicids_prep/README.md` — строка о новых скриптах
- `cicids_prep/08_rf_seeds.py` — фикс `average=None`
- `requirements.txt` — `xgboost>=2.0`, `scikit-learn>=1.7`

## 2026-12-18

Выполнен полный запуск DeepSCN без ограничения на класс (`time_full_4x175sum`, 4 × 175, `--constraint sum`, сиды 0–2): результаты и анализ добавлены в `DSCN_RESULTS.md` (раздел 3.7). Из «Ограничений» `DSCN_IMPLEMENTATION.md` убраны два пункта, потерявших актуальность после основных запусков (отсутствие результатов для сравнения с SCN; примечание про набор `lambdas_deep`).

- `cicids_prep/DSCN_RESULTS.md` — раздел 3.7: полный запуск без ограничения
- `cicids_prep/DSCN_IMPLEMENTATION.md` — чистка устаревших «Ограничений»

## 2026-12-17

Реализована DeepSCN (глубокая SCN, Wang & Li, IJCNN 2018) и сравнение с SCN на CICIDS2017: ядро `dscn_core.py` (послойная генерация узлов, `--constraint sum|global`, сброс `j` в начале слоя), самопроверка `dscn_selfcheck.py`, эксперименты `13_dscn_experiments.py` с чекпойнтами, сводка `14_summarize_dscn.py` и обёртка `run_dscn_experiments.sh`. Подбор архитектуры (1 × 700 … 7 × 100, варианты constraint), основные прогоны с ограничением 20000/5000/60000 на 3 сидах и сравнение с эталонными запусками SCN на той же машине (`scnref_*`). Написаны `DSCN_IMPLEMENTATION.md` (детали реализации и отличия от статьи) и `DSCN_RESULTS.md` (результаты и выводы), README дополнен.

- `cicids_prep/dscn_core.py` — новый: ядро DeepSCN
- `cicids_prep/dscn_selfcheck.py` — новый: самопроверки
- `cicids_prep/13_dscn_experiments.py` — новый: эксперименты
- `cicids_prep/14_summarize_dscn.py` — новый: сводки и график `dscn_vs_scn.png`
- `cicids_prep/run_dscn_experiments.sh` — новый: обёртка запусков
- `cicids_prep/DSCN_IMPLEMENTATION.md` — новый
- `cicids_prep/DSCN_RESULTS.md` — новый
- `cicids_prep/README.md` — строка о новых скриптах

## 2026-12-03

Реализована SCN и эксперименты на CICIDS2017: ядро `scn_core.py` (пошаговая генерация узлов с масштабом λ, два решателя), самопроверка `scn_selfcheck.py`, общий провайдер данных `exp_data.py` (предобработка: медианы train, `slog`, min-max, float32), эксперименты `11_scn_experiments.py` (протоколы A/C, ограничения на класс, подбор T и набора λ), сводка `12_summarize_scn.py` и обёртка `run_scn_experiments.sh`. Проанализирована зависимость SCN от ограничения на класс, конфигурация подобрана на val при cap 20000. Написаны `SCN_IMPLEMENTATION.md` и `SCN_CAP_ANALYSIS.md`. В репозиторий добавлена эталонная реализация SCN авторов (`SCN_release_v1_p/`) для сверки. Обновлена аннотация ВКР.

- `cicids_prep/scn_core.py` — новый: ядро SCN
- `cicids_prep/scn_selfcheck.py` — новый: самопроверки
- `cicids_prep/exp_data.py` — новый: `DataProvider` (общая предобработка)
- `cicids_prep/11_scn_experiments.py` — новый: эксперименты
- `cicids_prep/12_summarize_scn.py` — новый: сводки и график
- `cicids_prep/run_scn_experiments.sh` — новый: обёртка запусков
- `cicids_prep/SCN_IMPLEMENTATION.md` — новый
- `cicids_prep/SCN_CAP_ANALYSIS.md` — новый: анализ ограничения на класс
- `cicids_prep/README.md` — строка о новых скриптах
- `requirements.txt` — `scipy`, `matplotlib`
- `SCN_release_v1_p/` — эталонная реализация SCN авторов (MATLAB-порт на Python + демо)
- `Аннотация_Постоногов_3373.docx` — обновление аннотации

## 2026-12-02

Обновлена аннотация ВКР.

- `Аннотация_Постоногов_3373.docx`

## 2026-11-24

Добавлены эксперименты с признаком `Destination Port` (`09_port_experiments.py`): «без порта / с портом / порты как категории» на наборах с дедупликацией и без, при cap 0 и 20000, с RF как пробной моделью. Сводка по всем комбинациям — `10_summarize_ports.py`, обёртка `run_port_experiments.sh`. Вывод: без порта стабильнее (с портом quality падает на временном разбиении), основной набор оставлен без порта. Написан `PORT_EXPERIMENTS.md`, обновлены `DATA_PREPARATION.md` и `PRE_TRAINING_CHECKS.md`.

- `cicids_prep/09_port_experiments.py` — новый
- `cicids_prep/10_summarize_ports.py` — новый
- `cicids_prep/run_port_experiments.sh` — новый
- `cicids_prep/README.md` — строка о новых скриптах
- `cicids_prep/data/processed/PORT_EXPERIMENTS.md` — новый
- `cicids_prep/data/processed/DATA_PREPARATION.md` — обновление
- `cicids_prep/data/processed/PRE_TRAINING_CHECKS.md` — обновление

## 2026-11-12

Добавлены проверки перед обучением и дедупликация по модели: контроль перекрытий потоков между блоками и по минутам (`06_check_overlaps.py`), проверка окон Bot/SSH-Patator (`07_bot_ssh_windows.py`), базовый прогон RF по 3 сидам как проба разбиений (`08_rf_seeds.py`). Введён основной набор `data/processed-dedup-on` (`--dedup-on model`): в `03_make_splits.py` и `04_make_arrays.py` добавлена дедупликация «по модели» (точные дубликаты признаков между блоками в сторону атак), общие утилиты вынесены в `prep_common.py`. Написан `PRE_TRAINING_CHECKS.md`, обновлены `DATA_PREPARATION.md` и README.

- `cicids_prep/06_check_overlaps.py` — новый
- `cicids_prep/07_bot_ssh_windows.py` — новый
- `cicids_prep/08_rf_seeds.py` — новый: базовый RF по сидам
- `cicids_prep/03_make_splits.py` — дедупликация по модели
- `cicids_prep/04_make_arrays.py` — дедупликация по модели
- `cicids_prep/prep_common.py` — новый: общие утилиты
- `cicids_prep/run_all.sh` — новые шаги
- `cicids_prep/data/processed/PRE_TRAINING_CHECKS.md` — новый
- `cicids_prep/data/processed/DATA_PREPARATION.md` — обновление
- `cicids_prep/README.md` — обновление

## 2026-11-05

Первый коммит: пайплайн подготовки CICIDS2017. Очистка и профилирование (`01_clean.py`, `02_profile.py`), стратифицированные random- и time-разбиения с защитой от утечки блоков (`03_make_splits.py`), сборка матриц признаков (`04_make_arrays.py`), санитарный прогон RF (`05_sanity_rf.py`), обёртка `run_all.sh` и документ `DATA_PREPARATION.md`.

- `cicids_prep/01_clean.py` — новый
- `cicids_prep/02_profile.py` — новый
- `cicids_prep/03_make_splits.py` — новый
- `cicids_prep/04_make_arrays.py` — новый
- `cicids_prep/05_sanity_rf.py` — новый
- `cicids_prep/run_all.sh` — новый
- `cicids_prep/data/processed/DATA_PREPARATION.md` — новый
- `cicids_prep/README.md` — новый
- `requirements.txt` — новый
- `.gitignore` — новый
