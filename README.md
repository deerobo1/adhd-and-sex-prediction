**Predicting ADHD and sex from brain connectivity (WiDS Datathon 2025).** Install with `pip install -r requirements.txt` (Python 3.11).
Data: on Kaggle, attach the `widsdatathon2025` competition; locally, put the Kaggle files in `./data`, or write their folder path in `data_path.txt`.
Run: `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 run_all.ipynb` (or Kernel → Restart & Run All).
Seed: `SEED = 2025` in `src/config.py`, used for the holdout split, CV folds, models and resampling; held-out IDs are in `outputs/holdout_ids.csv`.
Outputs: everything is written to `outputs/` (`submission.csv`, `table1.csv`, `table2.csv`, `figures/`, `run_log.txt`).
Report and slides: `docs/ADHD_sex_prediction_report.pdf` and `docs/ADHD_sex_prediction_slides.pdf`.
