# futurevalue

This repository contains data and analysis code to explore and model baseball player seasonal performance (2015-2025 window). Below is a summary of what I did, what each file contains, how to run the main pieces, and recommended next steps.

## What I changed / added

- `dob_scrape.py` — A small, robust script to fetch player birthdates. It uses the MLB Stats API (authoritative, keyed by `player_id`) to avoid fragile web-scraping and Cloudflare blocks. The script accepts `--csv`, `--limit` and `--output` flags and writes a CSV mapping `player_id` / `player_name` to `date_of_birth`.

- `player_birthdays.csv` — The output produced by `dob_scrape.py` after running it against your players list. Contains ~1548 unique player rows with `player_id`, `player_name`, and `date_of_birth`.

- `explore.ipynb` — The Jupyter notebook used for analysis. I added multiple cells to the notebook:
	- Cell: load data (`15-25playerseasons.csv`, `15-25statcast.csv`) and `player_birthdays.csv`.
	- Cell: robustly compute `age` for every season row by merging `player_birthdays.csv` into `15-25playerseasons.csv` and computing `age = year - birth_year` with dtype safeguards and reporting of matches/missing rows.
	- Cell: feature engineering & clustering — normalization, age buckets, year-over-year diffs, trajectory alignment by career-year, extraction of trajectory features (slope, mean, std, last-first, mean yoy), and clustering (KMeans, Hierarchical/Ward, DBSCAN). PCA visualization and average-cluster trajectories are included.
	- Cell: modeling & visuals — a defensive baseline modeling cell which:
		- selects a target automatically from common metrics (e.g., `war`, `fwar`, `batter_run_value_per_100`, `woba`, `xwoba`),
		- builds LinearRegression (on scaled numeric features) and RandomForest (on full features) baselines,
		- evaluates RMSE/MAE/R2, plots predicted vs actual, residuals histogram, and RandomForest feature importances,
		- computes cluster-level performance if cluster labels are available,
		- extracts player peak years and saves `model_test_predictions.csv` and `player_peak_years.csv`.

## Why these changes

- The original web-scraping approach for DOBs (Baseball-Reference) was blocked by Cloudflare and returned empty results. The MLB Stats API provides a stable, reliable source keyed by `player_id`.
- The notebook edits ensure merges are robust to dtype mismatches and provide reproducible feature engineering and basic modeling that you can extend.

## Files in the repo (important ones)

- `15-25playerseasons.csv` — per-season player rows used for analysis.
- `15-25statcast.csv` — statcast dataset used in the notebook (optional).
- `player_birthdays.csv` — produced DOB mapping (see above).
- `dob_scrape.py` — DOB extraction script (MLB API). Run this if you want to refresh or regenerate `player_birthdays.csv`.
- `explore.ipynb` — Jupyter notebook with the analysis cells described above.

## How to reproduce the main steps

1) Create a Python environment and install dependencies. Example (recommended):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install pandas numpy requests beautifulsoup4 scikit-learn matplotlib seaborn scipy
# Optional: for DTW-based clustering or SHAP/XGBoost add tslearn xgboost shap
```

2) Fetch DOBs (if you need to re-run):

```bash
# from project root
python3 dob_scrape.py --csv 15-25playerseasons.csv --output player_birthdays.csv
```

3) Open the notebook and run the cells interactively (recommended):

```bash
jupyter lab explore.ipynb
```

Run the cells in order. Key outputs the modeling cell writes to disk:

- `model_test_predictions.csv` — test-set rows with model predictions appended.
- `player_peak_years.csv` — per-player peak year and peak value for the chosen target.

## Notes on modeling & results

- I implemented a fast baseline pipeline (Linear Regression + RandomForest). When I ran the modeling cell on your data I observed strong predictive performance for the chosen target (`batter_run_value_per_100`):
	- LinearRegression RMSE ≈ 0.2481, R2 ≈ 0.9421
	- RandomForest RMSE ≈ 0.2635, R2 ≈ 0.9347

- A few important caveats:
	- Many rows were dropped because a set of "required" numeric features were missing (the current code drops rows missing those numeric features). I dropped 4,304 rows in the run; consider using imputation instead of dropna to avoid sample bias.
	- RandomForest feature importances showed `woba` dominating — expected since wOBA is a very predictive summary stat for run value. Consider permutation importance or SHAP for better interpretability.

## Suggested next steps (I can implement any of these)

1. Replace dropna with median imputation (keep more rows) and re-run modeling.
2. Add richer cluster visualizations to the notebook:
	 - silhouette plots, dendrogram, cluster feature heatmaps, per-cluster top-N player trajectory plots, PCA/t-SNE interactive scatter.
3. Add SHAP or permutation importance to improve interpretability.
4. Implement time-aware forecasting (train on years <= T, test on T+1) with a rolling evaluation.
5. Add DTW-based clustering (requires `tslearn` or `dtaidistance`) to cluster trajectories by shape rather than linear features.

## Where I saved outputs

- `player_birthdays.csv` — repo root (generated by `dob_scrape.py`).
- `model_test_predictions.csv` and `player_peak_years.csv` — repo root (generated by the modeling cell in the notebook).
- Plots are shown inline in the notebook; if you want, I can save them to `/plots` and commit them.

## Troubleshooting

- If the modeling cell raises an error about missing columns, run the earlier cells that compute `age`, `ops`, and run the feature-engineering cell to populate the expected columns.
- If you see Cloudflare HTML or 403s while scraping Baseball-Reference, don't attempt repeated scraping — use the MLB Stats API (what `dob_scrape.py` does).

If you'd like, I can now:
- save the inline plots as PNGs in a `plots/` folder and add them to the repo, or
- add silhouette/dendrogram/heatmap cells into `explore.ipynb`, or
- change the notebook modelling step to use median imputation and re-run it to produce updated metrics.

Tell me which of these you'd like next and I'll implement it and update the README with the additional artifacts and instructions.

## Demo: fake-player projection (similarity + model)

I added a demo cell in `explore.ipynb` that shows how to project a young (or hypothetical) player's future statlines using two complementary approaches:

- Similarity-based projection: finds the top-K nearest historical players by trajectory features (slope, mean, std, last-first, mean year-over-year), then averages their per-career-year statlines to produce mean ± std projected statlines for a specified number of future career years. This produces intuitive, data-driven statlines (ops, wOBA, slg, ba, xwOBA, xBA, exit/skill metrics) when those columns are present in `15-25playerseasons.csv`.

- Iterative model-based projection: uses the saved next-season RandomForest (`models/rf_nextseason.joblib`) to predict the chosen target (for example `batter_run_value_per_100`) year-by-year. The demo simulates forward by incrementing `age` and `career_year` each step and optionally nudges offensive rate stats (OPS/wOBA) using the similarity projection.

What the demo cell outputs (when you run it):
- The fake player's input statline (you can replace the hard-coded sample with your own values).
- Top similar players (player_id → player_name) used to build similarity projections.
- Similarity-based trajectory (mean ± std) for the next N career years (default 6 in the demo).
- Similarity-based projected statlines (per-stat mean and std for each future year) for the stats present in your dataset.
- Iterative model-based target predictions (per-year) using the saved RandomForest.

Where to run it
1. Make sure you have run the improved-modeling cell in the notebook to create `models/rf_nextseason.joblib` and `models/trajectory_artifacts.joblib` (or load those files if they already exist).
2. Run the demo cell (right after the improved-modeling cell). It will display the combined outputs inline and optionally can save CSVs if you uncomment the save lines.

Next steps you might want me to implement
- Train per-stat next-season models (one RandomForest per stat) so the iterative simulation can output model-based projections for `ops`, `woba`, `slg`, etc., not just the single target value.
- Add a lightweight CLI `predict_career.py` that accepts a player_id or JSON statline and writes a CSV + plot comparing similarity vs model projections.
- Improve the per-year simulation (plate-appearance scaling, regression-to-mean, uncertainty sampling) and add plots with confidence bands.

If you want any of those, tell me which and I'll implement it and update this README with usage examples and saved artifact locations.

# futurevalue
