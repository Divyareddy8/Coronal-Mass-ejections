# CME Earth-impact and arrival research pipeline — experimental scaffold

This is an **executable research starter**, not a validated or operational space-weather forecast system. It includes a corrected CDAW parser, chronological running-difference builder, NASA DONKI downloader, conservative event/arrival matching, physical propagation baselines, and leakage-aware impact + arrival ML training. The user's original image-model code is preserved under `legacy/` for comparison; **it has not been retrained or validated here**.

## Install
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q
```

## Quick start
```bash
python -m cme.cli catalog 'data/cme_catalog.csv' events.csv
python -m cme.cli images 'data/all_images' 'data/differences'
export NASA_API_KEY='YOUR_KEY'
python -m cme.cli donki 2020-01-01 2020-01-30 CME data/donki
python -m cme.cli donki 2020-01-01 2020-01-30 IPS data/donki
```

DONKI JSON must be curated into `arrivals.csv` with `arrival_time` in UTC and `source_event_id` corresponding to `events.csv`'s `event_id`. **DONKI IDs and CDAW IDs are not interchangeable**; build a reviewed crosswalk first. Do not interpret mere temporal coincidence as proof of CME association. `match` will flag candidate arrivals as `needs_review` unless a source event ID is explicitly provided. Supply a separately verified list of non-impacting `event_id` values before impact training.

```bash
python -m cme.cli match events.csv arrivals.csv matched.csv --verified-negatives negatives.csv
python -m cme.cli train matched.csv models.joblib --train-end 2018-01-01 --val-end 2021-01-01
python -m cme.cli predict models.joblib events.csv predictions.csv
```

`matched.csv` must contain verified `impact` labels and `transit_hours`; training refuses datasets without two classes and a separate validation set. **Do not train on all CDAW rows with missing arrivals marked as non-impact.** Keep only inputs observable at forecast issuance time. The CDAW catalog is retrospectively measured, so a proper operational forecast must use contemporaneous or appropriately truncated features.

## Scientific caveats
- LASCO halo morphology is **not** Earth impact. Halo can be backside; non-halo events may hit Earth.
- A catalog of CMEs cannot alone train a CME-vs-no-CME detector. Independently annotated quiet frames are required.
- Current image module makes difference images, not image detection labels or a trained detection model. Add event-wise annotated binary classification, then temporal localization before claiming Stage 1 completion.
- The event-to-arrival association requires human review or reliable expert-linked event records. Non-arrival needs explicit coverage/negative confirmation.
- NASA OMNI is near-Earth observational data. Solar wind observed **after CME launch** is future leakage if used for initial Sun-to-Earth forecasts. Use pre-launch OMNI only as historical context, and later OMNI to verify arrivals.
- Plane-of-sky speeds have projection bias. A 3D deprojected radial speed and propagation direction from multi-view imagery or reviewed CME analysis is preferred.
- DBM uses an assumed ambient solar wind speed and drag parameter. Calibrate on training years only.
- Arrival regressor only runs with >=15 verified training arrivals; otherwise output is a DBM baseline.
- The calibrated probabilities require substantial independent validation. Isotonic calibration may overfit small sets.
- A research publication should add confidence intervals (conformal/quantile), storm/CME interaction handling, temporal grouped CV, confidence intervals for scores, ablations, missingness analysis, and external validation.
- Do not use post-event catalog corrections or retrospective WSA-Enlil predictions as if they were available at launch.

## Suggested research evaluation
Stage 1: event-level precision, recall, PR-AUC, false alarms/day, detection delay, grouped temporal holdout.
Stage 2: ROC-AUC, PR-AUC, Brier score, calibration curve, probability thresholds, POD, FAR, CSI.
Stage 3: arrival MAE, RMSE, signed bias, 50/90% interval coverage, comparison to constant-speed and drag-based models.

Sources: https://omniweb.gsfc.nasa.gov/html/ow_data.html ; https://api.nasa.gov/ ; https://ccmc.gsfc.nasa.gov/scoreboards/cme/earth/
