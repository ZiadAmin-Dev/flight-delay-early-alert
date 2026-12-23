# Deployment Guide (documented, not executed)

The project ships a working local app. Nothing here has been run by the project's automation, and no
credentials are stored in the repository.

## 1. Local launch (supported path)
```bash
pip install -r requirements-app.txt
python -m streamlit run app/streamlit_app.py
```
The app needs `models/flight_delay_pipeline.joblib` and `models/metadata.json` only; it never reads
the dataset.

## 2. Streamlit Community Cloud (team action)
1. Push the repository to GitHub (the raw 592 MB CSV stays out of git; `.gitignore` handles it).
2. Sign in at https://share.streamlit.io with the GitHub account that owns the repository.
3. **New app** -> pick the repository and branch -> set *Main file path* to `app/streamlit_app.py`.
4. Advanced settings -> Python version 3.10 or newer -> **Deploy**.
5. Streamlit installs `requirements-app.txt` (rename it to `requirements.txt` in the deployment
   branch, or point the app at it) and starts the app.

What the team must do themselves: the GitHub repository, the Streamlit account, the app URL, and any
private-repository permissions. Do not put secrets in the repository; the app needs none.

## 3. What to check after deploying
- The first screen shows a typical flight with a score (no exception banner).
- `?year=2026` shows the extrapolation warning.
- Entering the same airport as origin and destination shows the friendly error.
- The Technical details expander lists all 13 per-feature SHAP values.

## 4. Known deployment limits
- The artifact is 2.25 MB and loads in about a second; no GPU or extra system packages are needed.
- `shap` is imported only for the explanation plot helpers; if the import fails the app still shows
  the score (the explanation block is wrapped in `try/except`).
- The model knows 2015 only. A production deployment needs retraining on recent data, and the app
  should show the training window (it does).
