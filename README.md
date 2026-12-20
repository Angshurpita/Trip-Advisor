# Anomaly Detection in TripAdvisor Review Data (Isolation Forest)

Unsupervised anomaly detection on TripAdvisor user attraction ratings (`tripadvisor_reviews.csv`) using **Isolation Forest** (`scikit-learn`), with `StandardScaler` preprocessing, contamination tuning, anomaly profiling, and 2D/3D PCA visualizations.

## Dataset
- `tripadvisor_reviews.csv` (`980` users × `5` columns, `0` missing values):
  - `user_id`
  - `avg_museum_rating`
  - `avg_park_rating`
  - `avg_restaurant_rating`
  - `avg_nightlife_rating`

## Key Findings (`contamination=0.05`)
- **Flagged Anomalies**: `49` users (`5.00%`) vs `931` normal users (`95.00%`).
- **Normal vs. Anomaly Mean Ratings**:
  - Normal: Museum `1.867`, Park `2.340`, Restaurant `2.008`, Nightlife `1.497`
  - Anomaly: Museum `2.384`, Park `2.602`, Restaurant `2.120`, Nightlife `2.203`
- **PCA Variance Explained**: `57.74%` (2D) and `81.69%` (3D).

## Quickstart
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook tripadvisor_anomaly_detection.ipynb
```
