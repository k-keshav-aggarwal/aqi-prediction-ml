# Air Quality Index (AQI) Prediction Using Machine Learning

Supervised machine learning regression mini-project predicting the **Air Quality Index (AQI)** from historical pollutant concentrations (`PM2.5`, `PM10`, `NO₂`, `SO₂`, `CO`, `O₃`).

## Team

- Harshine Singh (`1024030232`)
- Keshav Aggarwal (`1024030234`)
- Simerose Kaur (`1024030248`)
- Harleen Kaur (`1024030249`)

*Thapar Institute of Engineering & Technology — February 2026*

## Pipeline

1. Dataset loading & column validation (`10,000` samples: `8,000` train / `2,000` test)
2. Negative-value clipping and column-wise mean imputation
3. `80/20` train-test split + `StandardScaler` (fit on training data only)
4. Model training: **Linear Regression** baseline vs. **Random Forest Regressor** (`n_estimators=150`, `max_depth=15`, `min_samples_split=5`, `random_state=42`)
5. Evaluation using RMSE, `R²`, and 5-fold cross-validation + residual/actual-vs-predicted plots
6. Saving trained model and scaler artifacts with `joblib`

## Results (from Mini-Project Report)

| Model | Test RMSE | Test `R²` | 5-Fold CV `R²` |
| :--- | :---: | :---: | :---: |
| Linear Regression (Baseline) | `14.85` | `0.6949` | — |
| Random Forest Regressor | `15.26` | `0.6781` | `0.6594 ± 0.0085` |

## Repository Structure

```text
aqi-prediction-ml/
├── data/
│   └── air_quality_data.csv
├── docs/
│   ├── report.pdf
│   └── presentation.pptx
├── notebooks/
│   ├── aqi_prediction.ipynb
│   └── aqi_prediction_mst.ipynb
├── scripts/
│   └── aqi_prediction_script.py   # Colab export (uses google.colab.files)
└── README.md
```

## Run

- **Google Colab / Jupyter:** Open `notebooks/aqi_prediction.ipynb`, install dependencies (`numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`), and run all cells.
- **Note:** `scripts/aqi_prediction_script.py` uses `google.colab.files.upload()` and expects Colab unless adapted to read `data/air_quality_data.csv` directly.
