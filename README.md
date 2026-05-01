# Crop Yield Prediction

A machine learning project that predicts the most suitable crop based on soil nutrients and environmental conditions.

## Project Description

This project builds an end-to-end crop recommendation pipeline using supervised machine learning.
It includes:
- Data analysis and preprocessing
- Model training and evaluation
- Hyperparameter tuning
- Model serialization for reuse
- Deployment through both a Streamlit web app and a Flask REST API

The model uses features such as Nitrogen (N), Phosphorus (P), Potassium (K), temperature, humidity, pH, and rainfall to predict a crop label.

## Recommended Clean Folder Structure

Use this layout for a clean and scalable project organization:

```text
crop-yield-prediction/
|-- data/
|   |-- raw/
|   |   |-- Crop_recommendation.csv
|   |-- processed/
|       |-- X_train.csv
|       |-- X_test.csv
|       |-- y_train.csv
|       |-- y_test.csv
|
|-- notebooks/
|   |-- 01_eda.ipynb
|   |-- 02_model_experiments.ipynb
|
|-- src/
|   |-- preprocessing/
|   |   |-- preprocess.py
|   |-- training/
|   |   |-- train.py
|   |   |-- tune.py
|   |-- inference/
|   |   |-- predict.py
|   |-- utils/
|       |-- io_helpers.py
|
|-- models/
|   |-- crop_yield_model.pkl
|   |-- trained_models.pkl
|   |-- tuned_random_forest_model.pkl
|
|-- reports/
|   |-- figures/
|   |   |-- crop_yield_visualizations.png
|   |   |-- model_comparison.png
|   |   |-- metrics_comparison.png
|   |   |-- feature_importance_comparison.png
|   |   |-- hyperparameter_tuning_results.png
|   |-- model_comparison_results.csv
|
|-- deployment/
|   |-- streamlit_app/
|   |   |-- app.py
|   |-- flask_api/
|       |-- flask_api.py
|       |-- test_api.py
|
|-- docs/
|   |-- STREAMLIT_APP_GUIDE.md
|   |-- FLASK_API_GUIDE.md
|   |-- MODEL_USAGE_GUIDE.txt
|
|-- requirements.txt
|-- README.md
```

## Current Pipeline Scripts (Existing)

- `crop_analysis.py`: dataset loading and exploratory inspection
- `data_preprocessing.py`: missing value handling, encoding, normalization, train-test split
- `visualizations.py`: EDA charts and correlation analysis
- `train_models.py`: baseline model training and evaluation
- `compare_models.py`: model metrics comparison
- `hyperparameter_tuning.py`: GridSearchCV tuning for Random Forest
- `save_load_model.py`: model package save/load workflow
- `app.py`: Streamlit deployment
- `flask_api.py`: Flask REST API deployment
- `test_api.py`: API endpoint tests

## Features

- End-to-end ML workflow from data to deployment
- Multiple model training and comparison
- Hyperparameter tuning with cross-validation
- Model persistence using pickle
- Interactive Streamlit application
- Flask API with:
  - health checks
  - model info endpoint
  - single prediction endpoint
  - batch prediction endpoint
  - input validation and error responses

## Tech Stack

- Language: Python 3.12
- Data Processing: pandas, numpy
- Machine Learning: scikit-learn
- Visualization: matplotlib, seaborn
- Web App: Streamlit
- API: Flask
- Serialization: pickle

## Dataset

- File: `Crop_recommendation.csv`
- Records: 2,200
- Features:
  - N
  - P
  - K
  - temperature
  - humidity
  - ph
  - rainfall
- Target:
  - crop label (22 classes)

## Setup and Installation

1. Clone the repository.
2. Create and activate a virtual environment.
3. Install dependencies.

```bash
pip install -r requirements.txt
```

## How To Run the Project

### Run Full Pipeline in One Command

```bash
python run_pipeline.py
```

Optional: keep running remaining steps even if one step fails.

```bash
python run_pipeline.py --continue-on-error
```

### 1. Data Analysis and Preprocessing

```bash
python crop_analysis.py
python data_preprocessing.py
python visualizations.py
```

### 2. Train and Tune Models

```bash
python train_models.py
python compare_models.py
python hyperparameter_tuning.py
python save_load_model.py
```

### 3. Run the Streamlit App

```bash
streamlit run app.py
```

Open in browser: http://localhost:8501

### 4. Run the Flask API

```bash
python flask_api.py
```

API base URL: http://localhost:5000

### 5. Test API Endpoints

Run tests in a separate terminal while Flask is running:

```bash
python test_api.py
```

## Example API Prediction Request

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"N":50,"P":40,"K":30,"temperature":25,"humidity":75,"ph":6.5,"rainfall":100}'
```

## Model Performance (Tuned Random Forest)

- Test R2: approximately 0.974
- Test RMSE: approximately 1.016
- Test MAE: approximately 0.358

## Deployment Notes

- Keep the trained model artifact available at runtime.
- Ensure feature order is preserved:
  - N, P, K, temperature, humidity, ph, rainfall
- Apply the saved scaler before model prediction.

## Future Improvements

- Add Docker support
- Add CI for linting and tests
- Add model monitoring and drift detection
- Add authentication for API endpoints

## License

This project is intended for educational and research purposes.
