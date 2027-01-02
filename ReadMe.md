# 🛵 DoorDash Delivery Time Prediction

Predicts how many minutes a food delivery will take, using order, route, rider and weather details known **before** the delivery starts. The final model is a tuned XGBoost regressor, served through a Streamlit app.

## Results

Final XGBoost model on the 20% hold-out test set (10,000 orders):

| Metric | Score |
|---|---|
| MAE | 2.32 min |
| RMSE | 2.97 min |
| R² | 0.993 |

> **Note:** the dataset is synthetic, which likely explains part of these very high scores. Expect lower performance on real deliveries.

## Dataset

[Food Delivery Time Prediction Dataset (Kaggle)](https://www.kaggle.com/datasets/dharmendrapandit12/food-delivery-time-prediction-dataset): 50,000 orders and 24 columns. The target is `Time_taken_min`.

`Average_Speed_kmph` is dropped because it is only known after a trip ends, so using it would leak the answer into the model.

## Approach

1. **EDA:** delivery time by vehicle, weather, weekend, festival, hour and cuisine.
2. **Encoding:** one-hot and ordinal encoding of categorical columns.
3. **Feature engineering:** `Is_Peak_Hour` (12–14 and 19–21 h) and `Distance_x_Traffic`.
4. **Model comparison:** Linear Regression, Random Forest and XGBoost.
5. **Tuning:** Optuna, 30 trials each for Random Forest and XGBoost, with 3-fold cross-validation.

| Tuned model | CV MAE | Test MAE |
|---|---|---|
| **XGBoost** | **2.40** | **2.32** |
| Random Forest | 3.07 | 2.88 |

By permutation importance, `Distance_x_Traffic` and `Road_Distance_km` matter most, followed by bicycle use, preparation time and bike use.

## Project structure

```
├── app.py                               # Streamlit app
├── artifacts/
│   └── model_data.joblib                # Model, encoder and feature list
├── data/
│   ├── Food_Delivery_Time_Prediction.csv  # Dataset for the final model
│   ├── deliveries_train.csv             # Earlier exploration
│   └── deliveries_test.csv              # Earlier exploration
├── Data_Preprocessing_m.ipynb           # Final pipeline: EDA to saved model
├── data_preprocessing.ipynb             # Earlier exploration
└── requirements.txt
```

## Getting started

Python 3.13 is recommended (used for the notebooks).

```bash
git clone https://github.com/rupeshkumarp/DoorDash-Delivery-Time-Prediction.git
cd DoorDash-Delivery-Time-Prediction

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`. Enter the order details and click **Predict delivery time**.

To retrain the model, run `Data_Preprocessing_m.ipynb` from top to bottom.

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, Optuna, Matplotlib, Seaborn, Streamlit

## Author

**Rupesh Kumar P** ([@rupeshkumarp](https://github.com/rupeshkumarp))
