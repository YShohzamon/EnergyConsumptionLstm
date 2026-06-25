# ⚡ Energy Consumption Forecasting with LSTM

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0-red?logo=pytorch)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)
![MAE](https://img.shields.io/badge/Test%20MAE-156.81%20MW-orange)

Hourly electricity consumption forecasting using a **Stacked LSTM** neural network built with PyTorch. The model predicts the next hour's energy consumption based on the previous 24 hours of data, trained on 14 years of real AEP (American Electric Power) data.

---

## 📊 Results

| Split      | MAE (MW) | RMSE (MW) |
|------------|----------|-----------|
| Train      | 174.42   | 231.91    |
| Validation | 154.28   | 204.30    |
| **Test**   | **156.81** | **203.71** |

> Average energy consumption: ~16,000 MW → Test MAE represents **~1% error rate**

---

## 📈 Visualizations

### Full Time Series (2004–2018)
![Full Series](plots/01_full_series.png)

### Seasonal Decomposition
![Seasonal](plots/02_seasonal_decompose.png)

### Hourly Average Pattern
![Hourly Pattern](plots/03_hourly_pattern.png)

### Training vs Validation Loss
![Loss Curve](plots/04_loss_curve.png)

### Test: Actual vs Predicted (500 hours)
![Test Prediction](plots/05_test_prediction.png)

### Full Prediction (Train / Val / Test)
![Full Prediction](plots/06_full_prediction.png)

### Scatter: Actual vs Predicted
![Scatter](plots/07_scatter.png)

---

## 🏗️ Project Structure

```
EnergyConsumptionLstm/
├── data/                  # Raw dataset (not tracked)
│   └── AEP_hourly.csv
├── notebooks/
│   └── LSTM.ipynb         # Main notebook
├── models/                # Saved model (not tracked)
│   └── lstm_model.pth
├── plots/                 # All visualizations
│   ├── 01_full_series.png
│   ├── 02_seasonal_decompose.png
│   ├── 03_hourly_pattern.png
│   ├── 04_loss_curve.png
│   ├── 05_test_prediction.png
│   ├── 06_full_prediction.png
│   └── 07_scatter.png
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🔧 Model Architecture

```
LSTMModel(
  (lstm): LSTM(input_size=1, hidden_size=64,
               num_layers=2, batch_first=True, dropout=0.2)
  (fc):   Linear(in_features=64, out_features=1)
)
Total parameters: 66,177
```

**Key design choices:**
- **Stacked LSTM (2 layers)** — captures both short-term and long-term temporal dependencies
- **Dropout (0.2)** — prevents overfitting between LSTM layers
- **Window size = 24** — last 24 hours as input to predict the next 1 hour
- **Batch size = 64** — memory-efficient mini-batch training

---

## 🔄 Pipeline

```
Raw Data (AEP_hourly.csv)
        ↓
   EDA + Seasonal Decomposition
        ↓
   MinMaxScaler (0, 1)
        ↓
   Sliding Window Sequences (window=24)
        ↓
   Train / Val / Test Split (70 / 15 / 15)
        ↓
   Stacked LSTM (PyTorch)
        ↓
   Adam Optimizer + MSE Loss
        ↓
   Inverse Transform → MAE / RMSE
```

---

## ⚙️ Hyperparameters

| Parameter    | Value  |
|--------------|--------|
| Window size  | 24     |
| Hidden size  | 64     |
| Num layers   | 2      |
| Dropout      | 0.2    |
| Batch size   | 64     |
| Epochs       | 50     |
| Optimizer    | Adam   |
| Learning rate| 0.001  |
| Loss         | MSELoss|

---

## 📦 Installation

```bash
git clone https://github.com/YShohzamon/EnergyConsumptionLstm.git
cd EnergyConsumptionLstm
pip install -r requirements.txt
```

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption) and place `AEP_hourly.csv` inside the `data/` folder.

Then open and run:
```bash
jupyter notebook notebooks/LSTM.ipynb
```

---

## 📂 Dataset

**Source:** [Hourly Energy Consumption — Kaggle](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption)  
**Provider:** AEP (American Electric Power)  
**Period:** 2004 – 2018  
**Size:** ~145,000 rows  
**Features:** Datetime, AEP_MW (megawatts)

---

## 🧠 Key Learnings

- LSTM effectively captures **daily and seasonal patterns** in energy consumption
- **Mini-batch training** (DataLoader) is essential for large time series datasets
- **Train/Val/Test split** must preserve temporal order — no shuffling
- Validation loss closely tracking train loss confirms **no overfitting**
- `inverse_transform` is required to interpret metrics in real-world units (MW)

---

## 👤 Author

**Shohzamon** — [GitHub](https://github.com/YShohzamon)
