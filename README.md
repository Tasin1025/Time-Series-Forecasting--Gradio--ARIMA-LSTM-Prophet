# Time-Series Forecasting for Stock Prices

## 📈 Project Overview

This project demonstrates end-to-end time-series forecasting for stock prices using a synthetic dataset. It implements and compares three different modeling approaches: ARIMA (statistical), Prophet (machine learning), and LSTM (deep learning). The project includes data preprocessing, model training, performance evaluation using rolling window validation, and deployment via a Gradio web interface.

**Key Features:**
- Multiple forecasting models with performance comparison
- Interactive web app for real-time predictions
- Rolling window evaluation for robust accuracy assessment
- Deployed on Hugging Face Spaces for easy access

## 📊 Dataset

**Source:** stock market data (Google Drive link in notebook)  
**Time Period:** February 7, 2023 - May 5, 2023 (approximately 3 months)  
**Features:**
- Date
- Open, High, Low, Close, Adj Close prices
- Volume

**Preprocessing:**
- Focused on 'Adj Close' prices for forecasting
- Handled date parsing and missing values
- Stationarity checks using ADF test
- Train-test split (80% training, 20% testing)

## 🤖 Models Implemented

### 1. ARIMA (Auto-Regressive Integrated Moving Average)
- **Type:** Traditional statistical model
- **Parameters:** Order (1,1,1) - p=1 (AR), d=1 (differencing), q=1 (MA)
- **Advantages:** Interpretable, good for short-term forecasts
- **Limitations:** Assumes stationarity, manual parameter tuning

### 2. Prophet
- **Type:** Machine learning model by Meta (Facebook)
- **Features:** Automatic seasonality detection, holiday effects, trend modeling
- **Advantages:** Robust to missing data, handles multiple seasonalities
- **Use Case:** Ideal for business forecasting with clear patterns

### 3. LSTM (Long Short-Term Memory)
- **Type:** Deep learning recurrent neural network
- **Architecture:** 256 units, dropout 0.3, dense output
- **Training:** 100 epochs, lookback window of 7 days
- **Advantages:** Captures long-term dependencies
- **Limitations:** Requires more data, computationally intensive

## 📏 Performance Comparison

### Metrics Used
- **RMSE (Root Mean Square Error):** Measures absolute prediction error
- **MAPE (Mean Absolute Percentage Error):** Measures relative prediction accuracy

### Results Table

| Model   | RMSE ↓      | MAPE ↓      | Best For |
|---------|-------------|-------------|-----------|
| ARIMA   | 149.60      | 0.426       | Percentage accuracy |
| **Prophet** | **93.24**  | 0.507       | Overall performance |
| LSTM    | 42.17       | 0.113       | Complex patterns (short-term accuracy) |

### Analysis
- **Prophet** achieves the lowest RMSE, making it best for minimizing absolute errors
- **ARIMA** has the best MAPE, suitable when percentage accuracy is critical
- **LSTM** shows improved results, likely due to short-term pattern learning capability


## 🔄 Rolling Window Evaluation

Implemented walk-forward validation to assess model stability:  
- **Window Size:** Progressive training with expanding windows  
- **Horizon:** 5-day forecasts at each step  

### Rolling Window Statistics
| Model   | Rolling Window Avg RMSE ↓ |
|---------|----------------------------|
| ARIMA   | 13.6050                    |
| Prophet | 110.0227                   |
| LSTM    | 35.6298                    |

### Analysis
- **ARIMA** performs best in terms of rolling average RMSE, showing stable short-term forecasts
- **Prophet** maintains good consistency with moderate error fluctuation
- **LSTM** adapts well to recent data trends but may require more tuning for long sequences

**Purpose:** Simulates real-world forecasting where models are updated with new data.

## 🚀 Deployment

### Gradio Web App
- **File:** `app.py`
- **Features:** Input forecast days, view predictions with confidence intervals
- **Model Used:** ARIMA (pre-trained and saved as `arima_model.pkl`)

### Hugging Face Spaces
- **Space Name:** DataSynthis_ML_JobTask
- **Link:** [View on Hugging Face](https://huggingface.co/spaces/tasin1025/DataSynthis_ML_JobTask)
- **Deployment:** Automatic via Gradio integration

## 🛠️ Installation and Setup

### Prerequisites
- Python 3.8+
- Git

### Local Setup
1. Clone the repository:
   ```bash
   git clone https://github.com/Tasin1025/Time-Series-Forecasting--ARIMA-LSTM-Prophet--Gradio
   cd Time-Series-Forecasting--ARIMA-LSTM-Prophet--Gradio
   ```

2. Create virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate  # Windows
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Run the notebook for analysis:
   ```bash
   jupyter notebook DataSynthis_Stock_Market_Time_Series.ipynb
   ```

5. Launch the web app:
   ```bash
   python app.py
   ```

## 📁 Project Structure

```
├── DataSynthis_Stock_Market_Time_Series_by_Tasin  # Main analysis notebook
├── app.py                                         # Gradio web app
├── arima_model.pkl                                # Trained Prophet model
├── requirements.txt                               # Python dependencies
├── README.md                                      # This file
└── venv/                                          # Virtual environment (created)
```

## 📈 Results and Visualizations

### Key Plots in Notebook
- ACF/PACF plots for autocorrelation analysis
- Moving averages (9, 21, 55, 200 days)
- Exponential moving averages
- Bollinger Bands
- ARIMA residuals analysis
- Prophet forecast plots with components
- LSTM training loss curves
- Performance comparison bar charts

### Sample Forecast Output
The Gradio app returns a table with:
- Date
- Predicted Price (yhat)
- Lower Bound (yhat_lower)
- Upper Bound (yhat_upper)

## 🔮 Future Improvements

- **Hyperparameter Tuning:** Grid search for ARIMA and LSTM parameters
- **Ensemble Methods:** Combine predictions from multiple models
- **Real Data Integration:** Test with live stock APIs
- **Additional Metrics:** Include MAE, R², directional accuracy
- **Model Updates:** Implement online learning for continuous retraining
- **UI Enhancements:** Add historical data visualization in the app

## 📚 References

- [Prophet Documentation](https://facebook.github.io/prophet/)
- [Statsmodels ARIMA](https://www.statsmodels.org/stable/generated/statsmodels.tsa.arima.model.ARIMA.html)
- [TensorFlow/Keras LSTM](https://www.tensorflow.org/api_docs/python/tf/keras/layers/LSTM)
- [Gradio Documentation](https://gradio.app/docs/)

## 🤝 Contributing

Feel free to open issues or submit pull requests for improvements!

## 📄 License

This project is for educational purposes. Please check data licensing for commercial use.
