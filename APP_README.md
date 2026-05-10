# Vehicle Inspection Prediction System

A Streamlit web application for predicting vehicle inspection outcomes using machine learning.

## Overview

This application uses a trained **Gradient Boosting Regressor** to predict vehicle inspection scores and determine pass/fail status based on multiple vehicle parameters including engine, brakes, tires, suspension, and electrical systems.

## Features

✅ **Real-time Predictions** - Input vehicle data and get instant inspection score predictions
✅ **Pass/Fail Classification** - Automatic determination of inspection outcome
✅ **Risk Assessment** - Categorize vehicles into Low/Moderate/High risk levels
✅ **Fault Prediction** - Identify likely fault categories (Engine, Brakes, Tires, Suspension, Electrical)
✅ **Analytics Dashboard** - Monitor model performance and prediction trends
✅ **Prediction History** - Track and visualize all predictions made during session

## Model Performance

| Metric | Value |
|--------|-------|
| Model Type | Gradient Boosting Regressor |
| Test R² Score | 0.9456 |
| Test RMSE | 7.99 points |
| Test MAE | 4.86 points |
| Features Used | 20 |
| Training Samples | 800 |

**Interpretation:** The model explains 94.56% of the variance in inspection scores with an average prediction error of ±4.86 points.

## Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

## Installation

1. Navigate to the project directory:
```bash
cd "c:\Users\Kay-PC\documents\Ds-python\project_2026"
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

## Running the App

1. From the project directory, run:
```bash
streamlit run vehicle_inspection_app.py
```

2. The app will open in your default browser at `http://localhost:8501`

## Usage

### 🔮 Predict Tab
- Fill in vehicle specifications using the form fields
- Click "Predict Inspection Score" button
- View the inspection score, pass/fail status, and risk level
- See detailed assessment and fault category prediction

### 📊 Analytics Tab
- View model performance metrics
- See feature importance rankings
- Track prediction history (appears after making predictions)
- Visualize score distribution and pass/fail ratios

### ℹ️ About Tab
- Learn about the application and model
- Understand score interpretation
- See business benefits and use cases

## Input Parameters

### Vehicle Information
- **Vehicle Type:** Car, SUV, Truck, or Van
- **Vehicle Age:** 0-30 years
- **Mileage:** 0-500,000 km

### Engine & Exhaust
- **Engine Noise Level:** Low, Medium, High
- **Oil Leak:** Yes/No
- **Exhaust Smoke:** None, White, Black

### Brakes & Tires
- **Brake Efficiency:** 0-100%
- **Brake Noise:** Yes/No
- **Tire Tread Depth:** 0-10 mm
- **Tire Condition:** Good, Worn, Bad

### Suspension & Electrical
- **Suspension Noise:** Yes/No
- **Shock Absorber Condition:** Good, Worn, Bad
- **Battery Voltage:** 10-14 V
- **Light Functionality:** Yes/No

## Score Interpretation

- **85-100:** ✅ PASS - Low Risk
  - Vehicle meets all standards
  - Minimal maintenance needed

- **70-84:** ⚠️ PASS (with caution) - Moderate Risk
  - Vehicle passes but needs monitoring
  - Schedule preventive maintenance

- **Below 70:** ❌ FAIL - High Risk
  - Vehicle requires attention
  - Immediate repairs recommended

## File Structure

```
project_2026/
├── vehicle_inspection_app.py          # Main Streamlit application
├── vehicle_inspection_model.pkl       # Trained model and preprocessing objects
├── model_metadata.json                # Model performance metrics
├── vehicle_inspection.csv             # Original dataset
├── X_train_processed.csv              # Processed training features
├── X_test_processed.csv               # Processed test features
├── y_train.csv                        # Training labels
├── y_test.csv                         # Test labels
└── requirements.txt                   # Python dependencies
```

## How It Works

1. **Input Processing:** User inputs are validated and transformed into model-compatible format
2. **Feature Engineering:** Additional features are computed (e.g., vehicle age squared, mileage per year)
3. **Scaling:** Features are scaled using the training scaler for consistency
4. **Prediction:** The trained model predicts inspection score (0-100)
5. **Post-processing:** 
   - Pass/Fail determined at 70-point threshold
   - Risk level assigned based on score range
   - Fault category predicted using rule-based logic

## Technical Stack

- **Framework:** Streamlit (web interface)
- **ML Library:** scikit-learn (Gradient Boosting)
- **Data Processing:** pandas, numpy
- **Visualization:** matplotlib, seaborn
- **Model Serialization:** joblib

## Troubleshooting

### Model file not found
- Ensure `vehicle_inspection_model.pkl` is in the same directory as the app
- Ensure the notebook cell that saves the model has been executed

### Missing dependencies
- Run: `pip install -r requirements.txt`
- Or install individually: `pip install streamlit pandas numpy scikit-learn joblib matplotlib seaborn`

### Port already in use
- Specify a different port: `streamlit run vehicle_inspection_app.py --server.port 8502`

### Slow predictions
- This is normal on first load (model is being loaded into memory)
- Subsequent predictions will be instant due to caching

## Future Enhancements

- [ ] CSV batch upload for fleet analysis
- [ ] Export prediction reports as PDF
- [ ] Historical trend analysis
- [ ] Preventive maintenance scheduling
- [ ] Integration with inspection database
- [ ] Multi-language support

## Author

Vehicle Inspection Prediction System v1.0  
Built: May 2026

## License

For internal use - Vehicle Inspection Management System

---

**Need help?** Check the "ℹ️ About" tab in the application for more information.
