# 🌾 Crop Yield Prediction Web App

A comprehensive Streamlit-based web application for predicting crop yields based on soil and weather parameters.

## 📋 Features

### 🎯 Interactive Input Interface
- **Soil Nutrients**: Adjustable sliders for Nitrogen (N), Phosphorus (P), and Potassium (K)
- **Weather Parameters**: Temperature, Humidity, pH Level, and Rainfall
- **Real-time Predictions**: Instant crop recommendations as you adjust parameters

### 📊 Comprehensive Analysis
- **Input Summary Table**: View all input parameters at a glance
- **Feature Importance Chart**: Visualize which factors most influence predictions
- **Model Performance Metrics**: R² Score, RMSE, and MAE displayed in real-time
- **Detailed Analysis Section**: Assessment of soil nutrients, climate conditions, and soil chemistry
- **Crop-Specific Information**: Details about the predicted crop's growing requirements
- **Personalized Recommendations**: Actionable insights based on your input parameters

### 🔬 Machine Learning Model
- **Algorithm**: Random Forest Regressor (150 estimators)
- **Training Data**: 2,200 crop records, 22 different crop types
- **Performance**: R² Score of 97.43% (explains 97.43% of variance)
- **Optimization**: GridSearchCV-tuned hyperparameters for best accuracy
- **Preprocessing**: StandardScaler normalized features

## 🚀 Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Quick Start

1. **Navigate to the project directory**:
   ```bash
   cd d:\Crop_Yield
   ```

2. **Ensure all dependencies are installed**:
   ```bash
   pip install streamlit pandas numpy scikit-learn
   ```
   Or activate your virtual environment:
   ```bash
   .venv\Scripts\activate
   ```

3. **Run the Streamlit app**:
   ```bash
   streamlit run app.py
   ```
   
   Or with Python module:
   ```bash
   python -m streamlit run app.py
   ```

4. **Open in browser**:
   The app will automatically open at `http://localhost:8501`
   
   If not, manually navigate to: `http://localhost:8501`

## 📖 How to Use

### Input Parameters

#### Soil Nutrients (Sidebar Left)
- **Nitrogen (N)**: 0-150 mg/kg
  - Low: < 20 mg/kg
  - Optimal: 20-100 mg/kg
  - High: > 100 mg/kg

- **Phosphorus (P)**: 5-150 mg/kg
  - Low: < 20 mg/kg
  - Optimal: 20-80 mg/kg
  - High: > 80 mg/kg

- **Potassium (K)**: 0-205 mg/kg
  - Low: < 15 mg/kg
  - Optimal: 15-50 mg/kg
  - High: > 50 mg/kg

#### Weather Parameters (Sidebar Right)
- **Temperature**: 0-50°C (optimal: 20-30°C)
- **Humidity**: 0-100% (optimal: 60-90%)
- **pH Level**: 3.0-10.0 (optimal: 6.0-7.5)
- **Rainfall**: 20-300 mm (optimal: 50-250 mm)

### Understanding Results

1. **Predicted Crop**: The recommended crop based on your inputs
2. **Confidence Score**: How closely your conditions match the predicted crop
3. **Input Summary**: Table of all your inputs with units
4. **Feature Importance**: Bar chart showing which factors matter most
5. **Model Metrics**: Performance indicators of the prediction accuracy
6. **Detailed Analysis**: Status of nutrients and climate conditions
7. **Crop Information**: Information about the recommended crop
8. **Recommendations**: Suggestions for parameter adjustments

## 🌾 Supported Crops (22 types)

### Cereals
- Rice, Maize, Wheat

### Pulses
- Chickpea, Kidney Beans, Pigeon Peas, Moth Beans, Mung Bean, Black Gram, Lentil

### Fruits
- Banana, Mango, Grapes, Watermelon, Muskmelon, Apple, Orange, Papaya, Pomegranate

### Cash Crops
- Cotton, Jute, Coffee, Coconut

## 📊 Model Details

### Training Data
- **Dataset**: Crop Recommendation Dataset
- **Size**: 2,200 records
- **Features**: 7 (N, P, K, temperature, humidity, ph, rainfall)
- **Output**: 22 different crop types
- **Train-Test Split**: 80-20 with stratification

### Model Performance
| Metric | Value |
|--------|-------|
| R² Score | 0.9743 |
| RMSE | 1.0164 |
| MAE | 0.3580 |
| Cross-Validation R² | 0.9733 |
| Accuracy | 97.43% |

### Top 3 Important Features
1. **Potassium (K)**: 22.98% importance
2. **Phosphorus (P)**: 19.27% importance
3. **Rainfall**: 18.78% importance

## 🔧 Technical Stack

- **Framework**: Streamlit 1.57.0
- **ML Library**: scikit-learn
- **Data Processing**: Pandas, NumPy
- **Language**: Python 3.12

## 📁 Project Files

- `app.py` - Main Streamlit application
- `crop_yield_model.pkl` - Serialized trained model with scaler
- `Crop_recommendation.csv` - Original dataset
- `verify_app.py` - Verification script to test app setup
- `MODEL_USAGE_GUIDE.txt` - Guide for using the model programmatically

## 🎨 User Interface

The app features:
- Clean, intuitive layout with sidebar navigation
- Color-coded predictions (green for optimal results)
- Interactive sliders for easy parameter adjustment
- Real-time prediction updates
- Responsive design that works on different screen sizes
- Professional styling with custom CSS

## 💡 Example Usage

### Example 1: Rice Cultivation
```
N: 80 mg/kg
P: 60 mg/kg
K: 40 mg/kg
Temperature: 28°C
Humidity: 85%
pH: 6.5
Rainfall: 200 mm

Expected Crop: Rice
```

### Example 2: Cotton Farming
```
N: 100 mg/kg
P: 50 mg/kg
K: 30 mg/kg
Temperature: 30°C
Humidity: 70%
pH: 6.8
Rainfall: 80 mm

Expected Crop: Cotton
```

### Example 3: Coffee Plantation
```
N: 60 mg/kg
P: 40 mg/kg
K: 35 mg/kg
Temperature: 15°C
Humidity: 80%
pH: 5.5
Rainfall: 250 mm

Expected Crop: Coffee
```

## 🐛 Troubleshooting

### App Won't Start
- Ensure all packages are installed: `pip install -r requirements.txt`
- Check if port 8501 is available
- Verify `crop_yield_model.pkl` and `Crop_recommendation.csv` exist in the directory

### Predictions Seem Off
- Check that input values are within reasonable ranges
- Verify the model file is correctly loaded
- Run `verify_app.py` to check all components

### Port Already in Use
- Change the port: `streamlit run app.py --server.port 8502`
- Or kill the process using port 8501

## 📚 Additional Resources

- [Streamlit Documentation](https://docs.streamlit.io)
- [scikit-learn Documentation](https://scikit-learn.org)
- [Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset)

## 📄 License

This project is provided as-is for educational and research purposes.

## 👨‍💻 Development

Developed with:
- Machine Learning: Random Forest with GridSearchCV optimization
- Data Science: Pandas, NumPy, scikit-learn
- Web Framework: Streamlit
- Environment: Python virtual environment

## 📞 Support

For issues or questions:
1. Check the troubleshooting section
2. Verify all files are present
3. Run the verification script: `python verify_app.py`
4. Ensure all dependencies are correctly installed

---

**Version**: 1.0
**Last Updated**: May 2026
**Status**: Production Ready ✅
