# 🌾 Flask Crop Yield Prediction API

A RESTful API built with Flask for crop yield prediction using machine learning.

## 📋 Table of Contents

- [Overview](#overview)
- [Installation](#installation)
- [Running the Server](#running-the-server)
- [API Endpoints](#api-endpoints)
- [Request/Response Examples](#requestresponse-examples)
- [Error Handling](#error-handling)
- [Testing](#testing)
- [Integration Guide](#integration-guide)

## 📖 Overview

This Flask API loads a trained Random Forest machine learning model and provides REST endpoints for crop yield prediction. It accepts soil and weather parameters in JSON format and returns crop predictions with confidence scores.

### Features

- ✓ Single prediction endpoint
- ✓ Batch prediction endpoint
- ✓ Input validation with range checking
- ✓ Comprehensive error handling
- ✓ Logging and monitoring
- ✓ API documentation endpoint
- ✓ Health check endpoint
- ✓ Model information endpoint

### Model Performance

| Metric | Value |
|--------|-------|
| Algorithm | Random Forest Regressor |
| R² Score | 0.9743 |
| RMSE | 1.0164 |
| MAE | 0.3580 |
| Estimators | 150 |
| Supported Crops | 22 |
| Training Data | 2,200 records |

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Step 1: Clone/Download Project

```bash
cd d:\Crop_Yield
```

### Step 2: Install Dependencies

#### Option A: Using requirements.txt
```bash
pip install -r requirements.txt
```

#### Option B: Manual Installation
```bash
pip install flask==3.0.0
pip install requests==2.31.0
pip install pandas==2.1.4
pip install numpy==1.26.2
pip install scikit-learn==1.3.2
```

### Step 3: Verify Installation

Run the verification script:
```bash
python verify_app.py
```

All components should pass verification checks.

## 🎯 Running the Server

### Start the Flask API Server

```bash
python flask_api.py
```

**Output:**
```
================================================================================
CROP YIELD PREDICTION API - FLASK SERVER
================================================================================
✓ Model loaded: RandomForestRegressor
✓ Crops available: 22
✓ Features: ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
================================================================================
Starting Flask server on http://localhost:5000
API Documentation: http://localhost:5000/api/info
================================================================================
```

### Server Details

- **Host**: `0.0.0.0` (accessible from any machine)
- **Port**: `5000`
- **Base URL**: `http://localhost:5000`
- **Default Port**: 5000

## 📡 API Endpoints

### 1. Health Check

**Endpoint**: `GET /api/health`

**Description**: Check if the API is running and healthy.

**Response**:
```json
{
  "status": "ok",
  "service": "Crop Yield Prediction API",
  "timestamp": "2026-05-01T12:00:00.000000"
}
```

---

### 2. API Information

**Endpoint**: `GET /api/info`

**Description**: Get detailed information about the model, features, and supported crops.

**Response**:
```json
{
  "service": "Crop Yield Prediction API",
  "version": "1.0",
  "model_type": "RandomForestRegressor",
  "features": ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"],
  "supported_crops": ["apple", "banana", "blackgram", ...],
  "num_crops": 22,
  "performance_metrics": {
    "cross_validation_r2": 0.973324,
    "test_r2_score": 0.974332,
    "test_rmse": 1.016443,
    "test_mae": 0.358045
  },
  "hyperparameters": {
    "bootstrap": false,
    "max_depth": null,
    "max_features": "sqrt",
    "min_samples_leaf": 1,
    "min_samples_split": 2,
    "n_estimators": 150
  },
  "feature_ranges": {
    "N": {"min": 0, "max": 150, "unit": "mg/kg"},
    "P": {"min": 5, "max": 150, "unit": "mg/kg"},
    "K": {"min": 0, "max": 205, "unit": "mg/kg"},
    "temperature": {"min": 0, "max": 50, "unit": "°C"},
    "humidity": {"min": 0, "max": 100, "unit": "%"},
    "ph": {"min": 3.0, "max": 10.0, "unit": "pH"},
    "rainfall": {"min": 20, "max": 300, "unit": "mm"}
  }
}
```

---

### 3. Get Supported Crops

**Endpoint**: `GET /api/crops`

**Description**: Get list of all supported crops.

**Response**:
```json
{
  "success": true,
  "crops": ["apple", "banana", "blackgram", "chickpea", ...],
  "total_crops": 22
}
```

---

### 4. Single Prediction

**Endpoint**: `POST /api/predict`

**Description**: Make a single crop yield prediction based on input parameters.

**Request Body**:
```json
{
  "N": 50,
  "P": 40,
  "K": 30,
  "temperature": 25.0,
  "humidity": 75.0,
  "ph": 6.5,
  "rainfall": 100.0
}
```

**Parameters**:
- `N` (number): Nitrogen in mg/kg (0-150)
- `P` (number): Phosphorus in mg/kg (5-150)
- `K` (number): Potassium in mg/kg (0-205)
- `temperature` (number): Temperature in °C (0-50)
- `humidity` (number): Humidity in % (0-100)
- `ph` (number): pH level (3.0-10.0)
- `rainfall` (number): Rainfall in mm (20-300)

**Response (Success)**:
```json
{
  "success": true,
  "input_data": {
    "N": 50.0,
    "P": 40.0,
    "K": 30.0,
    "temperature": 25.0,
    "humidity": 75.0,
    "ph": 6.5,
    "rainfall": 100.0
  },
  "prediction": {
    "crop": "jute",
    "crop_code": 8,
    "confidence_score": 90.25
  },
  "timestamp": "2026-05-01T12:00:00.000000"
}
```

**Response (Error)**:
```json
{
  "success": false,
  "error": "N must be between 0 and 150 (got 500)"
}
```

---

### 5. Batch Predictions

**Endpoint**: `POST /api/predict/batch`

**Description**: Make predictions for multiple inputs in one request.

**Request Body**:
```json
{
  "predictions": [
    {"N": 50, "P": 40, "K": 30, "temperature": 25.0, "humidity": 75.0, "ph": 6.5, "rainfall": 100.0},
    {"N": 80, "P": 60, "K": 40, "temperature": 28.0, "humidity": 85.0, "ph": 6.5, "rainfall": 200.0},
    {"N": 100, "P": 50, "K": 30, "temperature": 30.0, "humidity": 70.0, "ph": 6.8, "rainfall": 80.0}
  ]
}
```

**Response**:
```json
{
  "success": true,
  "total_requests": 3,
  "successful_predictions": 3,
  "failed_predictions": 0,
  "results": [
    {
      "index": 0,
      "success": true,
      "prediction": {
        "crop": "jute",
        "crop_code": 8,
        "confidence_score": 90.25
      }
    },
    {
      "index": 1,
      "success": true,
      "prediction": {
        "crop": "rice",
        "crop_code": 20,
        "confidence_score": 95.50
      }
    },
    {
      "index": 2,
      "success": true,
      "prediction": {
        "crop": "cotton",
        "crop_code": 6,
        "confidence_score": 92.75
      }
    }
  ],
  "timestamp": "2026-05-01T12:00:00.000000"
}
```

---

## 📨 Request/Response Examples

### Example 1: Rice Farming Prediction

**cURL Command**:
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "N": 80,
    "P": 60,
    "K": 40,
    "temperature": 28,
    "humidity": 85,
    "ph": 6.5,
    "rainfall": 200
  }'
```

**Python Request**:
```python
import requests

response = requests.post('http://localhost:5000/api/predict', json={
    "N": 80,
    "P": 60,
    "K": 40,
    "temperature": 28,
    "humidity": 85,
    "ph": 6.5,
    "rainfall": 200
})

print(response.json())
```

**Response**:
```json
{
  "success": true,
  "prediction": {
    "crop": "rice",
    "crop_code": 20,
    "confidence_score": 95.50
  }
}
```

---

### Example 2: Batch Prediction with cURL

```bash
curl -X POST http://localhost:5000/api/predict/batch \
  -H "Content-Type: application/json" \
  -d '{
    "predictions": [
      {"N": 80, "P": 60, "K": 40, "temperature": 28, "humidity": 85, "ph": 6.5, "rainfall": 200},
      {"N": 100, "P": 50, "K": 30, "temperature": 30, "humidity": 70, "ph": 6.8, "rainfall": 80}
    ]
  }'
```

---

### Example 3: Python Integration

```python
import requests
import json

def predict_crop(N, P, K, temperature, humidity, ph, rainfall):
    """
    Predict crop using the Flask API
    """
    url = "http://localhost:5000/api/predict"
    
    data = {
        "N": N,
        "P": P,
        "K": K,
        "temperature": temperature,
        "humidity": humidity,
        "ph": ph,
        "rainfall": rainfall
    }
    
    response = requests.post(url, json=data)
    
    if response.status_code == 200:
        result = response.json()
        if result['success']:
            return {
                'crop': result['prediction']['crop'],
                'confidence': result['prediction']['confidence_score']
            }
        else:
            return {'error': result['error']}
    else:
        return {'error': 'API request failed'}

# Usage
prediction = predict_crop(50, 40, 30, 25.0, 75.0, 6.5, 100.0)
print(f"Predicted Crop: {prediction['crop']}")
print(f"Confidence: {prediction['confidence']}%")
```

---

## ❌ Error Handling

### Common Error Responses

**400 - Bad Request** (Invalid Input):
```json
{
  "success": false,
  "error": "Missing required fields: temperature, humidity"
}
```

**400 - Bad Request** (Out of Range):
```json
{
  "success": false,
  "error": "N must be between 0 and 150 (got 500)"
}
```

**400 - Bad Request** (Invalid JSON):
```json
{
  "success": false,
  "error": "Request body must be valid JSON"
}
```

**404 - Not Found**:
```json
{
  "success": false,
  "error": "Endpoint not found",
  "available_endpoints": [
    "/api/health",
    "/api/info",
    "/api/crops",
    "/api/predict",
    "/api/predict/batch"
  ]
}
```

**405 - Method Not Allowed**:
```json
{
  "success": false,
  "error": "Method not allowed"
}
```

**500 - Internal Server Error**:
```json
{
  "success": false,
  "error": "Internal server error"
}
```

---

## 🧪 Testing

### Run the Test Client

```bash
# Make sure Flask server is running in another terminal
python test_api.py
```

**Tests Included**:
1. Health Check
2. API Information
3. Supported Crops
4. Single Prediction (Rice)
5. Single Prediction (Cotton)
6. Single Prediction (Coffee)
7. Batch Predictions
8. Invalid Input Test
9. Out of Range Input Test

---

## 🔗 Integration Guide

### JavaScript/Node.js

```javascript
async function predictCrop(inputData) {
  const response = await fetch('http://localhost:5000/api/predict', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json'
    },
    body: JSON.stringify(inputData)
  });
  
  const result = await response.json();
  return result;
}

// Usage
const prediction = await predictCrop({
  N: 50,
  P: 40,
  K: 30,
  temperature: 25.0,
  humidity: 75.0,
  ph: 6.5,
  rainfall: 100.0
});

console.log(`Predicted Crop: ${prediction.prediction.crop}`);
console.log(`Confidence: ${prediction.prediction.confidence_score}%`);
```

---

### cURL Examples

**Single Prediction**:
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"N": 50, "P": 40, "K": 30, "temperature": 25, "humidity": 75, "ph": 6.5, "rainfall": 100}'
```

**Get Model Info**:
```bash
curl http://localhost:5000/api/info
```

**Get Crops List**:
```bash
curl http://localhost:5000/api/crops
```

---

### Postman Collection

**Request Setup**:
1. **Method**: POST
2. **URL**: http://localhost:5000/api/predict
3. **Headers**: 
   - Content-Type: application/json
4. **Body** (raw JSON):
```json
{
  "N": 50,
  "P": 40,
  "K": 30,
  "temperature": 25,
  "humidity": 75,
  "ph": 6.5,
  "rainfall": 100
}
```

---

## 📊 Supported Crops (22 Total)

| Cereals | Pulses | Fruits | Cash Crops |
|---------|--------|--------|-----------|
| Rice | Chickpea | Banana | Cotton |
| Maize | Kidney Beans | Mango | Jute |
| Wheat | Pigeon Peas | Grapes | Coffee |
| | Moth Beans | Watermelon | Coconut |
| | Mung Bean | Muskmelon | |
| | Black Gram | Apple | |
| | Lentil | Orange | |
| | | Papaya | |
| | | Pomegranate | |

---

## 🔧 Configuration

### Change Port

Edit `flask_api.py`:
```python
if __name__ == '__main__':
    app.run(
        host='0.0.0.0',
        port=8000,  # Change port here
        debug=False,
        threaded=True
    )
```

### Enable Debug Mode

```python
app.run(debug=True)
```

---

## 📝 Logging

The API logs all requests and responses. Check console output for:
- Request details
- Prediction results
- Errors and exceptions

---

## 🔒 Security Considerations

- The API is configured to accept requests from any host (`0.0.0.0`)
- For production, restrict host to specific IP addresses
- Consider adding authentication for sensitive deployments
- Use HTTPS in production environments

---

## 📞 Troubleshooting

### Issue: Port 5000 Already in Use

**Solution**: Use a different port in `flask_api.py`:
```python
app.run(host='0.0.0.0', port=5001)
```

### Issue: Connection Refused

**Solution**: Ensure Flask server is running:
```bash
python flask_api.py
```

### Issue: Model Not Found

**Solution**: Ensure `crop_yield_model.pkl` is in the same directory:
```bash
python verify_app.py
```

### Issue: Module Import Error

**Solution**: Install missing dependencies:
```bash
pip install -r requirements.txt
```

---

## 📚 Files

- `flask_api.py` - Main Flask API application
- `test_api.py` - Test client for API endpoints
- `crop_yield_model.pkl` - Trained model file
- `FLASK_API_GUIDE.md` - This documentation

---

## 📄 License

Educational and research use only.

---

**Version**: 1.0  
**Last Updated**: May 2026  
**Status**: Production Ready ✅
