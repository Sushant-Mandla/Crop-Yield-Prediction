#!/usr/bin/env python
"""
Flask API Documentation Summary
Complete reference for the Crop Yield Prediction REST API
"""

import json

print("=" * 100)
print(" " * 30 + "🌾 FLASK API - COMPLETE DOCUMENTATION 🌾")
print("=" * 100)

# API Overview
print("""
╔══════════════════════════════════════════════════════════════════════════════════════════╗
│                              📋 API OVERVIEW                                            │
╚══════════════════════════════════════════════════════════════════════════════════════════╝

✓ Service Name:        Crop Yield Prediction API
✓ Type:                RESTful API (JSON)
✓ Framework:           Flask 3.0.0
✓ Model:               Random Forest Regressor
✓ Accuracy:            97.43% (R² Score)
✓ Supported Crops:     22 varieties
✓ Default Port:        5000
✓ Base URL:            http://localhost:5000

╔══════════════════════════════════════════════════════════════════════════════════════════╗
│                         🚀 QUICK START (3 SIMPLE STEPS)                                 │
╚══════════════════════════════════════════════════════════════════════════════════════════╝

STEP 1: Start the API Server
────────────────────────────────────────────────────────────────────────────────────────────
Open Terminal and run:
    python flask_api.py

Expected output will show:
    ✓ Model loaded: RandomForestRegressor
    ✓ Crops available: 22
    Starting Flask server on http://localhost:5000


STEP 2: Test the API (In New Terminal)
────────────────────────────────────────────────────────────────────────────────────────────
Run the test script:
    python test_api.py

This will test all endpoints and show you example requests/responses.


STEP 3: Integrate with Your Application
────────────────────────────────────────────────────────────────────────────────────────────
Use requests library in Python:

    import requests
    response = requests.post('http://localhost:5000/api/predict', json={
        'N': 50, 'P': 40, 'K': 30,
        'temperature': 25, 'humidity': 75,
        'ph': 6.5, 'rainfall': 100
    })
    print(response.json())

╔══════════════════════════════════════════════════════════════════════════════════════════╗
│                         📡 ENDPOINT REFERENCE (6 ENDPOINTS)                             │
╚══════════════════════════════════════════════════════════════════════════════════════════╝
""")

# Endpoints
endpoints = [
    {
        "name": "1. GET /",
        "description": "Root endpoint - API documentation",
        "url": "http://localhost:5000/",
        "response": {"status": "Lists available endpoints"},
        "example": "curl http://localhost:5000/"
    },
    {
        "name": "2. GET /api/health",
        "description": "Health check - Verify API is running",
        "url": "http://localhost:5000/api/health",
        "response": {"status": "ok", "service": "Crop Yield Prediction API"},
        "example": "curl http://localhost:5000/api/health"
    },
    {
        "name": "3. GET /api/info",
        "description": "Model information - Get details about model and features",
        "url": "http://localhost:5000/api/info",
        "response": {"service": "Crop Yield Prediction API", "model_type": "RandomForestRegressor"},
        "example": "curl http://localhost:5000/api/info"
    },
    {
        "name": "4. GET /api/crops",
        "description": "Supported crops - Get list of all 22 crops",
        "url": "http://localhost:5000/api/crops",
        "response": {"crops": ["apple", "banana", "rice", "..."], "total_crops": 22},
        "example": "curl http://localhost:5000/api/crops"
    },
    {
        "name": "5. POST /api/predict (MAIN ENDPOINT)",
        "description": "Single prediction - Predict crop for given parameters",
        "url": "http://localhost:5000/api/predict",
        "request": {
            "N": 50,
            "P": 40,
            "K": 30,
            "temperature": 25.0,
            "humidity": 75.0,
            "ph": 6.5,
            "rainfall": 100.0
        },
        "response": {
            "success": True,
            "prediction": {
                "crop": "jute",
                "crop_code": 8,
                "confidence_score": 90.25
            }
        },
        "example": """curl -X POST http://localhost:5000/api/predict \\
  -H "Content-Type: application/json" \\
  -d '{"N": 50, "P": 40, "K": 30, "temperature": 25, ...}'"""
    },
    {
        "name": "6. POST /api/predict/batch (BATCH PROCESSING)",
        "description": "Batch predictions - Predict for multiple inputs at once",
        "url": "http://localhost:5000/api/predict/batch",
        "request": {
            "predictions": [
                {"N": 50, "P": 40, "K": 30, "temperature": 25, "humidity": 75, "ph": 6.5, "rainfall": 100},
                {"N": 80, "P": 60, "K": 40, "temperature": 28, "humidity": 85, "ph": 6.5, "rainfall": 200}
            ]
        },
        "response": {
            "success": True,
            "total_requests": 2,
            "successful_predictions": 2,
            "results": [
                {"index": 0, "success": True, "prediction": {"crop": "jute", "confidence_score": 90.25}},
                {"index": 1, "success": True, "prediction": {"crop": "rice", "confidence_score": 95.50}}
            ]
        },
        "example": "See test_api.py for full example"
    }
]

for endpoint in endpoints:
    print(f"\n{endpoint['name']}")
    print("─" * 100)
    print(f"Description: {endpoint['description']}")
    print(f"URL: {endpoint['url']}")
    if 'request' in endpoint:
        print(f"\nRequest Body:")
        print(json.dumps(endpoint['request'], indent=2))
    print(f"\nResponse:")
    if 'response' in endpoint:
        print(json.dumps(endpoint['response'], indent=2))
    print(f"\nExample:")
    print(f"  {endpoint['example']}")

print("""

╔══════════════════════════════════════════════════════════════════════════════════════════╗
│                         📤 REQUEST FORMAT (POST ENDPOINTS)                              │
╚══════════════════════════════════════════════════════════════════════════════════════════╝

Required Headers:
  Content-Type: application/json

Required Body Fields:
  • N (number):           Nitrogen in mg/kg               Range: 0-150
  • P (number):           Phosphorus in mg/kg             Range: 5-150
  • K (number):           Potassium in mg/kg              Range: 0-205
  • temperature (number): Temperature in °C              Range: 0-50
  • humidity (number):    Humidity in percentage         Range: 0-100
  • ph (number):          pH level                       Range: 3.0-10.0
  • rainfall (number):    Rainfall in mm                 Range: 20-300

Example Request (Python):
""")

example_code = """
import requests

url = "http://localhost:5000/api/predict"
data = {
    "N": 50,
    "P": 40,
    "K": 30,
    "temperature": 25.0,
    "humidity": 75.0,
    "ph": 6.5,
    "rainfall": 100.0
}

response = requests.post(url, json=data)
print(response.json())
"""

print(example_code)

print("""
╔══════════════════════════════════════════════════════════════════════════════════════════╗
│                         📥 RESPONSE FORMAT                                              │
╚══════════════════════════════════════════════════════════════════════════════════════════╝

Success Response (Status: 200):
""")

success_response = {
    "success": True,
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

print(json.dumps(success_response, indent=2))

print("""

Error Response (Status: 400/500):
""")

error_response = {
    "success": False,
    "error": "N must be between 0 and 150 (got 500)"
}

print(json.dumps(error_response, indent=2))

print("""

╔══════════════════════════════════════════════════════════════════════════════════════════╗
│                         🌾 SUPPORTED CROPS (22 TOTAL)                                   │
╚══════════════════════════════════════════════════════════════════════════════════════════╝

Cereals:          rice, maize, wheat
Pulses:           chickpea, kidneybeans, pigeonpeas, mothbeans, mungbean, blackgram, lentil
Fruits:           banana, mango, grapes, watermelon, muskmelon, apple, orange, papaya, pomegranate
Cash Crops:       cotton, jute, coffee, coconut

╔══════════════════════════════════════════════════════════════════════════════════════════╗
│                         ⚡ EXAMPLE SCENARIOS                                             │
╚══════════════════════════════════════════════════════════════════════════════════════════╝

SCENARIO 1: Rice Farming
────────────────────────────────────────────────────────────────────────────────────────────
Input Parameters:
  N: 80 mg/kg (optimal for rice)
  P: 60 mg/kg (good phosphorus)
  K: 40 mg/kg (adequate potassium)
  Temperature: 28°C (warm, suitable for rice)
  Humidity: 85% (high, rice likes moisture)
  pH: 6.5 (neutral, good for rice)
  Rainfall: 200mm (abundant water needed)

Expected Output:
  Crop: RICE
  Confidence: 95%+
  Why: Perfect conditions for rice cultivation

SCENARIO 2: Coffee Plantation
────────────────────────────────────────────────────────────────────────────────────────────
Input Parameters:
  N: 60 mg/kg (moderate)
  P: 40 mg/kg (adequate)
  K: 35 mg/kg (good)
  Temperature: 15°C (cool, coffee likes cooler climates)
  Humidity: 80% (high, coffee needs moisture)
  pH: 5.5 (acidic, coffee prefers this)
  Rainfall: 250mm (high rainfall for coffee)

Expected Output:
  Crop: COFFEE
  Confidence: 85-90%
  Why: Cool, humid climate with high rainfall ideal for coffee

SCENARIO 3: Cotton Farming
────────────────────────────────────────────────────────────────────────────────────────────
Input Parameters:
  N: 100 mg/kg (high nitrogen)
  P: 50 mg/kg (good phosphorus)
  K: 30 mg/kg (lower potassium)
  Temperature: 30°C (hot, cotton likes heat)
  Humidity: 70% (moderate humidity)
  pH: 6.8 (slightly alkaline)
  Rainfall: 80mm (low rainfall, cotton drought-tolerant)

Expected Output:
  Crop: COTTON
  Confidence: 90%+
  Why: Hot, dry conditions with high nitrogen suit cotton

╔══════════════════════════════════════════════════════════════════════════════════════════╗
|                         🔍 USING DIFFERENT TOOLS                                        │
╚══════════════════════════════════════════════════════════════════════════════════════════╝

Using cURL (Command Line):
────────────────────────────────────────────────────────────────────────────────────────────
curl -X POST http://localhost:5000/api/predict \\
  -H "Content-Type: application/json" \\
  -d '{"N": 50, "P": 40, "K": 30, "temperature": 25, "humidity": 75, "ph": 6.5, "rainfall": 100}'

Using JavaScript/Node.js:
────────────────────────────────────────────────────────────────────────────────────────────
const response = await fetch('http://localhost:5000/api/predict', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    N: 50, P: 40, K: 30,
    temperature: 25, humidity: 75,
    ph: 6.5, rainfall: 100
  })
});
const data = await response.json();
console.log(data.prediction.crop);

Using Python Requests:
────────────────────────────────────────────────────────────────────────────────────────────
import requests

response = requests.post('http://localhost:5000/api/predict', json={
    'N': 50, 'P': 40, 'K': 30,
    'temperature': 25, 'humidity': 75,
    'ph': 6.5, 'rainfall': 100
})
print(response.json())

Using Postman (GUI):
────────────────────────────────────────────────────────────────────────────────────────────
1. Method: POST
2. URL: http://localhost:5000/api/predict
3. Headers: Content-Type: application/json
4. Body: Raw JSON with parameters
5. Click Send

╔══════════════════════════════════════════════════════════════════════════════════════════╗
│                         🆘 ERROR CODES & SOLUTIONS                                      │
╚══════════════════════════════════════════════════════════════════════════════════════════╝

400 Bad Request - Missing Fields:
  Error: "Missing required fields: temperature, humidity"
  Solution: Include all 7 required fields in request

400 Bad Request - Out of Range:
  Error: "N must be between 0 and 150 (got 500)"
  Solution: Ensure values are within valid ranges

400 Bad Request - Invalid JSON:
  Error: "Request body must be valid JSON"
  Solution: Check JSON syntax, use proper quotes

404 Not Found:
  Error: "Endpoint not found"
  Solution: Verify correct endpoint URL

405 Method Not Allowed:
  Error: "Method not allowed"
  Solution: Use correct HTTP method (GET or POST)

500 Internal Server Error:
  Error: "Internal server error"
  Solution: Check server logs, verify model file exists

Connection Error:
  Error: "Cannot connect to http://localhost:5000"
  Solution: Start Flask server with: python flask_api.py

╔══════════════════════════════════════════════════════════════════════════════════════════╗
│                         📂 PROJECT FILES                                                │
╚══════════════════════════════════════════════════════════════════════════════════════════╝

Core API Files:
  • flask_api.py                 - Main Flask API server (production-ready)
  • crop_yield_model.pkl         - Trained ML model (2.93 MB)
  • Crop_recommendation.csv      - Original training dataset

Testing & Documentation:
  • test_api.py                  - Comprehensive test script
  • FLASK_API_GUIDE.md           - Complete API documentation
  • FLASK_QUICKSTART.py          - Quick start guide (this file)
  • verify_app.py                - Verification script

Other Files:
  • requirements.txt             - Python dependencies

╔══════════════════════════════════════════════════════════════════════════════════════════╗
│                         ✅ VERIFICATION CHECKLIST                                       │
╚══════════════════════════════════════════════════════════════════════════════════════════╝

Before deploying to production, verify:

□ Flask installed: pip install flask
□ Requests installed: pip install requests
□ Model file exists: crop_yield_model.pkl
□ CSV file exists: Crop_recommendation.csv
□ Server starts without errors: python flask_api.py
□ Health endpoint responds: curl http://localhost:5000/api/health
□ Prediction works: python test_api.py
□ All tests pass in test_api.py

Run verification:
  python verify_app.py

╔══════════════════════════════════════════════════════════════════════════════════════════╗
│                         🎉 READY TO USE!                                               │
╚══════════════════════════════════════════════════════════════════════════════════════════╝

Next Steps:

1. Start the API:
   python flask_api.py

2. In another terminal, test:
   python test_api.py

3. Integrate with your application using the code examples above

For detailed documentation, see: FLASK_API_GUIDE.md

Happy Predicting! 🌾

═══════════════════════════════════════════════════════════════════════════════════════════════════
""")
