#!/usr/bin/env python
"""
Flask API Quick Start Guide
Demonstrates how to use the Crop Yield Prediction API
"""

print("=" * 100)
print(" " * 30 + "🌾 FLASK API - QUICK START GUIDE 🌾")
print("=" * 100)

print("""
╔══════════════════════════════════════════════════════════════════════════════════════════╗
│                            📋 WHAT IS THIS API?                                         │
╚══════════════════════════════════════════════════════════════════════════════════════════╝

A RESTful API built with Flask that provides:
  • Single crop prediction via POST request
  • Batch crop predictions (multiple inputs at once)
  • Model information and status endpoints
  • Input validation and error handling
  • Comprehensive logging and monitoring

Built on: Random Forest ML model with 97.43% accuracy

╔══════════════════════════════════════════════════════════════════════════════════════════╗
│                           🚀 STARTING THE API SERVER                                    │
╚══════════════════════════════════════════════════════════════════════════════════════════╝

STEP 1: Open a Terminal/Command Prompt

STEP 2: Navigate to the Crop_Yield directory:
        cd d:\\Crop_Yield

STEP 3: Start the Flask API:
        python flask_api.py

EXPECTED OUTPUT:
────────────────────────────────────────────────────────────────────────────────────────────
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
 * Running on http://0.0.0.0:5000
 * Press CTRL+C to quit
────────────────────────────────────────────────────────────────────────────────────────────

✓ The API is now running and ready to accept requests!

╔══════════════════════════════════════════════════════════════════════════════════════════╗
│                            📡 TESTING THE API                                           │
╚══════════════════════════════════════════════════════════════════════════════════════════╝

OPTION 1: Using Python (Recommended for Testing)
──────────────────────────────────────────────────────────────────────────────────────────

Open ANOTHER terminal and run the test script:

    python test_api.py

This will test all endpoints and show you example requests/responses.

OPTION 2: Using cURL
──────────────────────────────────────────────────────────────────────────────────────────

Test health endpoint:
    curl http://localhost:5000/api/health

Get model info:
    curl http://localhost:5000/api/info

Make a prediction:
    curl -X POST http://localhost:5000/api/predict ^
      -H "Content-Type: application/json" ^
      -d "{\"N\": 50, \"P\": 40, \"K\": 30, \"temperature\": 25, \"humidity\": 75, \"ph\": 6.5, \"rainfall\": 100}"

OPTION 3: Using Postman
──────────────────────────────────────────────────────────────────────────────────────────

1. Download and open Postman
2. Create a new POST request
3. URL: http://localhost:5000/api/predict
4. Headers: Content-Type: application/json
5. Body (raw JSON):
   {
     "N": 50,
     "P": 40,
     "K": 30,
     "temperature": 25,
     "humidity": 75,
     "ph": 6.5,
     "rainfall": 100
   }
6. Click Send

╔══════════════════════════════════════════════════════════════════════════════════════════╗
│                         📍 API ENDPOINTS REFERENCE                                      │
╚══════════════════════════════════════════════════════════════════════════════════════════╝

1️⃣  GET / (Root)
    ├─ Description: API documentation
    ├─ URL: http://localhost:5000/
    └─ Response: JSON with available endpoints

2️⃣  GET /api/health
    ├─ Description: Health check
    ├─ URL: http://localhost:5000/api/health
    └─ Response: {"status": "ok"}

3️⃣  GET /api/info
    ├─ Description: Model information
    ├─ URL: http://localhost:5000/api/info
    └─ Response: Detailed model stats, features, hyperparameters

4️⃣  GET /api/crops
    ├─ Description: List supported crops
    ├─ URL: http://localhost:5000/api/crops
    └─ Response: Array of 22 crop names

5️⃣  POST /api/predict
    ├─ Description: Single prediction
    ├─ URL: http://localhost:5000/api/predict
    ├─ Body: {"N": 50, "P": 40, "K": 30, "temperature": 25, ...}
    └─ Response: {"crop": "jute", "confidence_score": 90.25}

6️⃣  POST /api/predict/batch
    ├─ Description: Batch predictions
    ├─ URL: http://localhost:5000/api/predict/batch
    ├─ Body: {"predictions": [{...}, {...}]}
    └─ Response: Array of predictions with results

╔══════════════════════════════════════════════════════════════════════════════════════════╗
│                         🐍 PYTHON INTEGRATION EXAMPLE                                   │
╚══════════════════════════════════════════════════════════════════════════════════════════╝

```python
import requests

# Define API endpoint
API_URL = "http://localhost:5000/api/predict"

# Prepare input data
input_data = {
    "N": 50,
    "P": 40,
    "K": 30,
    "temperature": 25.0,
    "humidity": 75.0,
    "ph": 6.5,
    "rainfall": 100.0
}

# Make API request
response = requests.post(API_URL, json=input_data)

# Check response
if response.status_code == 200:
    result = response.json()
    if result['success']:
        print(f"Predicted Crop: {result['prediction']['crop']}")
        print(f"Confidence: {result['prediction']['confidence_score']}%")
    else:
        print(f"Error: {result['error']}")
else:
    print(f"API Error: {response.status_code}")
```

╔══════════════════════════════════════════════════════════════════════════════════════════╗
│                         📊 EXAMPLE REQUESTS & RESPONSES                                 │
╚══════════════════════════════════════════════════════════════════════════════════════════╝

Example 1: Rice Farming
──────────────────────────────────────────────────────────────────────────────────────────
REQUEST:
{
  "N": 80,
  "P": 60,
  "K": 40,
  "temperature": 28,
  "humidity": 85,
  "ph": 6.5,
  "rainfall": 200
}

RESPONSE:
{
  "success": true,
  "prediction": {
    "crop": "rice",
    "crop_code": 20,
    "confidence_score": 95.50
  }
}


Example 2: Cotton Farming
──────────────────────────────────────────────────────────────────────────────────────────
REQUEST:
{
  "N": 100,
  "P": 50,
  "K": 30,
  "temperature": 30,
  "humidity": 70,
  "ph": 6.8,
  "rainfall": 80
}

RESPONSE:
{
  "success": true,
  "prediction": {
    "crop": "cotton",
    "crop_code": 6,
    "confidence_score": 92.75
  }
}


Example 3: Coffee Plantation
──────────────────────────────────────────────────────────────────────────────────────────
REQUEST:
{
  "N": 60,
  "P": 40,
  "K": 35,
  "temperature": 15,
  "humidity": 80,
  "ph": 5.5,
  "rainfall": 250
}

RESPONSE:
{
  "success": true,
  "prediction": {
    "crop": "coffee",
    "crop_code": 5,
    "confidence_score": 89.10
  }
}

╔══════════════════════════════════════════════════════════════════════════════════════════╗
│                         ⚠️  ERROR HANDLING                                              │
╚══════════════════════════════════════════════════════════════════════════════════════════╝

Invalid Input (Missing Fields):
────────────────────────────────────────────────────────────────────────────────────────────
Status: 400
{
  "success": false,
  "error": "Missing required fields: temperature, humidity"
}


Out of Range Value:
────────────────────────────────────────────────────────────────────────────────────────────
Status: 400
{
  "success": false,
  "error": "N must be between 0 and 150 (got 500)"
}


Invalid JSON:
────────────────────────────────────────────────────────────────────────────────────────────
Status: 400
{
  "success": false,
  "error": "Request body must be valid JSON"
}


Endpoint Not Found:
────────────────────────────────────────────────────────────────────────────────────────────
Status: 404
{
  "success": false,
  "error": "Endpoint not found"
}

╔══════════════════════════════════════════════════════════════════════════════════════════╗
│                         🔧 CONFIGURATION & DEPLOYMENT                                   │
╚══════════════════════════════════════════════════════════════════════════════════════════╝

CHANGE API PORT:
────────────────────────────────────────────────────────────────────────────────────────────
Edit flask_api.py:

    if __name__ == '__main__':
        app.run(
            host='0.0.0.0',
            port=8000,  # Change this number
            debug=False,
            threaded=True
        )

Then start with: python flask_api.py
New URL: http://localhost:8000


RESTRICT ACCESS (Security):
────────────────────────────────────────────────────────────────────────────────────────────
Edit flask_api.py:

    app.run(
        host='127.0.0.1',  # Only localhost
        port=5000,
        debug=False
    )

ENABLE DEBUG MODE (Development):
────────────────────────────────────────────────────────────────────────────────────────────
Edit flask_api.py:

    app.run(
        debug=True  # Enable for development
    )

╔══════════════════════════════════════════════════════════════════════════════════════════╗
│                         📞 TROUBLESHOOTING                                              │
╚══════════════════════════════════════════════════════════════════════════════════════════╝

❌ "Address already in use" Error
──────────────────────────────────────────────────────────────────────────────────────────
Cause: Another service is using port 5000
Solution: 
  1. Change port in flask_api.py (port=5001)
  2. Or kill the existing process

❌ "ModuleNotFoundError: No module named 'flask'"
──────────────────────────────────────────────────────────────────────────────────────────
Cause: Flask not installed
Solution:
  pip install flask requests

❌ "Connection refused" when testing
──────────────────────────────────────────────────────────────────────────────────────────
Cause: Flask server not running
Solution:
  1. Open new terminal
  2. Run: python flask_api.py
  3. Verify output shows "Running on http://0.0.0.0:5000"

❌ "crop_yield_model.pkl not found"
──────────────────────────────────────────────────────────────────────────────────────────
Cause: Model file missing or in wrong location
Solution:
  1. Verify file exists in d:\\Crop_Yield
  2. Run: python verify_app.py
  3. Check output shows "✓ Model loaded successfully"

╔══════════════════════════════════════════════════════════════════════════════════════════╗
│                         📚 USEFUL LINKS & COMMANDS                                      │
╚══════════════════════════════════════════════════════════════════════════════════════════╝

Key Files:
  • flask_api.py             - Main API server
  • test_api.py              - Test script (run after server starts)
  • FLASK_API_GUIDE.md       - Complete API documentation
  • crop_yield_model.pkl     - Trained ML model

Quick Commands:
  Start server:       python flask_api.py
  Test API:           python test_api.py (in new terminal)
  Check health:       curl http://localhost:5000/api/health
  Get model info:     curl http://localhost:5000/api/info
  View source:        type flask_api.py

Documentation:
  See FLASK_API_GUIDE.md for complete documentation
  See test_api.py for code examples

╔══════════════════════════════════════════════════════════════════════════════════════════╗
│                         ✨ YOU'RE READY!                                                │
╚══════════════════════════════════════════════════════════════════════════════════════════╝

Next Steps:

1. Start the API server:
   python flask_api.py

2. In a new terminal, test the API:
   python test_api.py

3. Read the comprehensive guide:
   FLASK_API_GUIDE.md

4. Integrate with your application using the examples above

Happy Predicting! 🌾

═══════════════════════════════════════════════════════════════════════════════════════════════════
""")
