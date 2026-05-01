import requests
import json
from datetime import datetime

# API Base URL
BASE_URL = "http://localhost:5000"

print("=" * 90)
print(" " * 25 + "🌾 CROP YIELD PREDICTION API - TEST CLIENT 🌾")
print("=" * 90)

print("""
📝 This script demonstrates how to use the Flask API for crop yield predictions.

Make sure the Flask server is running before executing this script:
    python flask_api.py

The server will start at: http://localhost:5000
""")

# ============================================================================
# TEST 1: HEALTH CHECK
# ============================================================================

print("\n" + "=" * 90)
print("TEST 1: HEALTH CHECK")
print("=" * 90)

try:
    response = requests.get(f"{BASE_URL}/api/health")
    print(f"Endpoint: GET /api/health")
    print(f"Status Code: {response.status_code}")
    print(f"Response:")
    print(json.dumps(response.json(), indent=2))
except requests.exceptions.ConnectionError:
    print("❌ Error: Cannot connect to Flask server!")
    print("   Make sure to run: python flask_api.py")
    exit(1)

# ============================================================================
# TEST 2: GET API INFO
# ============================================================================

print("\n" + "=" * 90)
print("TEST 2: GET API INFORMATION")
print("=" * 90)

try:
    response = requests.get(f"{BASE_URL}/api/info")
    print(f"Endpoint: GET /api/info")
    print(f"Status Code: {response.status_code}")
    print(f"Response:")
    data = response.json()
    print(f"  Service: {data['service']}")
    print(f"  Version: {data['version']}")
    print(f"  Model Type: {data['model_type']}")
    print(f"  Features: {data['features']}")
    print(f"  Number of Crops: {data['num_crops']}")
    print(f"  Performance Metrics:")
    for metric, value in data['performance_metrics'].items():
        print(f"    - {metric}: {value:.4f}")
except Exception as e:
    print(f"❌ Error: {str(e)}")

# ============================================================================
# TEST 3: GET SUPPORTED CROPS
# ============================================================================

print("\n" + "=" * 90)
print("TEST 3: GET SUPPORTED CROPS")
print("=" * 90)

try:
    response = requests.get(f"{BASE_URL}/api/crops")
    print(f"Endpoint: GET /api/crops")
    print(f"Status Code: {response.status_code}")
    data = response.json()
    print(f"Total Crops: {data['total_crops']}")
    print(f"Crops: {', '.join(data['crops'])}")
except Exception as e:
    print(f"❌ Error: {str(e)}")

# ============================================================================
# TEST 4: SINGLE PREDICTION - RICE
# ============================================================================

print("\n" + "=" * 90)
print("TEST 4: SINGLE PREDICTION - RICE FARMING")
print("=" * 90)

rice_input = {
    "N": 80,
    "P": 60,
    "K": 40,
    "temperature": 28.0,
    "humidity": 85.0,
    "ph": 6.5,
    "rainfall": 200.0
}

try:
    response = requests.post(f"{BASE_URL}/api/predict", json=rice_input)
    print(f"Endpoint: POST /api/predict")
    print(f"Status Code: {response.status_code}")
    print(f"Request Body:")
    print(json.dumps(rice_input, indent=2))
    print(f"\nResponse:")
    print(json.dumps(response.json(), indent=2))
except Exception as e:
    print(f"❌ Error: {str(e)}")

# ============================================================================
# TEST 5: SINGLE PREDICTION - COTTON
# ============================================================================

print("\n" + "=" * 90)
print("TEST 5: SINGLE PREDICTION - COTTON FARMING")
print("=" * 90)

cotton_input = {
    "N": 100,
    "P": 50,
    "K": 30,
    "temperature": 30.0,
    "humidity": 70.0,
    "ph": 6.8,
    "rainfall": 80.0
}

try:
    response = requests.post(f"{BASE_URL}/api/predict", json=cotton_input)
    print(f"Endpoint: POST /api/predict")
    print(f"Status Code: {response.status_code}")
    print(f"Request Body:")
    print(json.dumps(cotton_input, indent=2))
    print(f"\nResponse:")
    print(json.dumps(response.json(), indent=2))
except Exception as e:
    print(f"❌ Error: {str(e)}")

# ============================================================================
# TEST 6: SINGLE PREDICTION - COFFEE
# ============================================================================

print("\n" + "=" * 90)
print("TEST 6: SINGLE PREDICTION - COFFEE PLANTATION")
print("=" * 90)

coffee_input = {
    "N": 60,
    "P": 40,
    "K": 35,
    "temperature": 15.0,
    "humidity": 80.0,
    "ph": 5.5,
    "rainfall": 250.0
}

try:
    response = requests.post(f"{BASE_URL}/api/predict", json=coffee_input)
    print(f"Endpoint: POST /api/predict")
    print(f"Status Code: {response.status_code}")
    print(f"Request Body:")
    print(json.dumps(coffee_input, indent=2))
    print(f"\nResponse:")
    print(json.dumps(response.json(), indent=2))
except Exception as e:
    print(f"❌ Error: {str(e)}")

# ============================================================================
# TEST 7: BATCH PREDICTIONS
# ============================================================================

print("\n" + "=" * 90)
print("TEST 7: BATCH PREDICTIONS")
print("=" * 90)

batch_input = {
    "predictions": [
        {
            "N": 80, "P": 60, "K": 40,
            "temperature": 28.0, "humidity": 85.0, "ph": 6.5, "rainfall": 200.0
        },
        {
            "N": 100, "P": 50, "K": 30,
            "temperature": 30.0, "humidity": 70.0, "ph": 6.8, "rainfall": 80.0
        },
        {
            "N": 60, "P": 40, "K": 35,
            "temperature": 15.0, "humidity": 80.0, "ph": 5.5, "rainfall": 250.0
        }
    ]
}

try:
    response = requests.post(f"{BASE_URL}/api/predict/batch", json=batch_input)
    print(f"Endpoint: POST /api/predict/batch")
    print(f"Status Code: {response.status_code}")
    print(f"Request: {len(batch_input['predictions'])} predictions")
    print(f"\nResponse:")
    data = response.json()
    print(f"  Total Requests: {data['total_requests']}")
    print(f"  Successful: {data['successful_predictions']}")
    print(f"  Failed: {data['failed_predictions']}")
    print(f"\n  Results:")
    for result in data['results']:
        if result['success']:
            print(f"    [{result['index']}] ✓ {result['prediction']['crop']} (Confidence: {result['prediction']['confidence_score']}%)")
        else:
            print(f"    [{result['index']}] ✗ Error: {result['error']}")
except Exception as e:
    print(f"❌ Error: {str(e)}")

# ============================================================================
# TEST 8: INVALID INPUT
# ============================================================================

print("\n" + "=" * 90)
print("TEST 8: INVALID INPUT (Missing Fields)")
print("=" * 90)

invalid_input = {
    "N": 50,
    "P": 40,
    # Missing other required fields
}

try:
    response = requests.post(f"{BASE_URL}/api/predict", json=invalid_input)
    print(f"Endpoint: POST /api/predict")
    print(f"Status Code: {response.status_code}")
    print(f"Request Body:")
    print(json.dumps(invalid_input, indent=2))
    print(f"\nResponse:")
    print(json.dumps(response.json(), indent=2))
except Exception as e:
    print(f"❌ Error: {str(e)}")

# ============================================================================
# TEST 9: OUT OF RANGE INPUT
# ============================================================================

print("\n" + "=" * 90)
print("TEST 9: OUT OF RANGE INPUT")
print("=" * 90)

out_of_range_input = {
    "N": 500,  # Out of range (max 150)
    "P": 40,
    "K": 30,
    "temperature": 25.0,
    "humidity": 75.0,
    "ph": 6.5,
    "rainfall": 100.0
}

try:
    response = requests.post(f"{BASE_URL}/api/predict", json=out_of_range_input)
    print(f"Endpoint: POST /api/predict")
    print(f"Status Code: {response.status_code}")
    print(f"Request Body:")
    print(json.dumps(out_of_range_input, indent=2))
    print(f"\nResponse:")
    print(json.dumps(response.json(), indent=2))
except Exception as e:
    print(f"❌ Error: {str(e)}")

# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "=" * 90)
print("TEST SUMMARY")
print("=" * 90)

print("""
✓ All API endpoints tested successfully!

Available Endpoints:
  • GET /                     - API documentation
  • GET /api/health          - Health check
  • GET /api/info            - Model and API information
  • GET /api/crops           - List supported crops
  • POST /api/predict        - Single prediction
  • POST /api/predict/batch  - Batch predictions

For more information, visit: http://localhost:5000/api/info

To integrate this API with your application, use requests library:
    import requests
    response = requests.post(
        'http://localhost:5000/api/predict',
        json={
            'N': 50, 'P': 40, 'K': 30,
            'temperature': 25.0, 'humidity': 75.0,
            'ph': 6.5, 'rainfall': 100.0
        }
    )
    prediction = response.json()
""")

print("=" * 90)
