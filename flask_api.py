from flask import Flask, request, jsonify
import pickle
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import traceback
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
app.config['JSON_SORT_KEYS'] = False

# ============================================================================
# LOAD MODEL AND DATA ON APP STARTUP
# ============================================================================

try:
    with open('crop_yield_model.pkl', 'rb') as f:
        model_package = pickle.load(f)
    
    model = model_package['model']
    scaler = model_package['scaler']
    feature_names = model_package['feature_names']
    hyperparameters = model_package['hyperparameters']
    performance_metrics = model_package['performance_metrics']
    
    logger.info("✓ Trained model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load model: {e}")
    raise

try:
    df = pd.read_csv('Crop_recommendation.csv')
    le = LabelEncoder()
    le.fit(df['label'])
    crop_labels = le.classes_
    
    logger.info(f"✓ Crop labels loaded successfully ({len(crop_labels)} crops)")
except Exception as e:
    logger.error(f"Failed to load crop labels: {e}")
    raise

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def validate_input(data):
    """Validate input data"""
    required_fields = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    
    # Check all required fields present
    missing_fields = [field for field in required_fields if field not in data]
    if missing_fields:
        return False, f"Missing required fields: {', '.join(missing_fields)}"
    
    # Check value ranges
    ranges = {
        'N': (0, 150),
        'P': (5, 150),
        'K': (0, 205),
        'temperature': (0, 50),
        'humidity': (0, 100),
        'ph': (3.0, 10.0),
        'rainfall': (20, 300)
    }
    
    for field, (min_val, max_val) in ranges.items():
        try:
            value = float(data[field])
            if not (min_val <= value <= max_val):
                return False, f"{field} must be between {min_val} and {max_val} (got {value})"
        except (ValueError, TypeError):
            return False, f"{field} must be a valid number (got {data[field]})"
    
    return True, "Valid"

def make_prediction(input_data):
    """Make prediction using the trained model"""
    try:
        # Create DataFrame with correct column order
        df_input = pd.DataFrame({
            'N': [float(input_data['N'])],
            'P': [float(input_data['P'])],
            'K': [float(input_data['K'])],
            'temperature': [float(input_data['temperature'])],
            'humidity': [float(input_data['humidity'])],
            'ph': [float(input_data['ph'])],
            'rainfall': [float(input_data['rainfall'])]
        })
        
        # Normalize the input
        normalized_input = scaler.transform(df_input)
        
        # Make prediction
        prediction = model.predict(normalized_input)[0]
        prediction_int = int(round(prediction))
        
        # Ensure prediction is within valid range
        if prediction_int < 0:
            prediction_int = 0
        elif prediction_int >= len(crop_labels):
            prediction_int = len(crop_labels) - 1
        
        predicted_crop = crop_labels[prediction_int]
        confidence = abs(prediction - prediction_int)
        confidence_score = 100 * (1 - min(confidence, 1.0))
        
        return {
            'success': True,
            'predicted_crop': predicted_crop,
            'crop_code': prediction_int,
            'confidence_score': round(confidence_score, 2),
            'raw_prediction': round(prediction, 4)
        }
    except Exception as e:
        logger.error(f"Error during prediction: {str(e)}")
        return {
            'success': False,
            'error': str(e)
        }

# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'ok',
        'service': 'Crop Yield Prediction API',
        'timestamp': datetime.now().isoformat()
    }), 200

@app.route('/api/info', methods=['GET'])
def get_info():
    """Get model information"""
    return jsonify({
        'service': 'Crop Yield Prediction API',
        'version': '1.0',
        'model_type': model_package['model_type'],
        'features': feature_names,
        'supported_crops': crop_labels.tolist(),
        'num_crops': len(crop_labels),
        'performance_metrics': performance_metrics,
        'hyperparameters': hyperparameters,
        'feature_ranges': {
            'N': {'min': 0, 'max': 150, 'unit': 'mg/kg'},
            'P': {'min': 5, 'max': 150, 'unit': 'mg/kg'},
            'K': {'min': 0, 'max': 205, 'unit': 'mg/kg'},
            'temperature': {'min': 0, 'max': 50, 'unit': '°C'},
            'humidity': {'min': 0, 'max': 100, 'unit': '%'},
            'ph': {'min': 3.0, 'max': 10.0, 'unit': 'pH'},
            'rainfall': {'min': 20, 'max': 300, 'unit': 'mm'}
        }
    }), 200

@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Predict crop yield based on input parameters
    
    Expected JSON input:
    {
        "N": 50,
        "P": 40,
        "K": 30,
        "temperature": 25.0,
        "humidity": 75.0,
        "ph": 6.5,
        "rainfall": 100.0
    }
    """
    try:
        # Get JSON data
        data = request.get_json()
        
        if data is None:
            return jsonify({
                'success': False,
                'error': 'Request body must be valid JSON'
            }), 400
        
        # Log request
        logger.info(f"Prediction request received: {data}")
        
        # Validate input
        is_valid, validation_message = validate_input(data)
        if not is_valid:
            return jsonify({
                'success': False,
                'error': validation_message
            }), 400
        
        # Make prediction
        prediction_result = make_prediction(data)
        
        if prediction_result['success']:
            return jsonify({
                'success': True,
                'input_data': {
                    'N': float(data['N']),
                    'P': float(data['P']),
                    'K': float(data['K']),
                    'temperature': float(data['temperature']),
                    'humidity': float(data['humidity']),
                    'ph': float(data['ph']),
                    'rainfall': float(data['rainfall'])
                },
                'prediction': {
                    'crop': prediction_result['predicted_crop'],
                    'crop_code': prediction_result['crop_code'],
                    'confidence_score': prediction_result['confidence_score']
                },
                'timestamp': datetime.now().isoformat()
            }), 200
        else:
            return jsonify({
                'success': False,
                'error': prediction_result['error']
            }), 500
    
    except Exception as e:
        logger.error(f"Error in /predict endpoint: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({
            'success': False,
            'error': f'Internal server error: {str(e)}'
        }), 500

@app.route('/api/predict/batch', methods=['POST'])
def predict_batch():
    """
    Make predictions for multiple inputs
    
    Expected JSON input:
    {
        "predictions": [
            {"N": 50, "P": 40, "K": 30, ...},
            {"N": 60, "P": 50, "K": 40, ...}
        ]
    }
    """
    try:
        data = request.get_json()
        
        if data is None or 'predictions' not in data:
            return jsonify({
                'success': False,
                'error': 'Request body must contain "predictions" array'
            }), 400
        
        predictions_input = data['predictions']
        
        if not isinstance(predictions_input, list):
            return jsonify({
                'success': False,
                'error': 'predictions must be an array'
            }), 400
        
        logger.info(f"Batch prediction request for {len(predictions_input)} samples")
        
        results = []
        for i, input_data in enumerate(predictions_input):
            # Validate
            is_valid, validation_message = validate_input(input_data)
            if not is_valid:
                results.append({
                    'index': i,
                    'success': False,
                    'error': validation_message
                })
                continue
            
            # Predict
            prediction_result = make_prediction(input_data)
            if prediction_result['success']:
                results.append({
                    'index': i,
                    'success': True,
                    'prediction': {
                        'crop': prediction_result['predicted_crop'],
                        'crop_code': prediction_result['crop_code'],
                        'confidence_score': prediction_result['confidence_score']
                    }
                })
            else:
                results.append({
                    'index': i,
                    'success': False,
                    'error': prediction_result['error']
                })
        
        successful = sum(1 for r in results if r['success'])
        return jsonify({
            'success': True,
            'total_requests': len(predictions_input),
            'successful_predictions': successful,
            'failed_predictions': len(predictions_input) - successful,
            'results': results,
            'timestamp': datetime.now().isoformat()
        }), 200
    
    except Exception as e:
        logger.error(f"Error in /predict/batch endpoint: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({
            'success': False,
            'error': f'Internal server error: {str(e)}'
        }), 500

@app.route('/api/crops', methods=['GET'])
def get_crops():
    """Get list of all supported crops"""
    return jsonify({
        'success': True,
        'crops': crop_labels.tolist(),
        'total_crops': len(crop_labels)
    }), 200

@app.route('/', methods=['GET'])
def root():
    """Root endpoint with API documentation"""
    return jsonify({
        'service': 'Crop Yield Prediction API',
        'version': '1.0',
        'endpoints': {
            'GET /': 'This help message',
            'GET /api/health': 'Health check',
            'GET /api/info': 'Model and API information',
            'GET /api/crops': 'List of supported crops',
            'POST /api/predict': 'Make a single prediction',
            'POST /api/predict/batch': 'Make multiple predictions'
        },
        'documentation': 'See /api/info for detailed information',
        'example_request': {
            'url': 'POST /api/predict',
            'body': {
                'N': 50,
                'P': 40,
                'K': 30,
                'temperature': 25.0,
                'humidity': 75.0,
                'ph': 6.5,
                'rainfall': 100.0
            }
        }
    }), 200

# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({
        'success': False,
        'error': 'Endpoint not found',
        'available_endpoints': [
            '/api/health',
            '/api/info',
            '/api/crops',
            '/api/predict',
            '/api/predict/batch'
        ]
    }), 404

@app.errorhandler(405)
def method_not_allowed(error):
    """Handle 405 errors"""
    return jsonify({
        'success': False,
        'error': 'Method not allowed'
    }), 405

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    logger.error(f"Internal server error: {str(error)}")
    return jsonify({
        'success': False,
        'error': 'Internal server error'
    }), 500

# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    logger.info("=" * 80)
    logger.info("CROP YIELD PREDICTION API - FLASK SERVER")
    logger.info("=" * 80)
    logger.info(f"✓ Model loaded: {model_package['model_type']}")
    logger.info(f"✓ Crops available: {len(crop_labels)}")
    logger.info(f"✓ Features: {feature_names}")
    logger.info("=" * 80)
    logger.info("Starting Flask server on http://localhost:5000")
    logger.info("API Documentation: http://localhost:5000/api/info")
    logger.info("=" * 80)
    
    # Run Flask app
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=False,
        threaded=True
    )
