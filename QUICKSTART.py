#!/usr/bin/env python
"""
Quick Start Guide for Running the Streamlit Web App
This script provides instructions for launching the crop yield prediction app
"""

import sys
import os

print("=" * 90)
print(" " * 20 + "🌾 CROP YIELD PREDICTION WEB APP - QUICK START GUIDE 🌾")
print("=" * 90)

print("""
╔══════════════════════════════════════════════════════════════════════════════════════╗
│                           📋 WHAT IS THIS APP?                                      │
╚══════════════════════════════════════════════════════════════════════════════════════╝

A sophisticated web application for predicting the best crop to grow based on:
  • Soil nutrients: Nitrogen (N), Phosphorus (P), Potassium (K)
  • Weather conditions: Temperature, Humidity, pH Level, Rainfall

The app uses a machine learning model trained on 2,200 crop records with 97.43% accuracy!

╔══════════════════════════════════════════════════════════════════════════════════════╗
│                          🚀 HOW TO RUN THE APP                                      │
╚══════════════════════════════════════════════════════════════════════════════════════╝

OPTION 1: Direct Streamlit Command
─────────────────────────────────────────────────────────────────────────────────────
Run this command in your terminal:
    
    streamlit run app.py

OPTION 2: Using Python Module
─────────────────────────────────────────────────────────────────────────────────────
    
    python -m streamlit run app.py

OPTION 3: With Virtual Environment (Recommended)
─────────────────────────────────────────────────────────────────────────────────────
1. Activate virtual environment:
       .venv\\Scripts\\activate

2. Run the app:
       streamlit run app.py

╔══════════════════════════════════════════════════════════════════════════════════════╗
│                        📱 ACCESSING THE WEB APP                                     │
╚══════════════════════════════════════════════════════════════════════════════════════╝

Once you run the command above:
  
  • The app will automatically open in your default browser
  • If not, manually navigate to: http://localhost:8501
  • The app will display the interface with sliders and input fields

╔══════════════════════════════════════════════════════════════════════════════════════╗
│                        🎯 USING THE APPLICATION                                     │
╚══════════════════════════════════════════════════════════════════════════════════════╝

Left Sidebar (Input Parameters):
─────────────────────────────────────────────────────────────────────────────────────
  • Use sliders to adjust soil nutrients (N, P, K)
  • Set weather parameters (temperature, humidity, pH, rainfall)
  • Predictions update instantly as you change values

Main Content Area:
─────────────────────────────────────────────────────────────────────────────────────
  • View input summary and feature importance
  • See the predicted crop in a large highlighted box
  • Check model performance metrics
  • Read detailed analysis of your soil and climate conditions
  • Get recommendations for parameter adjustments

╔══════════════════════════════════════════════════════════════════════════════════════╗
│                      📊 EXAMPLE INPUTS & PREDICTIONS                               │
╚══════════════════════════════════════════════════════════════════════════════════════╝

Example 1: RICE FARMING
───────────────────────────────────────────────────────────────────────────────────────
  Nitrogen (N):     80 mg/kg          |  Expected Crop:  RICE
  Phosphorus (P):   60 mg/kg          |  Confidence:     High
  Potassium (K):    40 mg/kg          |
  Temperature:      28°C              |  Why Rice?
  Humidity:         85%               |  • Needs warm, humid climate
  pH Level:         6.5               |  • Requires abundant water
  Rainfall:         200 mm            |  • Prefers fertile soil


Example 2: COTTON FARMING
───────────────────────────────────────────────────────────────────────────────────────
  Nitrogen (N):     100 mg/kg         |  Expected Crop:  COTTON
  Phosphorus (P):   50 mg/kg          |  Confidence:     High
  Potassium (K):    30 mg/kg          |
  Temperature:      30°C              |  Why Cotton?
  Humidity:         70%               |  • Prefers warm climate
  pH Level:         6.8               |  • Well-drained soil needed
  Rainfall:         80 mm             |  • Moderate rainfall


Example 3: COFFEE PLANTATION
───────────────────────────────────────────────────────────────────────────────────────
  Nitrogen (N):     60 mg/kg          |  Expected Crop:  COFFEE
  Phosphorus (P):   40 mg/kg          |  Confidence:     High
  Potassium (K):    35 mg/kg          |
  Temperature:      15°C              |  Why Coffee?
  Humidity:         80%               |  • Prefers cool, humid climate
  pH Level:         5.5               |  • Higher altitude suitable
  Rainfall:         250 mm            |  • High rainfall needed


╔══════════════════════════════════════════════════════════════════════════════════════╗
│                      ⚙️ SYSTEM REQUIREMENTS & SETUP                                 │
╚══════════════════════════════════════════════════════════════════════════════════════╝

✓ Python 3.8+ installed
✓ Virtual environment created (.venv)
✓ Dependencies installed:
  • streamlit (1.57.0)
  • pandas (2.1.4)
  • scikit-learn (1.3.2)
  • numpy (1.26.2)

To install missing dependencies:
  pip install -r requirements.txt

╔══════════════════════════════════════════════════════════════════════════════════════╗
│                      🔧 TROUBLESHOOTING                                             │
╚══════════════════════════════════════════════════════════════════════════════════════╝

Issue: "Command 'streamlit' not found"
Solution: Use full path: python -m streamlit run app.py

Issue: "Port 8501 already in use"
Solution: Use different port: streamlit run app.py --server.port 8502

Issue: "Model not found error"
Solution: Ensure crop_yield_model.pkl is in the same directory as app.py

Issue: "Module not found"
Solution: Activate virtual environment and install requirements:
  .venv\\Scripts\\activate
  pip install -r requirements.txt

╔══════════════════════════════════════════════════════════════════════════════════════╗
│                      📁 FILES IN THIS PROJECT                                       │
╚══════════════════════════════════════════════════════════════════════════════════════╝

Core Application Files:
  ✓ app.py                          - Main Streamlit web application
  ✓ crop_yield_model.pkl            - Trained Random Forest model with scaler
  ✓ Crop_recommendation.csv         - Original training dataset

Documentation & Guides:
  ✓ STREAMLIT_APP_GUIDE.md          - Comprehensive user guide
  ✓ MODEL_USAGE_GUIDE.txt           - Programmatic API guide
  ✓ requirements.txt                - Python dependencies list

Utility Scripts:
  ✓ verify_app.py                   - Verification script to test setup
  ✓ QUICKSTART.py                   - This file (quick start guide)

Data Processing Scripts:
  ✓ crop_analysis.py                - Initial data exploration
  ✓ data_preprocessing.py           - Data cleaning and preprocessing
  ✓ visualizations.py               - Data visualization and analysis
  ✓ train_models.py                 - Model training and comparison
  ✓ compare_models.py               - Detailed model comparison
  ✓ hyperparameter_tuning.py        - GridSearchCV optimization
  ✓ save_load_model.py              - Model serialization

╔══════════════════════════════════════════════════════════════════════════════════════╗
│                      ✨ KEY FEATURES OF THE WEB APP                                 │
╚══════════════════════════════════════════════════════════════════════════════════════╝

✓ Interactive Sliders        - Real-time adjustment of all parameters
✓ Instant Predictions        - ML model predicts as you type/slide
✓ Beautiful UI               - Professional design with green theme
✓ Feature Importance Chart   - Visualize which factors matter most
✓ Performance Metrics        - Real-time display of model accuracy
✓ Detailed Analysis          - Soil and climate condition assessment
✓ Smart Recommendations      - Personalized suggestions based on inputs
✓ Crop Information           - Details about recommended crop
✓ Responsive Design          - Works on different screen sizes

╔══════════════════════════════════════════════════════════════════════════════════════╗
│                      📊 MODEL PERFORMANCE                                           │
╚══════════════════════════════════════════════════════════════════════════════════════╝

Training Data:     2,200 records      |  Crops Supported:    22 varieties
Features:         7 parameters        |  R² Score:           97.43%
Optimization:     GridSearchCV        |  Cross-Val R²:       97.33%
Algorithm:        Random Forest       |  RMSE:               1.0164

Top 3 Important Features:
  1. Potassium (K)                    - 22.98% importance
  2. Phosphorus (P)                   - 19.27% importance
  3. Rainfall                         - 18.78% importance

╔══════════════════════════════════════════════════════════════════════════════════════╗
│                      🎓 LEARNING RESOURCES                                          │
╚══════════════════════════════════════════════════════════════════════════════════════╝

Streamlit Documentation: https://docs.streamlit.io
scikit-learn Docs:       https://scikit-learn.org
Pandas Guide:            https://pandas.pydata.org/docs
NumPy Reference:         https://numpy.org/doc

╔══════════════════════════════════════════════════════════════════════════════════════╗
│                      🎉 YOU'RE ALL SET!                                             │
╚══════════════════════════════════════════════════════════════════════════════════════╝

Ready to use the Crop Yield Prediction Web App? 

Just run:
    streamlit run app.py

And start predicting crops! 🌾

For detailed information, see:
    • STREAMLIT_APP_GUIDE.md (comprehensive guide)
    • MODEL_USAGE_GUIDE.txt (programmatic usage)

Happy Predicting! 🌱

═══════════════════════════════════════════════════════════════════════════════════════════════════
""")

# Check if verification script exists
if os.path.exists('verify_app.py'):
    print("\n💡 Tip: Run 'python verify_app.py' to verify everything is set up correctly!")

print("═══════════════════════════════════════════════════════════════════════════════════════════════════")
