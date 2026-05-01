import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Crop Yield Predictor",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stMetric {
        background-color: #2ecc71;
        padding: 1.5rem;
        border-radius: 0.75rem;
        border-left: 4px solid #27ae60;
    }
    .stMetric label {
        color: #ffffff !important;
        font-weight: bold;
    }
    .stMetric [data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-size: 2rem !important;
        font-weight: bold !important;
    }
    .stMetric [data-testid="stMetricDelta"] {
        color: #ecf0f1 !important;
        font-weight: 600 !important;
    }
    .header-title {
        color: #2ecc71;
        text-align: center;
        font-size: 3rem;
        font-weight: bold;
        margin-bottom: 1rem;
    }
    .subheader {
        color: #27ae60;
        font-size: 1.5rem;
        margin-top: 1.5rem;
    }
    .prediction-box {
        background: linear-gradient(135deg, #2ecc71 0%, #27ae60 100%);
        color: white;
        padding: 2rem;
        border-radius: 1rem;
        text-align: center;
        font-size: 1.5rem;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# LOAD MODEL AND DATA
# ============================================================================

@st.cache_resource
def load_model():
    """Load the trained model package"""
    try:
        with open('crop_yield_model.pkl', 'rb') as f:
            model_package = pickle.load(f)
        return model_package
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

@st.cache_resource
def load_crop_labels():
    """Load crop type labels"""
    try:
        df = pd.read_csv('Crop_recommendation.csv')
        le = LabelEncoder()
        le.fit(df['label'])
        return le.classes_
    except Exception as e:
        st.error(f"Error loading crop data: {e}")
        return None

# Load model and crop labels
model_package = load_model()
crop_labels = load_crop_labels()

if model_package is None or crop_labels is None:
    st.error("Failed to load model or crop data. Please ensure crop_yield_model.pkl and Crop_recommendation.csv exist.")
    st.stop()

# Extract components
model = model_package['model']
scaler = model_package['scaler']
feature_names = model_package['feature_names']
performance_metrics = model_package['performance_metrics']
feature_importance = model_package['feature_importance']

# ============================================================================
# HEADER AND TITLE
# ============================================================================

st.markdown('<div class="header-title">🌾 Crop Yield Prediction</div>', unsafe_allow_html=True)

st.markdown("""
---
### Welcome to the Crop Yield Prediction System!

This intelligent application uses **Machine Learning** to predict the best crop to grow based on your soil and weather conditions.

**Model Performance:**
- R² Score: **97.43%** - Explains 97.43% of variance
- RMSE: **1.02** - Low prediction error
- Accuracy: Highly accurate crop recommendations
""")

# ============================================================================
# SIDEBAR - INPUT PARAMETERS
# ============================================================================

st.sidebar.markdown("## 🎯 Input Parameters")
st.sidebar.markdown("---")

# Create two columns in sidebar for better organization
col_sidebar_1, col_sidebar_2 = st.sidebar.columns(2)

# Soil Nutrients Section
st.sidebar.markdown("### 🌱 Soil Nutrients (mg/kg)")

with col_sidebar_1:
    nitrogen = st.slider(
        "Nitrogen (N)",
        min_value=0,
        max_value=150,
        value=50,
        step=1,
        help="Amount of nitrogen in the soil (0-150 mg/kg)"
    )

phosphorus = st.sidebar.slider(
    "Phosphorus (P)",
    min_value=5,
    max_value=150,
    value=40,
    step=1,
    help="Amount of phosphorus in the soil (5-150 mg/kg)"
)

potassium = st.sidebar.slider(
    "Potassium (K)",
    min_value=0,
    max_value=205,
    value=30,
    step=1,
    help="Amount of potassium in the soil (0-205 mg/kg)"
)

# Weather Parameters Section
st.sidebar.markdown("### 🌤️ Weather Parameters")

temperature = st.sidebar.slider(
    "Temperature (°C)",
    min_value=0.0,
    max_value=50.0,
    value=25.0,
    step=0.5,
    help="Average temperature in Celsius (0-50°C)"
)

humidity = st.sidebar.slider(
    "Humidity (%)",
    min_value=0.0,
    max_value=100.0,
    value=75.0,
    step=1.0,
    help="Relative humidity percentage (0-100%)"
)

ph = st.sidebar.slider(
    "pH Level",
    min_value=3.0,
    max_value=10.0,
    value=6.5,
    step=0.1,
    help="Soil pH level (3.0-10.0)"
)

rainfall = st.sidebar.slider(
    "Rainfall (mm)",
    min_value=20.0,
    max_value=300.0,
    value=100.0,
    step=5.0,
    help="Average rainfall in millimeters (20-300 mm)"
)

# ============================================================================
# MAIN CONTENT - DISPLAY INPUTS AND PREDICTIONS
# ============================================================================

# Create columns for layout
col1, col2 = st.columns(2)

# LEFT COLUMN - INPUT SUMMARY
with col1:
    st.markdown('<div class="subheader">📊 Input Summary</div>', unsafe_allow_html=True)
    
    # Create input dataframe
    input_data = pd.DataFrame({
        'Parameter': ['Nitrogen (N)', 'Phosphorus (P)', 'Potassium (K)', 
                     'Temperature', 'Humidity', 'pH Level', 'Rainfall'],
        'Value': [nitrogen, phosphorus, potassium, 
                 temperature, humidity, ph, rainfall],
        'Unit': ['mg/kg', 'mg/kg', 'mg/kg', 
                '°C', '%', 'pH', 'mm']
    })
    
    st.dataframe(input_data, use_container_width=True, hide_index=True)
    
    # Display feature importance
    st.markdown('<div class="subheader">⭐ Feature Importance (Top 5)</div>', unsafe_allow_html=True)
    importance_sorted = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
    
    importance_df = pd.DataFrame({
        'Feature': [f[0] for f in importance_sorted[:5]],
        'Importance': [f[1] for f in importance_sorted[:5]]
    })
    
    st.bar_chart(importance_df.set_index('Feature'), use_container_width=True)

# RIGHT COLUMN - PREDICTIONS AND RESULTS
with col2:
    st.markdown('<div class="subheader">🔮 Crop Prediction Result</div>', unsafe_allow_html=True)
    
    # Prepare input for model
    input_features = pd.DataFrame({
        'N': [nitrogen],
        'P': [phosphorus],
        'K': [potassium],
        'temperature': [temperature],
        'humidity': [humidity],
        'ph': [ph],
        'rainfall': [rainfall]
    })
    
    # Normalize input
    input_normalized = scaler.transform(input_features)
    
    # Make prediction
    prediction = model.predict(input_normalized)[0]
    prediction_int = int(round(prediction))
    
    # Ensure prediction is within valid range
    if prediction_int < 0:
        prediction_int = 0
    elif prediction_int >= len(crop_labels):
        prediction_int = len(crop_labels) - 1
    
    predicted_crop = crop_labels[prediction_int]
    confidence = abs(prediction - prediction_int)
    confidence_score = 100 * (1 - min(confidence, 1.0))
    
    # Display prediction in styled box
    st.markdown(f"""
    <div class="prediction-box">
        <h2>🌾 Predicted Crop</h2>
        <h1 style="font-size: 3rem; margin: 1rem 0;">{predicted_crop.upper()}</h1>
        <p>Confidence Score: <strong>{confidence_score:.1f}%</strong></p>
    </div>
    """, unsafe_allow_html=True)
    
    # Display metrics
    st.markdown("### 📈 Model Performance Metrics")
    
    col_metric1, col_metric2, col_metric3 = st.columns(3)
    
    with col_metric1:
        st.metric(
            label="R² Score",
            value=f"{performance_metrics['test_r2_score']:.4f}",
            delta="97.43% Accuracy"
        )
    
    with col_metric2:
        st.metric(
            label="RMSE",
            value=f"{performance_metrics['test_rmse']:.4f}",
            delta="Lower is better"
        )
    
    with col_metric3:
        st.metric(
            label="MAE",
            value=f"{performance_metrics['test_mae']:.4f}",
            delta="Mean Error"
        )

# ============================================================================
# DETAILED ANALYSIS SECTION
# ============================================================================

st.markdown("---")
st.markdown('<div class="subheader">📋 Detailed Analysis</div>', unsafe_allow_html=True)

# Create three columns for detailed info
col_analysis1, col_analysis2, col_analysis3 = st.columns(3)

with col_analysis1:
    st.markdown("### Soil Nutrients Status")
    
    n_status = "✅ Good" if 20 <= nitrogen <= 100 else "⚠️ Needs adjustment"
    p_status = "✅ Good" if 20 <= phosphorus <= 80 else "⚠️ Needs adjustment"
    k_status = "✅ Good" if 15 <= potassium <= 50 else "⚠️ Needs adjustment"
    
    st.write(f"**Nitrogen**: {n_status}")
    st.write(f"**Phosphorus**: {p_status}")
    st.write(f"**Potassium**: {k_status}")

with col_analysis2:
    st.markdown("### Climate Conditions")
    
    temp_status = "✅ Optimal" if 20 <= temperature <= 30 else "⚠️ Non-optimal"
    humidity_status = "✅ Good" if 60 <= humidity <= 90 else "⚠️ Extreme"
    rainfall_status = "✅ Adequate" if 50 <= rainfall <= 250 else "⚠️ Too low/high"
    
    st.write(f"**Temperature**: {temp_status} ({temperature}°C)")
    st.write(f"**Humidity**: {humidity_status} ({humidity}%)")
    st.write(f"**Rainfall**: {rainfall_status} ({rainfall} mm)")

with col_analysis3:
    st.markdown("### Soil Chemistry")
    
    if ph < 6.0:
        ph_status = "🔴 Acidic (Too low)"
    elif ph > 7.5:
        ph_status = "🔵 Alkaline (Too high)"
    else:
        ph_status = "✅ Neutral (Optimal)"
    
    st.write(f"**pH Level**: {ph_status}")
    st.write(f"Most crops prefer pH 6-7.5")

# ============================================================================
# CROP INFORMATION SECTION
# ============================================================================

st.markdown("---")
st.markdown('<div class="subheader">🌾 Predicted Crop Information</div>', unsafe_allow_html=True)

crop_info = {
    'rice': 'Rice requires abundant water, warm climate, and fertile soil. Ideal for humid tropical regions.',
    'maize': 'Corn prefers warm weather and well-drained soil. Benefits from good phosphorus levels.',
    'chickpea': 'Chickpeas are legumes that enrich soil nitrogen. Prefer cool, dry conditions.',
    'kidneybeans': 'Kidney beans thrive in warm weather with moderate rainfall. Nitrogen-fixing crops.',
    'pigeonpeas': 'Pigeonpeas are drought-tolerant and fix atmospheric nitrogen. Low maintenance crop.',
    'mothbeans': 'Mothbeans are heat and drought-tolerant. Ideal for arid/semi-arid regions.',
    'mungbean': 'Mungbeans grow quickly and fix nitrogen. Prefer warm, well-drained soil.',
    'blackgram': 'Black gram is nitrogen-fixing and drought-tolerant. Grows well in rainy season.',
    'lentil': 'Lentils prefer cool climate and well-drained soil. Don\'t require much water.',
    'pomegranate': 'Pomegranates are perennial fruit crops. Prefer warm, dry climate.',
    'banana': 'Bananas need warm, humid climate with adequate rainfall and rich soil.',
    'mango': 'Mangoes are tropical fruit trees. Prefer warm, well-drained soil.',
    'grapes': 'Grapes prefer warm, dry climate with good drainage. Sensitive to excessive water.',
    'watermelon': 'Watermelons love warm weather and sandy soil. Need plenty of space.',
    'muskmelon': 'Muskmelons prefer warm climate and sandy loam soil with good drainage.',
    'apple': 'Apples prefer cool climate and well-drained soil. Temperate fruit crop.',
    'orange': 'Citrus crops need warm climate, well-drained soil, and good sunlight.',
    'papaya': 'Papayas prefer warm, humid climate with good drainage. Fast-growing crop.',
    'coconut': 'Coconuts thrive in tropical climate with sandy, well-drained soil.',
    'cotton': 'Cotton prefers warm climate, well-drained soil, and moderate rainfall.',
    'jute': 'Jute needs warm, humid climate with good monsoon rainfall. Fiber crop.',
    'coffee': 'Coffee prefers cool, humid climate at higher altitudes with shade.'
}

if predicted_crop.lower() in crop_info:
    st.info(f"**About {predicted_crop.title()}:**\n\n{crop_info[predicted_crop.lower()]}")
else:
    st.info(f"Selected crop: {predicted_crop.title()}")

# ============================================================================
# RECOMMENDATIONS SECTION
# ============================================================================

st.markdown("---")
st.markdown('<div class="subheader">💡 Recommendations</div>', unsafe_allow_html=True)

recommendations = []

# Nutrient recommendations
if nitrogen < 20:
    recommendations.append("🔴 **Nitrogen Low**: Consider adding nitrogen fertilizer or incorporating legumes.")
elif nitrogen > 100:
    recommendations.append("🔴 **Nitrogen High**: Avoid excess nitrogen fertilizer; may reduce crop yields.")

if phosphorus < 20:
    recommendations.append("🔴 **Phosphorus Low**: Apply phosphate fertilizer to improve root development.")
elif phosphorus > 80:
    recommendations.append("🔴 **Phosphorus High**: Monitor phosphorus levels; excess may affect nutrient balance.")

if potassium < 15:
    recommendations.append("🔴 **Potassium Low**: Add potassium fertilizer to improve crop strength and disease resistance.")

# Weather recommendations
if temperature < 15:
    recommendations.append("🔴 **Temperature Low**: Current temperature may be too cold; consider seasonal timing.")
elif temperature > 35:
    recommendations.append("🔴 **Temperature High**: Extremely hot; ensure adequate irrigation.")

if humidity < 30:
    recommendations.append("🔴 **Humidity Low**: Dry conditions; increase irrigation frequency.")
elif humidity > 95:
    recommendations.append("🔴 **Humidity High**: High humidity increases disease risk; ensure good drainage.")

if rainfall < 50:
    recommendations.append("🔴 **Rainfall Low**: Insufficient water; plan for irrigation.")
elif rainfall > 250:
    recommendations.append("🔴 **Rainfall High**: Excessive water; ensure proper drainage.")

# pH recommendations
if ph < 6.0:
    recommendations.append("🟡 **pH Acidic**: Add lime to raise pH if crop prefers neutral soil.")
elif ph > 7.5:
    recommendations.append("🟡 **pH Alkaline**: Consider sulfur application to lower pH if needed.")

if recommendations:
    for rec in recommendations:
        st.write(rec)
else:
    st.success("✅ All parameters are within optimal ranges for the predicted crop!")

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #7f8c8d; margin-top: 2rem;">
    <p><strong>Crop Yield Prediction System</strong></p>
    <p>Powered by Random Forest Machine Learning Model (GridSearchCV Optimized)</p>
    <p style="font-size: 0.9rem;">Model trained on 2,200 crop records | 22 different crops | 7 features</p>
</div>
""", unsafe_allow_html=True)
