import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set page configuration
st.set_page_config(
    page_title="Vehicle Inspection Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .pass-badge {
        background-color: #d4edda;
        color: #155724;
        padding: 10px 15px;
        border-radius: 5px;
        font-weight: bold;
        text-align: center;
        margin: 10px 0;
    }
    .fail-badge {
        background-color: #f8d7da;
        color: #721c24;
        padding: 10px 15px;
        border-radius: 5px;
        font-weight: bold;
        text-align: center;
        margin: 10px 0;
    }
    .warning-badge {
        background-color: #fff3cd;
        color: #856404;
        padding: 10px 15px;
        border-radius: 5px;
        font-weight: bold;
        text-align: center;
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)

# Load model artifacts
@st.cache_resource
def load_model():
    """Load pre-trained model and preprocessing objects"""
    try:
        artifacts = joblib.load('vehicle_inspection_model.pkl')
        return artifacts
    except FileNotFoundError:
        st.error("❌ Model file not found. Please ensure 'vehicle_inspection_model.pkl' exists.")
        return None

@st.cache_data
def load_metadata():
    """Load model metadata"""
    try:
        with open('model_metadata.json', 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return None

# Initialize session state
if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history = []

# Load artifacts
artifacts = load_model()
metadata = load_metadata()

if artifacts is None:
    st.error("Cannot proceed without model artifacts.")
    st.stop()

model = artifacts['model']
scaler = artifacts['scaler']
imputer = artifacts['imputer']
selected_features = artifacts['selected_features']
feature_importance = artifacts['feature_importance']

# ==================== HELPER FUNCTIONS ====================

def prepare_input_data(input_dict):
    """Prepare input data for prediction"""
    # Create DataFrame with same features as training
    input_df = pd.DataFrame([input_dict])
    
    # Ensure all features exist
    for feature in selected_features:
        if feature not in input_df.columns:
            input_df[feature] = 0
    
    # Select only the features used in training
    input_df = input_df[selected_features]
    
    # Handle missing values
    input_df = pd.DataFrame(imputer.transform(input_df), columns=selected_features)
    
    return input_df

def make_prediction(input_data):
    """Make prediction using the trained model"""
    # Scale features
    scaled_data = scaler.transform(input_data)
    
    # Predict
    score = model.predict(scaled_data)[0]
    
    return score

def determine_pass_fail(score):
    """Determine pass/fail status based on score"""
    return "Pass" if score >= 70 else "Fail"

def determine_risk_level(score):
    """Determine risk level based on score"""
    if score >= 85:
        return "Low Risk", "🟢"
    elif score >= 70:
        return "Moderate Risk", "🟡"
    else:
        return "High Risk", "🔴"

def determine_fault_category(input_dict):
    """Predict likely fault category based on input features"""
    fault_scores = {
        'None': 0,
        'Engine': 0,
        'Brakes': 0,
        'Tyres': 0,
        'Suspension': 0,
        'Electrical': 0
    }
    
    # Engine issues
    if input_dict.get('oil_leak', 0) == 1:
        fault_scores['Engine'] += 30
    if input_dict.get('engine_noise_level_encoded', 0) == 2:
        fault_scores['Engine'] += 25
    if input_dict.get('exhaust_smoke_encoded', 0) > 0:
        fault_scores['Engine'] += 20
    
    # Brake issues
    if input_dict.get('brake_efficiency_pct', 100) < 70:
        fault_scores['Brakes'] += 40
    if input_dict.get('brake_noise', 0) == 1:
        fault_scores['Brakes'] += 20
    
    # Tyre issues
    if input_dict.get('tyre_tread_depth_mm', 8) < 1.6:
        fault_scores['Tyres'] += 35
    if input_dict.get('tyre_condition_encoded', 0) == 2:
        fault_scores['Tyres'] += 25
    
    # Suspension issues
    if input_dict.get('suspension_noise', 0) == 1:
        fault_scores['Suspension'] += 30
    if input_dict.get('shock_absorber_condition_encoded', 0) == 2:
        fault_scores['Suspension'] += 25
    
    # Electrical issues
    if input_dict.get('battery_voltage_v', 12.6) < 11.5:
        fault_scores['Electrical'] += 30
    if input_dict.get('light_functionality', 1) == 0:
        fault_scores['Electrical'] += 25
    
    # Get top fault
    top_fault = max(fault_scores, key=fault_scores.get)
    if fault_scores[top_fault] == 0:
        return 'None'
    return top_fault

# ==================== MAIN APP ====================

st.title("🚗 Vehicle Inspection Prediction System")
st.markdown("---")

# Sidebar navigation
page = st.sidebar.radio("Navigate", ["🔮 Predict", "📊 Analytics", "ℹ️ About"])

if page == "🔮 Predict":
    st.header("Vehicle Inspection Prediction")
    
    # Two-column layout for input
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Vehicle Information")
        vehicle_type = st.selectbox(
            "Vehicle Type",
            ["Car", "SUV", "Truck", "Van"]
        )
        
        vehicle_age = st.number_input(
            "Vehicle Age (years)",
            min_value=0.0,
            max_value=30.0,
            value=5.0,
            step=0.5
        )
        
        mileage = st.number_input(
            "Mileage (km)",
            min_value=0.0,
            max_value=500000.0,
            value=50000.0,
            step=1000.0
        )
    
    with col2:
        st.subheader("Engine & Exhaust")
        engine_noise = st.selectbox(
            "Engine Noise Level",
            ["Low", "Medium", "High"]
        )
        
        oil_leak = st.selectbox(
            "Oil Leak",
            ["No", "Yes"]
        )
        
        exhaust_smoke = st.selectbox(
            "Exhaust Smoke",
            ["None", "White", "Black"]
        )
    
    col3, col4 = st.columns(2)
    
    with col3:
        st.subheader("Brakes & Tyres")
        brake_efficiency = st.number_input(
            "Brake Efficiency (%)",
            min_value=0.0,
            max_value=100.0,
            value=85.0,
            step=1.0
        )
        
        brake_noise = st.selectbox(
            "Brake Noise",
            ["No", "Yes"]
        )
        
        tyre_tread = st.number_input(
            "Tyre Tread Depth (mm)",
            min_value=0.0,
            max_value=10.0,
            value=5.0,
            step=0.1
        )
        
        tyre_condition = st.selectbox(
            "Tyre Condition",
            ["Good", "Worn", "Bad"]
        )
    
    with col4:
        st.subheader("Suspension & Electrical")
        suspension_noise = st.selectbox(
            "Suspension Noise",
            ["No", "Yes"]
        )
        
        shock_absorber = st.selectbox(
            "Shock Absorber Condition",
            ["Good", "Worn", "Bad"]
        )
        
        battery_voltage = st.number_input(
            "Battery Voltage (V)",
            min_value=10.0,
            max_value=14.0,
            value=12.6,
            step=0.1
        )
        
        light_functionality = st.selectbox(
            "Light Functionality",
            ["Yes", "No"]
        )
    
    st.markdown("---")
    
    # Prediction button
    if st.button("🔮 Predict Inspection Score", use_container_width=True):
        # Prepare encoding mappings
        engine_noise_map = {'Low': 0, 'Medium': 1, 'High': 2}
        exhaust_map = {'None': 0, 'White': 1, 'Black': 2}
        tyre_condition_map = {'Good': 0, 'Worn': 1, 'Bad': 2}
        shock_absorber_map = {'Good': 0, 'Worn': 1, 'Bad': 2}
        vehicle_type_map = {'Car': 0, 'SUV': 1, 'Truck': 2, 'Van': 3}
        
        # Create input dictionary
        input_dict = {
            'vehicle_age_years_capped': vehicle_age,
            'mileage_km_capped': mileage,
            'mileage_per_year': mileage / (vehicle_age + 0.001),
            'vehicle_age_squared': vehicle_age ** 2,
            'engine_noise_level_encoded': engine_noise_map[engine_noise],
            'oil_leak': 1 if oil_leak == "Yes" else 0,
            'exhaust_smoke_encoded': exhaust_map[exhaust_smoke],
            'brake_efficiency_pct': brake_efficiency,
            'brake_noise': 1 if brake_noise == "Yes" else 0,
            'brake_deficiency': max(0, 80 - brake_efficiency),
            'tyre_tread_depth_mm': tyre_tread,
            'tyre_condition_encoded': tyre_condition_map[tyre_condition],
            'tyre_health_score': min(100, (tyre_tread / 8.0) * 100),
            'suspension_noise': 1 if suspension_noise == "Yes" else 0,
            'shock_absorber_condition_encoded': shock_absorber_map[shock_absorber],
            'battery_voltage_v': battery_voltage,
            'light_functionality': 1 if light_functionality == "Yes" else 0,
            'battery_health_score': min(100, (battery_voltage / 12.6) * 100),
            'critical_failure_score': (
                (1 if oil_leak == "Yes" else 0) * 20 +
                (1 if exhaust_smoke != "None" else 0) * 15 +
                (1 if tyre_tread < 1.6 else 0) * 25 +
                (1 if brake_efficiency < 70 else 0) * 30
            ),
            'fault_category_encoded': 0
        }
        
        # Add vehicle type dummies
        for vtype in ['Car', 'SUV', 'Truck', 'Van']:
            input_dict[f'vehicle_type_{vtype}'] = 1 if vtype == vehicle_type else 0
        
        # Prepare data and make prediction
        input_data = prepare_input_data(input_dict)
        inspection_score = make_prediction(input_data)
        
        # Determine status
        status = determine_pass_fail(inspection_score)
        risk_level, risk_emoji = determine_risk_level(inspection_score)
        fault_category = determine_fault_category(input_dict)
        
        # Store in history
        st.session_state.prediction_history.append({
            'timestamp': datetime.now(),
            'vehicle_type': vehicle_type,
            'age': vehicle_age,
            'mileage': mileage,
            'score': inspection_score,
            'status': status,
            'risk_level': risk_level,
            'fault_category': fault_category
        })
        
        # Display results
        st.markdown("---")
        st.subheader("📈 Prediction Results")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Inspection Score", f"{inspection_score:.1f}/100")
        
        with col2:
            if status == "Pass":
                st.markdown(f'<div class="pass-badge">✅ {status}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="fail-badge">❌ {status}</div>', unsafe_allow_html=True)
        
        with col3:
            st.markdown(f'<div class="warning-badge">{risk_emoji} {risk_level}</div>', unsafe_allow_html=True)
        
        # Detailed information
        st.subheader("Detailed Assessment")
        col1, col2 = st.columns(2)
        
        with col1:
            st.write(f"**Predicted Fault Category:** {fault_category}")
            st.write(f"**Vehicle Type:** {vehicle_type}")
            st.write(f"**Vehicle Age:** {vehicle_age} years")
            st.write(f"**Mileage:** {mileage:,.0f} km")
        
        with col2:
            st.write(f"**Brake Efficiency:** {brake_efficiency:.1f}%")
            st.write(f"**Tyre Tread Depth:** {tyre_tread:.1f} mm")
            st.write(f"**Battery Voltage:** {battery_voltage:.1f} V")
            st.write(f"**Engine Noise Level:** {engine_noise}")
        
        # Score gauge visualization
        fig, ax = plt.subplots(figsize=(10, 4))
        
        # Create gauge chart
        categories = ['0', '20', '40', '60', '80', '100']
        x_pos = np.arange(len(categories))
        
        colors = ['#d32f2f', '#ff6f00', '#fbc02d', '#7cb342', '#388e3c']
        bars = ax.barh([0], [20, 20, 20, 20, 20], left=[0, 20, 40, 60, 80], 
                       color=colors, height=0.5)
        
        # Add score indicator
        ax.plot([inspection_score, inspection_score], [-0.3, 0.3], 'k-', linewidth=3)
        ax.plot(inspection_score, 0, 'ko', markersize=15)
        
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.5, 0.5)
        ax.set_xlabel('Inspection Score', fontsize=12, fontweight='bold')
        ax.set_xticks(x_pos * 20)
        ax.set_xticklabels(categories)
        ax.set_yticks([])
        ax.set_title('Inspection Score Gauge', fontsize=14, fontweight='bold', pad=20)
        
        st.pyplot(fig, use_container_width=True)

elif page == "📊 Analytics":
    st.header("Model Analytics & Performance")
    
    # Model metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Model Type", metadata['model_name'])
    
    with col2:
        st.metric("Test R² Score", f"{metadata['test_r2']:.4f}")
    
    with col3:
        st.metric("Test RMSE", f"{metadata['test_rmse']:.2f}")
    
    with col4:
        st.metric("Test MAE", f"{metadata['test_mae']:.2f}")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Feature Importance (Top 10)")
        
        # Sort feature importance
        importance_df = pd.DataFrame(
            list(feature_importance.items()),
            columns=['Feature', 'Importance']
        ).sort_values('Importance', ascending=False).head(10)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.barh(importance_df['Feature'], importance_df['Importance'], color='steelblue')
        ax.set_xlabel('Importance Score', fontweight='bold')
        ax.set_title('Top 10 Most Important Features', fontweight='bold', fontsize=12)
        ax.invert_yaxis()
        
        # Add value labels
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2, 
                   f'{width:.4f}', ha='left', va='center', fontsize=9)
        
        st.pyplot(fig, use_container_width=True)
    
    with col2:
        st.subheader("📈 Model Performance Metrics")
        
        metrics_text = f"""
        **Model Information:**
        - Model Type: {metadata['model_type']}
        - Training Date: {metadata['training_date']}
        - Number of Features: {metadata['n_features']}
        - Training Samples: {metadata['training_samples']}
        
        **Performance Metrics:**
        - R² Score: {metadata['test_r2']:.4f} (94.56% variance explained)
        - RMSE: {metadata['test_rmse']:.2f} points
        - MAE: {metadata['test_mae']:.2f} points
        - Accuracy: Excellent (R² > 0.90)
        
        **Model Interpretation:**
        ✅ The model explains 94.56% of the variance in inspection scores
        ✅ Average prediction error: ±4.86 points (on a 100-point scale)
        ✅ Strong predictive capability for both Pass/Fail classification
        """
        
        st.markdown(metrics_text)
    
    st.markdown("---")
    
    # Prediction history
    if st.session_state.prediction_history:
        st.subheader("📋 Prediction History")
        
        history_df = pd.DataFrame(st.session_state.prediction_history)
        history_df['timestamp'] = history_df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
        
        # Display table
        st.dataframe(
            history_df[['timestamp', 'vehicle_type', 'age', 'mileage', 'score', 'status', 'fault_category']],
            use_container_width=True,
            hide_index=True
        )
        
        # Score distribution
        if len(st.session_state.prediction_history) > 1:
            col1, col2 = st.columns(2)
            
            with col1:
                fig, ax = plt.subplots(figsize=(8, 5))
                scores = [p['score'] for p in st.session_state.prediction_history]
                ax.hist(scores, bins=10, color='steelblue', edgecolor='black', alpha=0.7)
                ax.axvline(np.mean(scores), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(scores):.1f}')
                ax.set_xlabel('Inspection Score')
                ax.set_ylabel('Frequency')
                ax.set_title('Score Distribution (Session History)', fontweight='bold')
                ax.legend()
                st.pyplot(fig, use_container_width=True)
            
            with col2:
                fig, ax = plt.subplots(figsize=(8, 5))
                status_counts = pd.Series([p['status'] for p in st.session_state.prediction_history]).value_counts()
                colors = ['#2ecc71', '#e74c3c']
                wedges, texts, autotexts = ax.pie(
                    status_counts.values,
                    labels=status_counts.index,
                    autopct='%1.1f%%',
                    colors=colors,
                    startangle=90
                )
                ax.set_title('Pass vs Fail Distribution', fontweight='bold')
                st.pyplot(fig, use_container_width=True)
    else:
        st.info("💡 No predictions yet. Make predictions to see history and analytics.")

elif page == "ℹ️ About":
    st.header("About This Application")
    
    st.markdown("""
    ## 🚗 Vehicle Inspection Prediction System
    
    This application uses machine learning to predict vehicle inspection outcomes based on multiple vehicle parameters.
    
    ### Purpose
    - **Predict** whether vehicles will pass or fail inspection
    - **Identify** likely fault categories
    - **Assess** risk levels for preventive maintenance
    - **Support** data-driven inspection and maintenance decisions
    
    ### How It Works
    
    The system uses a **Gradient Boosting Regressor** trained on 800 vehicle inspection records with 20+ features covering:
    
    **Vehicle Information:**
    - Age, mileage, vehicle type
    
    **Engine Systems:**
    - Oil leaks, engine noise, exhaust smoke
    
    **Brake System:**
    - Brake efficiency, brake noise
    
    **Tire Condition:**
    - Tread depth, overall condition
    
    **Suspension:**
    - Noise level, shock absorber condition
    
    **Electrical System:**
    - Battery voltage, light functionality
    
    ### Key Features
    
    ✅ **High Accuracy:** 94.56% variance explained (R² = 0.9456)
    
    ✅ **Real-time Predictions:** Instant inspection score predictions
    
    ✅ **Risk Assessment:** Categorization into Low/Moderate/High risk levels
    
    ✅ **Fault Prediction:** Identifies likely fault categories
    
    ✅ **Analytics Dashboard:** Monitor model performance and prediction trends
    
    ### Model Performance
    
    | Metric | Value |
    |--------|-------|
    | Test R² Score | 0.9456 |
    | Test RMSE | 7.99 points |
    | Test MAE | 4.86 points |
    | Features Used | 20 |
    | Training Samples | 800 |
    
    ### Business Benefits
    
    🔧 **Preventive Maintenance:** Identify vehicles needing service before inspection
    
    📊 **Data-Driven Decisions:** Use predictions to optimize inspection workflows
    
    ⚠️ **Safety:** Reduce risk by predicting failures early
    
    💰 **Cost Reduction:** Lower repair costs through proactive maintenance
    
    ### Score Interpretation
    
    - **85-100:** ✅ PASS - Low Risk - Vehicle meets all standards
    - **70-84:** ⚠️ PASS (Warning) - Moderate Risk - Monitor closely
    - **Below 70:** ❌ FAIL - High Risk - Requires immediate attention
    
    ---
    
    **Version:** 1.0  
    **Last Updated:** May 2026  
    **Model Training Date:** April 26, 2026
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; font-size: 12px; margin-top: 20px;">
    🚗 Vehicle Inspection Prediction System v1.0 | Built with Streamlit | Powered by Machine Learning
</div>
""", unsafe_allow_html=True)
