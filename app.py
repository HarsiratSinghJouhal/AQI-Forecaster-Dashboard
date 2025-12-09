import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from tensorflow.keras.models import load_model
import joblib

st.set_page_config(
    page_title="Smart AQI Forecaster",
    layout="wide",
    initial_sidebar_state="expanded"
)

FEATURES = ['PM2.5', 'PM10', 'NO2', 'SO2', 'O3', 'AQI']
MODEL_FILE = 'lstm_aqi_model.keras'
SCALER_FILE = 'scaler.pkl'
COMPARISON_FILE = 'model_comparison.csv'
METRICS_FILE = 'model_metrics.csv'

@st.cache_resource
def load_resources():
    try:
        df = pd.read_csv('city_day.csv')
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date').set_index('Date')
        df = df.interpolate(method='linear', limit_direction='both')
    except Exception as e:
        st.error(f"Critical Error: Failed to load 'city_day.csv'. Details: {e}")
        st.stop()
    
    try:
        model = load_model(MODEL_FILE, compile=False)
        scaler = joblib.load(SCALER_FILE)
    except Exception as e:
        st.error(f"Critical Error: Failed to load model artifacts. Details: {e}")
        st.stop()
    
    try:
        comp_df = pd.read_csv(COMPARISON_FILE, index_col=0)
        metrics_df = pd.read_csv(METRICS_FILE, index_col=0)
    except FileNotFoundError:
        comp_df = None
        metrics_df = None
        
    return df, model, scaler, comp_df, metrics_df

df, model, scaler, comp_df, metrics_df = load_resources()

st.title("🏭 Smart Air Quality Index (AQI) Forecaster")
st.markdown("### Deep Learning vs. Statistical Analysis for Pollution Forecasting")

st.sidebar.header("Navigation")
view_option = st.sidebar.radio("Select Module:", ["🔮 Live Prediction", "📊 Model Benchmark"])

if view_option == "🔮 Live Prediction":
    st.subheader("Interactive Forecasting")
    st.markdown("Adjust the parameters below to simulate different pollution scenarios.")
    
    last_6_days = df[FEATURES].iloc[-6:].values
    defaults = df[FEATURES].iloc[-1]

    st.write("#### 1. Environmental Parameters (Simulated)")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        u_pm25 = st.slider("PM2.5", 0.0, 500.0, float(defaults['PM2.5']))
        u_pm10 = st.slider("PM10", 0.0, 500.0, float(defaults['PM10']))
    with col2:
        u_no2 = st.slider("NO2", 0.0, 200.0, float(defaults['NO2']))
        u_so2 = st.slider("SO2", 0.0, 200.0, float(defaults['SO2']))
    with col3:
        u_o3 = st.slider("Ozone (O3)", 0.0, 200.0, float(defaults['O3']))
        u_aqi = st.slider("Current AQI", 0.0, 300.0, float(defaults['AQI']))

    st.write("#### 2. Simulation Logic")
    force_trend = st.checkbox(
        "Simulate Sustained Trend", 
        help="If checked, applies these values to the previous 6 days to simulate a prolonged event."
    )

    if st.button("Generate Forecast", type="primary"):
        user_row = np.array([u_pm25, u_pm10, u_no2, u_so2, u_o3, u_aqi])
        
        if force_trend:
            history_window = np.tile(user_row, (6, 1))
        else:
            history_window = last_6_days
            
        full_window = np.vstack([history_window, user_row])
        
        try:
            window_scaled = scaler.transform(full_window)
            X_input = window_scaled.reshape(1, 7, len(FEATURES))
            
            pred_scaled = model.predict(X_input)
            
            dummy_row = np.zeros((1, len(FEATURES)))
            dummy_row[0, -1] = pred_scaled[0, 0]
            pred_actual = scaler.inverse_transform(dummy_row)[0, -1]
            
            st.divider()
            r_col1, r_col2 = st.columns([1, 2])
            
            with r_col1:
                st.metric("Predicted AQI (Tomorrow)", f"{pred_actual:.1f}")
                
                if pred_actual <= 50:
                    st.success("Category: Good")
                elif pred_actual <= 100:
                    st.success("Category: Satisfactory")
                elif pred_actual <= 200:
                    st.warning("Category: Moderate")
                elif pred_actual <= 300:
                    st.error("Category: Poor")
                elif pred_actual <= 400:
                    st.error("Category: Very Poor")
                else:
                    st.error("Category: Severe")

            with r_col2:
                sim_type = "Sustained Event (Week-long pattern)" if force_trend else "Sudden Event (1-day spike)"
                st.info(f"Simulation Type: **{sim_type}**")

        except Exception as e:
            st.error(f"Prediction Error: {e}")

elif view_option == "📊 Model Benchmark":
    st.subheader("Performance Evaluation: LSTM vs. ARIMA")
    
    if comp_df is None:
        st.warning("⚠️ Benchmark data unavailable. Please run 'train_model.py' to generate comparison files.")
    else:
        st.write("#### 1. Error Metrics (Lower is Better)")
        
        display_metrics = metrics_df.copy()
        if 'Model' in display_metrics.columns:
            display_metrics.set_index('Model', inplace=True)
            
        st.table(display_metrics.style.format("{:.4f}").highlight_min(axis=0, color='#d1e7dd'))
        
        st.write("#### 2. Forecast Visualization")
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=comp_df.index, y=comp_df['Actual_AQI'],
            mode='lines', name='Actual Recorded AQI',
            line=dict(color='#2c3e50', width=2)
        ))
        
        fig.add_trace(go.Scatter(
            x=comp_df.index, y=comp_df['LSTM_Predicted'],
            mode='lines', name='LSTM (Deep Learning)',
            line=dict(color='#27ae60', width=2)
        ))
        
        fig.add_trace(go.Scatter(
            x=comp_df.index, y=comp_df['ARIMA_Predicted'],
            mode='lines', name='ARIMA (Statistical)',
            line=dict(color='#e74c3c', width=2, dash='dot')
        ))
        
        fig.update_layout(
            title="Model Predictions vs. Ground Truth",
            xaxis_title="Date",
            yaxis_title="AQI Value",
            hovermode="x unified",
            height=500,
            template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.caption("Visual comparison of model reactivity to real-world data fluctuations.")