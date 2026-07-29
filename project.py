# project.py
# project.py

import streamlit as st
import pandas as pd
import plotly.express as px
from streamlit_option_menu import option_menu
import warnings
warnings.filterwarnings('ignore')

from data_processor import FlightDataProcessor
from model_trainer import FlightDelayModel
from visualizer import FlightVisualizer

# Page configuration
st.set_page_config(
    page_title="✈️ Flight Delay Intelligence System",
    page_icon="✈️",
    layout="wide"
)

# Load data
@st.cache_data
def load_data():
    processor = FlightDataProcessor('flight_data_2024_sample (2).csv')
    processor.load_data()
    df = processor.clean_data()
    stats = processor.get_stats()
    summary = processor.get_summary()
    return processor, df, stats, summary

try:
    processor, df, stats, summary = load_data()
except Exception as e:
    st.error(f"❌ Error loading data: {e}")
    st.stop()

# Train model
@st.cache_resource
def train_model():
    model = FlightDelayModel()
    model.create_preprocessor()
    X, y = processor.get_features_target()
    model.train(X, y)
    return model

# Sidebar menu
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/airplane-take-off.png", width=80)
    st.markdown("### ✈️ Flight Analysis System")
    
    selected = option_menu(
        menu_title="Main Menu",
        options=["🏠 Dashboard", "📊 Data Analysis", "🔮 Prediction", "📈 Reports", "ℹ️ About"],
        icons=["house", "bar-chart", "robot", "file-earmark-text", "info-circle"],
        default_index=0,
        styles={
            "container": {"padding": "0!important", "background-color": "#fafafa"},
            "icon": {"color": "#2E86AB", "font-size": "18px"},
            "nav-link": {"font-size": "15px", "text-align": "left", "margin": "2px 0"},
            "nav-link-selected": {"background-color": "#2E86AB"},
        }
    )
    
    st.markdown("---")
    st.markdown("### 📈 Quick Stats")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("✈️ Flights", f"{stats['total_flights']:,}")
    with col2:
        st.metric("⏱️ Avg Delay", f"{stats['avg_delay']:.1f} min")
    st.metric("✅ On Time", f"{stats['on_time_pct']:.1f}%")

# =============================================
# Page 1: Dashboard
# =============================================
if selected == "🏠 Dashboard":
    st.markdown("# ✈️ Flight Delay Intelligence System")
    st.markdown("Smart data analysis with accurate flight delay predictions")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("✈️ Total Flights", f"{stats['total_flights']:,}")
    with col2:
        st.metric("⏱️ Average Delay", f"{stats['avg_delay']:.1f} min")
    with col3:
        st.metric("✅ On Time", f"{stats['on_time_pct']:.1f}%")
    with col4:
        st.metric("🏢 Airlines", stats['carriers'])
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📊 Delay Distribution")
        fig = px.histogram(df, x='arr_delay', nbins=50, title='Delay Distribution')
        fig.update_layout(height=350, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📅 Delay by Day")
        day_delay = df.groupby('day_of_week')['arr_delay'].mean()
        days = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday']
        fig = px.bar(x=days, y=day_delay.values, title='Average Delay by Day')
        fig.update_layout(height=350, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

# =============================================
# Page 2: Data Analysis
# =============================================
elif selected == "📊 Data Analysis":
    st.markdown("## 📊 Advanced Data Analysis")
    
    tab1, tab2, tab3 = st.tabs(["📈 Distributions", "🔥 Heatmap", "📉 Trends"])
    
    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            fig = px.pie(df, names='delay_category', title='Delay Categories', hole=0.3)
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            season_delay = df.groupby('season')['arr_delay'].mean().reset_index()
            fig = px.bar(season_delay, x='season', y='arr_delay', title='Delay by Season')
            st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        visualizer = FlightVisualizer(df)
        fig = visualizer.create_heatmap()
        st.plotly_chart(fig, use_container_width=True)
        
        fig = visualizer.create_correlation()
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        visualizer = FlightVisualizer(df)
        fig = visualizer.create_trend()
        st.plotly_chart(fig, use_container_width=True)

# =============================================
# Page 3: Prediction
# =============================================
elif selected == "🔮 Prediction":
    st.markdown("## 🔮 Flight Delay Prediction")
    st.markdown("Enter flight details to get an accurate delay prediction")
    
    with st.spinner("🔄 Training model..."):
        model = train_model()
    
    metrics = model.get_metrics()
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("📊 Model Accuracy (R²)", f"{metrics['R2']:.3f}")
    with col2:
        st.metric("📉 Mean Error (MAE)", f"{metrics['MAE']:.1f} min")
    with col3:
        st.metric("📈 Root Error (RMSE)", f"{metrics['RMSE']:.1f} min")
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        carrier = st.selectbox("✈️ Airline", df['op_unique_carrier'].unique())
        origin = st.selectbox("📍 Departure Airport", df['origin'].unique())
    with col2:
        dest = st.selectbox("📍 Arrival Airport", df['dest'].unique())
        distance = st.number_input("📏 Distance (miles)", min_value=50, max_value=5000, value=1000)
    with col3:
        dep_hour = st.slider("🕐 Departure Hour", 0, 23, 12)
        day = st.selectbox("📅 Day", ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'])
        month = st.slider("📆 Month", 1, 12, 6)
    
    day_map = {'Sunday': 0, 'Monday': 1, 'Tuesday': 2, 'Wednesday': 3, 'Thursday': 4, 'Friday': 5, 'Saturday': 6}
    
    if st.button("🔮 Predict Delay", type="primary", use_container_width=True):
        with st.spinner("🔄 Predicting..."):
            features = {
                'op_unique_carrier': carrier,
                'origin': origin,
                'dest': dest,
                'distance': distance,
                'dep_hour': dep_hour,
                'day_of_week': day_map[day],
                'month': month
            }
            prediction = model.predict(features)
            
            st.markdown("---")
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                if prediction <= 15:
                    color = "#28a745"
                    status = "✅ On Time"
                elif prediction <= 60:
                    color = "#ffc107"
                    status = "⚠️ Minor Delay"
                else:
                    color = "#dc3545"
                    status = "❌ Major Delay"
                
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                            padding: 2rem; border-radius: 15px; text-align: center; color: white;">
                    <div style="font-size: 1.2rem; opacity: 0.9;">Expected Delay Time</div>
                    <div style="font-size: 4rem; font-weight: bold;">{prediction:.0f}</div>
                    <div style="font-size: 1.5rem;">minutes</div>
                    <div style="margin-top: 1rem; font-size: 1.2rem; background: {color}; 
                         padding: 0.5rem 1rem; border-radius: 10px; display: inline-block;">
                        {status}
                    </div>
                </div>
                """, unsafe_allow_html=True)

# =============================================
# Page 4: Reports
# =============================================
elif selected == "📈 Reports":
    st.markdown("## 📈 Advanced Reports")
    
    visualizer = FlightVisualizer(df)
    fig = visualizer.create_dashboard()
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("🔑 Feature Importance")
    model = train_model()
    importance = model.get_feature_importance()
    
    if importance is not None:
        fig = px.bar(
            importance.head(15),
            x='importance',
            y='feature',
            orientation='h',
            title='Top 15 Features for Delay Prediction',
            labels={'importance': 'Importance', 'feature': 'Feature'},
            color='importance',
            color_continuous_scale='Blues'
        )
        fig.update_layout(height=500, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

# =============================================
# Page 5: About
# =============================================
else:
    st.markdown("## ℹ️ About")
    st.markdown("""
    ### ✈️ Flight Delay Intelligence System
    
    This system uses machine learning to analyze flight data and predict arrival delays.
    
    #### 🛠️ Technologies:
    - **Python** : Main programming language
    - **Streamlit** : User interface
    - **Pandas & NumPy** : Data processing
    - **Scikit-learn** : Machine learning
    - **Plotly** : Interactive visualizations
    
    #### 📊 Models Used:
    - **Random Forest** : Prediction model
    
    #### 📈 Features:
    - Comprehensive data analysis
    - Interactive visualizations
    - Accurate delay predictions
    - Advanced reporting
    """)
