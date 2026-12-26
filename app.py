# app.py — Streamlit entry point (run: streamlit run app.py)

from pathlib import Path

import plotly.express as px
import streamlit as st
import warnings

warnings.filterwarnings("ignore")

from data_processor import DAY_NAMES, FEATURE_COLUMNS, FlightDataProcessor
from model_trainer import FlightDelayModel
from visualizer import FlightVisualizer

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "flight_data_2024_sample.csv"
LEGACY_DATA_PATH = PROJECT_ROOT / "flight_data_2024_sample (2).csv"

st.set_page_config(
    page_title="✈️ Flight Delay Analysis System",
    page_icon="✈️",
    layout="wide",
)


@st.cache_data(show_spinner="Loading data...")
def load_data():
    """Load and clean the data once (return the frame + stats only)."""
    path = DATA_PATH if DATA_PATH.exists() else LEGACY_DATA_PATH
    processor = FlightDataProcessor(path)
    processor.load_data()
    df = processor.clean_data()
    return df, processor.get_stats(), processor.get_summary()


@st.cache_resource(show_spinner="Training the model...")
def train_model():
    """Train the model once per server run."""
    df, _, _ = load_data()
    X, y = df[FEATURE_COLUMNS], df["arr_delay"]
    model = FlightDelayModel()
    model.train(X, y)
    return model


try:
    df, stats, summary = load_data()
except Exception as exc:  # noqa: BLE001 — show the error instead of crashing the page
    st.error(f"Error loading data: {exc}")
    st.stop()

if df is None or df.empty:
    st.error("Data is empty after cleaning — cannot display the system.")
    st.stop()

# =============================================
# Sidebar
# =============================================
with st.sidebar:
    st.markdown("### ✈️ Flight Analysis System")

    from streamlit_option_menu import option_menu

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
        },
    )

    st.markdown("---")
    st.markdown("### 📈 Quick Stats")
    col1, col2 = st.columns(2)
    col1.metric("✈️ Flights", f"{stats['total_flights']:,}")
    col2.metric("⏱️ Avg delay", f"{stats['avg_delay']:.1f} min")
    st.metric("✅ On time", f"{stats['on_time_pct']:.1f}%")

# =============================================
# Page 1: Dashboard
# =============================================
if selected == "🏠 Dashboard":
    st.markdown("# ✈️ Flight Delay Analysis & Prediction System")
    st.markdown("Smart flight-data analysis with accurate delay predictions")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("✈️ Total flights", f"{stats['total_flights']:,}")
    col2.metric("⏱️ Average delay", f"{stats['avg_delay']:.1f} minutes")
    col3.metric("✅ On time", f"{stats['on_time_pct']:.1f}%")
    col4.metric("🏢 Airlines", stats["carriers"])

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📊 Delay distribution")
        fig = px.histogram(df, x="arr_delay", nbins=50, title="Distribution of arrival delays")
        fig.update_layout(height=350, showlegend=False)
        st.plotly_chart(fig, width="stretch")

    with col2:
        st.subheader("📅 Delay by weekday")
        day_delay = (
            df.groupby("day_of_week")["arr_delay"].mean().reindex(range(7))
        )
        fig = px.bar(
            x=DAY_NAMES,
            y=day_delay.values,
            title="Mean delay by weekday",
        )
        fig.update_layout(height=350, showlegend=False)
        st.plotly_chart(fig, width="stretch")

# =============================================
# Page 2: Data Analysis
# =============================================
elif selected == "📊 Data Analysis":
    st.markdown("## 📊 Advanced data analysis")

    tab1, tab2, tab3 = st.tabs(["📈 Distributions", "🔥 Heatmap", "📉 Trends"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            fig = px.pie(df, names="delay_category", title="Delay categories", hole=0.3)
            st.plotly_chart(fig, width="stretch")
        with col2:
            season_delay = df.groupby("season")["arr_delay"].mean().reset_index()
            fig = px.bar(
                season_delay, x="season", y="arr_delay", title="Delay by season"
            )
            st.plotly_chart(fig, width="stretch")

    with tab2:
        visualizer = FlightVisualizer(df)
        st.plotly_chart(visualizer.create_heatmap(), width="stretch")
        st.plotly_chart(visualizer.create_correlation(), width="stretch")

    with tab3:
        visualizer = FlightVisualizer(df)
        st.plotly_chart(visualizer.create_trend(), width="stretch")

# =============================================
# Page 3: Prediction
# =============================================
elif selected == "🔮 Prediction":
    st.markdown("## 🔮 Predict flight delay")
    st.markdown("Enter the flight details to get an accurate delay estimate")

    try:
        model = train_model()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Error training the model: {exc}")
        st.stop()

    metrics = model.get_metrics()
    col1, col2, col3 = st.columns(3)
    col1.metric("📊 Model fit (R²)", f"{metrics['R2']:.3f}")
    col2.metric("📉 Mean error (MAE)", f"{metrics['MAE']:.1f} minutes")
    col3.metric("📈 Root-mean-square error (RMSE)", f"{metrics['RMSE']:.1f} minutes")

    st.markdown("---")

    carriers = sorted(df["op_unique_carrier"].dropna().astype(str).unique())
    origins = sorted(df["origin"].dropna().astype(str).unique())
    dests = sorted(df["dest"].dropna().astype(str).unique())

    col1, col2, col3 = st.columns(3)
    with col1:
        carrier = st.selectbox("✈️ Airline", carriers)
        origin = st.selectbox("📍 Departure airport", origins)
    with col2:
        dest = st.selectbox("📍 Arrival airport", dests)
        distance = st.number_input(
            "📏 Distance (miles)", min_value=50, max_value=5000, value=1000
        )
    with col3:
        dep_hour = st.slider("🕐 Departure hour", 0, 23, 12)
        # day_of_week uses the pandas convention: Monday=0 ... Sunday=6 (DAY_NAMES)
        day_of_week = st.selectbox(
            "📅 Weekday",
            list(range(7)),
            format_func=lambda i: DAY_NAMES[i],
        )
        month = st.slider("📆 Month", 1, 12, 6)

    if origin == dest:
        st.warning("Departure and arrival airports are identical — pick two different airports for a realistic result.")

    if st.button("🔮 Predict delay", type="primary", width="stretch"):
        try:
            prediction = float(
                model.predict(
                    {
                        "op_unique_carrier": carrier,
                        "origin": origin,
                        "dest": dest,
                        "distance": distance,
                        "dep_hour": dep_hour,
                        "day_of_week": day_of_week,
                        "month": month,
                    }
                )
            )
        except Exception as exc:  # noqa: BLE001
            st.error(f"Error during prediction: {exc}")
            st.stop()

        st.markdown("---")
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if prediction <= 15:
                color, status = "#28a745", "✅ On time"
            elif prediction <= 60:
                color, status = "#ffc107", "⚠️ Minor delay"
            else:
                color, status = "#dc3545", "❌ Major delay"

            st.markdown(
                f"""
                <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                            padding: 2rem; border-radius: 15px; text-align: center; color: white;">
                    <div style="font-size: 1.2rem; opacity: 0.9;">Predicted delay</div>
                    <div style="font-size: 4rem; font-weight: bold;">{prediction:.0f}</div>
                    <div style="font-size: 1.5rem;">minutes</div>
                    <div style="margin-top: 1rem; font-size: 1.2rem; background: {color};
                         padding: 0.5rem 1rem; border-radius: 10px; display: inline-block;">
                        {status}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

# =============================================
# Page 4: Reports
# =============================================
elif selected == "📈 Reports":
    st.markdown("## 📈 Advanced reports")

    visualizer = FlightVisualizer(df)
    st.plotly_chart(visualizer.create_dashboard(), width="stretch")

    st.subheader("🔑 Feature importance in delay prediction")
    try:
        model = train_model()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Error training the model: {exc}")
        st.stop()

    importance = model.get_feature_importance()
    if importance is not None and not importance.empty:
        fig = px.bar(
            importance.head(15),
            x="importance",
            y="feature",
            orientation="h",
            title="Top 15 features for delay prediction",
            labels={"importance": "Importance", "feature": "Feature"},
            color="importance",
            color_continuous_scale="Blues",
        )
        fig.update_layout(height=500, showlegend=False)
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("Feature importance is not available right now.")

# =============================================
# Page 5: About
# =============================================
else:
    st.markdown("## ℹ️ About the system")
    st.markdown(
        """
        ### ✈️ Flight Delay Analysis & Prediction System

        This system uses machine-learning techniques to analyze flight data and predict arrival delays.

        #### 🛠️ Technologies used:
        - **Python** : the main programming language
        - **Streamlit** : user-interface framework
        - **Pandas & NumPy** : data processing
        - **Scikit-learn** : machine-learning models
        - **Plotly** : interactive visualizations

        #### 📊 Model used:
        - **Random Forest** : random-forest regression for delay prediction

        #### 📈 Features:
        - Comprehensive data analysis
        - Interactive visualizations
        - Accurate delay prediction
        - Advanced reports
        """
    )
