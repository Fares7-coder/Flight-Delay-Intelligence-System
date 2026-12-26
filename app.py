# app.py — نقطة دخول Streamlit (تشغيل: streamlit run app.py)

from pathlib import Path

import plotly.express as px
import streamlit as st
import warnings

warnings.filterwarnings("ignore")

from data_processor import DAY_NAMES_AR, FEATURE_COLUMNS, FlightDataProcessor
from model_trainer import FlightDelayModel
from visualizer import FlightVisualizer

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "flight_data_2024_sample.csv"
LEGACY_DATA_PATH = PROJECT_ROOT / "flight_data_2024_sample (2).csv"

st.set_page_config(
    page_title="✈️ نظام تحليل تأخير الرحلات",
    page_icon="✈️",
    layout="wide",
)


@st.cache_data(show_spinner="جاري تحميل البيانات...")
def load_data():
    """تحميل وتنظيف البيانات مرة واحدة (نرجع الإطار والإحصائيات فقط)."""
    path = DATA_PATH if DATA_PATH.exists() else LEGACY_DATA_PATH
    processor = FlightDataProcessor(path)
    processor.load_data()
    df = processor.clean_data()
    return df, processor.get_stats(), processor.get_summary()


@st.cache_resource(show_spinner="جاري تدريب النموذج...")
def train_model():
    """تدريب النموذج مرة واحدة لكل تشغيل للخادم."""
    df, _, _ = load_data()
    X, y = df[FEATURE_COLUMNS], df["arr_delay"]
    model = FlightDelayModel()
    model.train(X, y)
    return model


try:
    df, stats, summary = load_data()
except Exception as exc:  # noqa: BLE001 — نعرض الخطأ للمستخدم بدل انهيار الصفحة
    st.error(f"حدث خطأ في تحميل البيانات: {exc}")
    st.stop()

if df is None or df.empty:
    st.error("البيانات فارغة بعد التنظيف — لا يمكن عرض النظام.")
    st.stop()

# =============================================
# القائمة الجانبية
# =============================================
with st.sidebar:
    st.markdown("### ✈️ نظام تحليل الرحلات")

    from streamlit_option_menu import option_menu

    selected = option_menu(
        menu_title="القائمة الرئيسية",
        options=["🏠 لوحة التحكم", "📊 تحليل البيانات", "🔮 التنبؤ", "📈 تقارير", "ℹ️ عن النظام"],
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
    st.markdown("### 📈 إحصائيات سريعة")
    col1, col2 = st.columns(2)
    col1.metric("✈️ الرحلات", f"{stats['total_flights']:,}")
    col2.metric("⏱️ متوسط التأخير", f"{stats['avg_delay']:.1f} د")
    st.metric("✅ في الوقت", f"{stats['on_time_pct']:.1f}%")

# =============================================
# الصفحة 1: لوحة التحكم
# =============================================
if selected == "🏠 لوحة التحكم":
    st.markdown("# ✈️ نظام تحليل وتنبؤ تأخير الرحلات الجوية")
    st.markdown("تحليل ذكي للبيانات مع تنبؤات دقيقة لتأخير الرحلات")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("✈️ إجمالي الرحلات", f"{stats['total_flights']:,}")
    col2.metric("⏱️ متوسط التأخير", f"{stats['avg_delay']:.1f} دقيقة")
    col3.metric("✅ في الوقت المحدد", f"{stats['on_time_pct']:.1f}%")
    col4.metric("🏢 شركات طيران", stats["carriers"])

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📊 توزيع التأخير")
        fig = px.histogram(df, x="arr_delay", nbins=50, title="توزيع أوقات التأخير")
        fig.update_layout(height=350, showlegend=False)
        st.plotly_chart(fig, width="stretch")

    with col2:
        st.subheader("📅 التأخير حسب اليوم")
        day_delay = (
            df.groupby("day_of_week")["arr_delay"].mean().reindex(range(7))
        )
        fig = px.bar(
            x=DAY_NAMES_AR,
            y=day_delay.values,
            title="متوسط التأخير حسب اليوم",
        )
        fig.update_layout(height=350, showlegend=False)
        st.plotly_chart(fig, width="stretch")

# =============================================
# الصفحة 2: تحليل البيانات
# =============================================
elif selected == "📊 تحليل البيانات":
    st.markdown("## 📊 تحليل متقدم للبيانات")

    tab1, tab2, tab3 = st.tabs(["📈 توزيعات", "🔥 خريطة حرارية", "📉 اتجاهات"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            fig = px.pie(df, names="delay_category", title="فئات التأخير", hole=0.3)
            st.plotly_chart(fig, width="stretch")
        with col2:
            season_delay = df.groupby("season")["arr_delay"].mean().reset_index()
            fig = px.bar(
                season_delay, x="season", y="arr_delay", title="التأخير حسب الموسم"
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
# الصفحة 3: التنبؤ
# =============================================
elif selected == "🔮 التنبؤ":
    st.markdown("## 🔮 التنبؤ بتأخير الرحلة")
    st.markdown("أدخل تفاصيل الرحلة للحصول على توقع دقيق لوقت التأخير")

    try:
        model = train_model()
    except Exception as exc:  # noqa: BLE001
        st.error(f"حدث خطأ أثناء تدريب النموذج: {exc}")
        st.stop()

    metrics = model.get_metrics()
    col1, col2, col3 = st.columns(3)
    col1.metric("📊 دقة النموذج (R²)", f"{metrics['R2']:.3f}")
    col2.metric("📉 متوسط الخطأ (MAE)", f"{metrics['MAE']:.1f} دقيقة")
    col3.metric("📈 جذر الخطأ (RMSE)", f"{metrics['RMSE']:.1f} دقيقة")

    st.markdown("---")

    carriers = sorted(df["op_unique_carrier"].dropna().astype(str).unique())
    origins = sorted(df["origin"].dropna().astype(str).unique())
    dests = sorted(df["dest"].dropna().astype(str).unique())

    col1, col2, col3 = st.columns(3)
    with col1:
        carrier = st.selectbox("✈️ شركة الطيران", carriers)
        origin = st.selectbox("📍 مطار المغادرة", origins)
    with col2:
        dest = st.selectbox("📍 مطار الوصول", dests)
        distance = st.number_input(
            "📏 المسافة (أميال)", min_value=50, max_value=5000, value=1000
        )
    with col3:
        dep_hour = st.slider("🕐 ساعة الإقلاع", 0, 23, 12)
        # day_of_week بنظام pandas: الإثنين=0 ... الأحد=6 (نفس DAY_NAMES_AR)
        day_of_week = st.selectbox(
            "📅 اليوم",
            list(range(7)),
            format_func=lambda i: DAY_NAMES_AR[i],
        )
        month = st.slider("📆 الشهر", 1, 12, 6)

    if origin == dest:
        st.warning("مطار المغادرة والوصول متطابقان — اختر مطارين مختلفين لنتيجة واقعية.")

    if st.button("🔮 توقع التأخير", type="primary", width="stretch"):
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
            st.error(f"حدث خطأ أثناء التنبؤ: {exc}")
            st.stop()

        st.markdown("---")
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if prediction <= 15:
                color, status = "#28a745", "✅ في الوقت المحدد"
            elif prediction <= 60:
                color, status = "#ffc107", "⚠️ تأخير بسيط"
            else:
                color, status = "#dc3545", "❌ تأخير كبير"

            st.markdown(
                f"""
                <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                            padding: 2rem; border-radius: 15px; text-align: center; color: white;">
                    <div style="font-size: 1.2rem; opacity: 0.9;">وقت التأخير المتوقع</div>
                    <div style="font-size: 4rem; font-weight: bold;">{prediction:.0f}</div>
                    <div style="font-size: 1.5rem;">دقيقة</div>
                    <div style="margin-top: 1rem; font-size: 1.2rem; background: {color};
                         padding: 0.5rem 1rem; border-radius: 10px; display: inline-block;">
                        {status}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

# =============================================
# الصفحة 4: تقارير
# =============================================
elif selected == "📈 تقارير":
    st.markdown("## 📈 تقارير متقدمة")

    visualizer = FlightVisualizer(df)
    st.plotly_chart(visualizer.create_dashboard(), width="stretch")

    st.subheader("🔑 أهمية الميزات في التنبؤ")
    try:
        model = train_model()
    except Exception as exc:  # noqa: BLE001
        st.error(f"حدث خطأ أثناء تدريب النموذج: {exc}")
        st.stop()

    importance = model.get_feature_importance()
    if importance is not None and not importance.empty:
        fig = px.bar(
            importance.head(15),
            x="importance",
            y="feature",
            orientation="h",
            title="أهم 15 ميزة في التنبؤ بالتأخير",
            labels={"importance": "الأهمية", "feature": "الميزة"},
            color="importance",
            color_continuous_scale="Blues",
        )
        fig.update_layout(height=500, showlegend=False)
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("أهمية الميزات غير متاحة حالياً.")

# =============================================
# الصفحة 5: عن النظام
# =============================================
else:
    st.markdown("## ℹ️ عن النظام")
    st.markdown(
        """
        ### ✈️ نظام تحليل وتنبؤ تأخير الرحلات الجوية

        هذا النظام يستخدم تقنيات التعلم الآلي لتحليل بيانات الرحلات الجوية والتنبؤ بتأخير الوصول.

        #### 🛠️ التقنيات المستخدمة:
        - **Python** : لغة البرمجة الرئيسية
        - **Streamlit** : لبناء واجهة المستخدم
        - **Pandas & NumPy** : لمعالجة البيانات
        - **Scikit-learn** : لبناء نماذج التعلم الآلي
        - **Plotly** : لإنشاء التصورات التفاعلية

        #### 📊 النماذج المستخدمة:
        - **Random Forest** : نموذج الغابة العشوائية للتنبؤ

        #### 📈 الميزات المتاحة:
        - تحليل شامل للبيانات
        - تصورات تفاعلية
        - تنبؤ دقيق بتأخير الرحلات
        - تقارير متقدمة
        """
    )
