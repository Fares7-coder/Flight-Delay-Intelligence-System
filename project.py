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

# إعداد الصفحة
st.set_page_config(
    page_title="✈️ نظام تحليل تأخير الرحلات",
    page_icon="✈️",
    layout="wide"
)

# تحميل البيانات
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
    st.error(f"❌ حدث خطأ في تحميل البيانات: {e}")
    st.stop()

# تدريب النموذج
@st.cache_resource
def train_model():
    model = FlightDelayModel()
    model.create_preprocessor()
    X, y = processor.get_features_target()
    model.train(X, y)
    return model

# القائمة الجانبية
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/airplane-take-off.png", width=80)
    st.markdown("### ✈️ نظام تحليل الرحلات")
    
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
        }
    )
    
    st.markdown("---")
    st.markdown("### 📈 إحصائيات سريعة")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("✈️ الرحلات", f"{stats['total_flights']:,}")
    with col2:
        st.metric("⏱️ متوسط التأخير", f"{stats['avg_delay']:.1f} د")
    st.metric("✅ في الوقت", f"{stats['on_time_pct']:.1f}%")

# =============================================
# الصفحة 1: لوحة التحكم
# =============================================
if selected == "🏠 لوحة التحكم":
    st.markdown("# ✈️ نظام تحليل وتنبؤ تأخير الرحلات الجوية")
    st.markdown("تحليل ذكي للبيانات مع تنبؤات دقيقة لتأخير الرحلات")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("✈️ إجمالي الرحلات", f"{stats['total_flights']:,}")
    with col2:
        st.metric("⏱️ متوسط التأخير", f"{stats['avg_delay']:.1f} دقيقة")
    with col3:
        st.metric("✅ في الوقت المحدد", f"{stats['on_time_pct']:.1f}%")
    with col4:
        st.metric("🏢 شركات طيران", stats['carriers'])
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📊 توزيع التأخير")
        fig = px.histogram(df, x='arr_delay', nbins=50, title='توزيع أوقات التأخير')
        fig.update_layout(height=350, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📅 التأخير حسب اليوم")
        day_delay = df.groupby('day_of_week')['arr_delay'].mean()
        days = ['الأحد', 'الإثنين', 'الثلاثاء', 'الأربعاء', 'الخميس', 'الجمعة', 'السبت']
        fig = px.bar(x=days, y=day_delay.values, title='متوسط التأخير حسب اليوم')
        fig.update_layout(height=350, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

# =============================================
# الصفحة 2: تحليل البيانات
# =============================================
elif selected == "📊 تحليل البيانات":
    st.markdown("## 📊 تحليل متقدم للبيانات")
    
    tab1, tab2, tab3 = st.tabs(["📈 توزيعات", "🔥 خريطة حرارية", "📉 اتجاهات"])
    
    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            fig = px.pie(df, names='delay_category', title='فئات التأخير', hole=0.3)
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            season_delay = df.groupby('season')['arr_delay'].mean().reset_index()
            fig = px.bar(season_delay, x='season', y='arr_delay', title='التأخير حسب الموسم')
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
# الصفحة 3: التنبؤ
# =============================================
elif selected == "🔮 التنبؤ":
    st.markdown("## 🔮 التنبؤ بتأخير الرحلة")
    st.markdown("أدخل تفاصيل الرحلة للحصول على توقع دقيق لوقت التأخير")
    
    with st.spinner("🔄 جاري تدريب النموذج..."):
        model = train_model()
    
    metrics = model.get_metrics()
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("📊 دقة النموذج (R²)", f"{metrics['R2']:.3f}")
    with col2:
        st.metric("📉 متوسط الخطأ (MAE)", f"{metrics['MAE']:.1f} دقيقة")
    with col3:
        st.metric("📈 جذر الخطأ (RMSE)", f"{metrics['RMSE']:.1f} دقيقة")
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        carrier = st.selectbox("✈️ شركة الطيران", df['op_unique_carrier'].unique())
        origin = st.selectbox("📍 مطار المغادرة", df['origin'].unique())
    with col2:
        dest = st.selectbox("📍 مطار الوصول", df['dest'].unique())
        distance = st.number_input("📏 المسافة (أميال)", min_value=50, max_value=5000, value=1000)
    with col3:
        dep_hour = st.slider("🕐 ساعة الإقلاع", 0, 23, 12)
        day = st.selectbox("📅 اليوم", ['الأحد', 'الإثنين', 'الثلاثاء', 'الأربعاء', 'الخميس', 'الجمعة', 'السبت'])
        month = st.slider("📆 الشهر", 1, 12, 6)
    
    day_map = {'الأحد': 0, 'الإثنين': 1, 'الثلاثاء': 2, 'الأربعاء': 3, 'الخميس': 4, 'الجمعة': 5, 'السبت': 6}
    
    if st.button("🔮 توقع التأخير", type="primary", use_container_width=True):
        with st.spinner("🔄 جاري التنبؤ..."):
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
                    status = "✅ في الوقت المحدد"
                elif prediction <= 60:
                    color = "#ffc107"
                    status = "⚠️ تأخير بسيط"
                else:
                    color = "#dc3545"
                    status = "❌ تأخير كبير"
                
                st.markdown(f"""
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
                """, unsafe_allow_html=True)

# =============================================
# الصفحة 4: تقارير
# =============================================
elif selected == "📈 تقارير":
    st.markdown("## 📈 تقارير متقدمة")
    
    visualizer = FlightVisualizer(df)
    fig = visualizer.create_dashboard()
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("🔑 أهمية الميزات في التنبؤ")
    model = train_model()
    importance = model.get_feature_importance()
    
    if importance is not None:
        fig = px.bar(
            importance.head(15),
            x='importance',
            y='feature',
            orientation='h',
            title='أهم 15 ميزة في التنبؤ بالتأخير',
            labels={'importance': 'الأهمية', 'feature': 'الميزة'},
            color='importance',
            color_continuous_scale='Blues'
        )
        fig.update_layout(height=500, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

# =============================================
# الصفحة 5: عن النظام
# =============================================
else:
    st.markdown("## ℹ️ عن النظام")
    st.markdown("""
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
    """)