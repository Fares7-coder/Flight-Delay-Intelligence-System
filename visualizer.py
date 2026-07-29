# visualizer.py

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

class FlightVisualizer:
    """مولد التصورات التفاعلية"""
    
    def __init__(self, df):
        self.df = df
    
    def create_dashboard(self):
        """إنشاء لوحة تحكم متكاملة"""
        fig = make_subplots(
            rows=3, cols=3,
            subplot_titles=(
                '📊 توزيع التأخير',
                '📅 التأخير حسب اليوم',
                '✈️ شركات الطيران الأكثر تأخيراً',
                '📍 التأخير حسب المسافة',
                '🎯 فئات التأخير',
                '🌤️ التأخير حسب الموسم',
                '🕐 التأخير حسب ساعة الإقلاع',
                '🏠 أكثر المطارات تأخيراً',
                '🏁 أقل المطارات تأخيراً'
            )
        )
        
        # 1. توزيع التأخير
        fig.add_trace(
            go.Histogram(x=self.df['arr_delay'], nbinsx=50, name='توزيع التأخير'),
            row=1, col=1
        )
        
        # 2. التأخير حسب اليوم
        days = ['الأحد', 'الإثنين', 'الثلاثاء', 'الأربعاء', 'الخميس', 'الجمعة', 'السبت']
        day_delay = self.df.groupby('day_of_week')['arr_delay'].mean()
        fig.add_trace(
            go.Bar(x=days, y=day_delay, name='التأخير حسب اليوم'),
            row=1, col=2
        )
        
        # 3. شركات الطيران
        carrier_delay = self.df.groupby('op_unique_carrier')['arr_delay'].mean().sort_values(ascending=False).head(10)
        fig.add_trace(
            go.Bar(x=carrier_delay.values, y=carrier_delay.index, orientation='h', name='شركات الطيران'),
            row=1, col=3
        )
        
        # 4. المسافة والتأخير
        fig.add_trace(
            go.Scatter(
                x=self.df['distance'], 
                y=self.df['arr_delay'],
                mode='markers',
                marker=dict(size=3, opacity=0.5, color='blue'),
                name='المسافة'
            ),
            row=2, col=1
        )
        
        # 5. فئات التأخير
        categories = self.df['delay_category'].value_counts()
        fig.add_trace(
            go.Pie(labels=categories.index, values=categories.values, name='فئات التأخير'),
            row=2, col=2
        )
        
        # 6. التأخير حسب الموسم
        season_delay = self.df.groupby('season')['arr_delay'].mean()
        fig.add_trace(
            go.Bar(x=season_delay.index, y=season_delay.values, name='الموسم'),
            row=2, col=3
        )
        
        # 7. التأخير حسب ساعة الإقلاع
        hour_delay = self.df.groupby('dep_hour')['arr_delay'].mean()
        fig.add_trace(
            go.Scatter(
                x=hour_delay.index, 
                y=hour_delay.values,
                mode='lines+markers',
                name='ساعة الإقلاع',
                line=dict(color='red', width=2)
            ),
            row=3, col=1
        )
        
        # 8. أكثر المطارات تأخيراً
        origin_delay = self.df.groupby('origin')['arr_delay'].mean().sort_values(ascending=False).head(10)
        fig.add_trace(
            go.Bar(x=origin_delay.values, y=origin_delay.index, orientation='h', name='أكثر المطارات'),
            row=3, col=2
        )
        
        # 9. أقل المطارات تأخيراً
        origin_delay_low = self.df.groupby('origin')['arr_delay'].mean().sort_values().head(10)
        fig.add_trace(
            go.Bar(x=origin_delay_low.values, y=origin_delay_low.index, orientation='h', name='أقل المطارات'),
            row=3, col=3
        )
        
        fig.update_layout(height=1200, showlegend=False)
        return fig
    
    def create_heatmap(self):
        """خريطة حرارية للتأخير"""
        pivot = self.df.pivot_table(
            values='arr_delay',
            index='day_of_week',
            columns='dep_hour',
            aggfunc='mean'
        )
        days = ['الأحد', 'الإثنين', 'الثلاثاء', 'الأربعاء', 'الخميس', 'الجمعة', 'السبت']
        pivot.index = days
        
        fig = px.imshow(
            pivot,
            title='🔥 خريطة حرارية: التأخير حسب اليوم وساعة الإقلاع',
            labels=dict(x="ساعة الإقلاع", y="اليوم", color="متوسط التأخير"),
            color_continuous_scale='RdYlGn_r',
            aspect='auto'
        )
        return fig
    
    def create_correlation(self):
        """مصفوفة الارتباط"""
        cols = ['arr_delay', 'dep_hour', 'day_of_week', 'month', 'distance']
        corr = self.df[cols].corr()
        
        fig = px.imshow(
            corr,
            title='📈 مصفوفة ارتباط المتغيرات',
            labels=dict(color="معامل الارتباط"),
            color_continuous_scale='RdBu',
            aspect='auto'
        )
        return fig
    
    def create_trend(self):
        """اتجاه التأخير عبر الوقت"""
        monthly = self.df.groupby('month').agg({
            'arr_delay': 'mean',
            'fl_date': 'count'
        }).rename(columns={'fl_date': 'count'})
        
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        
        fig.add_trace(
            go.Scatter(
                x=monthly.index,
                y=monthly['arr_delay'],
                mode='lines+markers',
                name='متوسط التأخير',
                line=dict(color='red', width=3)
            ),
            secondary_y=False
        )
        
        fig.add_trace(
            go.Bar(
                x=monthly.index,
                y=monthly['count'],
                name='عدد الرحلات',
                marker_color='lightblue',
                opacity=0.7
            ),
            secondary_y=True
        )
        
        fig.update_layout(
            title='📉 اتجاه التأخير وعدد الرحلات',
            xaxis_title='الشهر',
            hovermode='x unified'
        )
        
        fig.update_yaxes(title_text="متوسط التأخير (دقائق)", secondary_y=False)
        fig.update_yaxes(title_text="عدد الرحلات", secondary_y=True)
        
        return fig