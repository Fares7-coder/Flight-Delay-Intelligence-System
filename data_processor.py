# data_processor.py

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

class FlightDataProcessor:
    """معالج بيانات الرحلات الجوية"""
    
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        self.df_clean = None
        self.stats = {}
        
    def load_data(self):
        """تحميل البيانات"""
        try:
            self.df = pd.read_csv(self.data_path)
            print(f"✅ تم تحميل {len(self.df)} رحلة")
            return self.df
        except Exception as e:
            print(f"❌ خطأ: {e}")
            return None
    
    def clean_data(self):
        """تنظيف البيانات"""
        if self.df is None:
            return None
            
        self.df_clean = self.df.copy()
        
        # حذف الأعمدة غير الضرورية
        drop_cols = ['cancelled', 'cancellation_code', 'diverted', 
                    'taxi_out', 'wheels_off', 'wheels_on', 'taxi_in',
                    'carrier_delay', 'weather_delay', 'nas_delay',
                    'security_delay', 'late_aircraft_delay']
        self.df_clean.drop(columns=[c for c in drop_cols if c in self.df_clean.columns], 
                          inplace=True, errors='ignore')
        
        # إزالة الرحلات الملغاة
        self.df_clean = self.df_clean.dropna(subset=['dep_time', 'arr_time'])
        
        # تنظيف التأخير
        self.df_clean = self.df_clean.dropna(subset=['arr_delay'])
        Q1 = self.df_clean['arr_delay'].quantile(0.01)
        Q3 = self.df_clean['arr_delay'].quantile(0.99)
        self.df_clean = self.df_clean[(self.df_clean['arr_delay'] >= Q1) & 
                                      (self.df_clean['arr_delay'] <= Q3)]
        
        # معالجة التواريخ
        self.df_clean['fl_date'] = pd.to_datetime(self.df_clean['fl_date'])
        self.df_clean['day_of_week'] = self.df_clean['fl_date'].dt.dayofweek
        self.df_clean['month'] = self.df_clean['fl_date'].dt.month
        
        # استخراج ساعة الإقلاع
        def extract_hour(time_val):
            try:
                if pd.isna(time_val):
                    return 12
                t = str(int(time_val)).zfill(4)
                return int(t[:2])
            except:
                return 12
        
        self.df_clean['dep_hour'] = self.df_clean['dep_time'].apply(extract_hour)
        
        # تصنيف التأخير
        def classify_delay(d):
            if d <= -15: return 'مبكر'
            elif d <= 15: return 'في الوقت'
            elif d <= 60: return 'تأخير قصير'
            elif d <= 180: return 'تأخير متوسط'
            else: return 'تأخير طويل'
        
        self.df_clean['delay_category'] = self.df_clean['arr_delay'].apply(classify_delay)
        
        # إضافة الموسم
        def get_season(m):
            if m in [12, 1, 2]: return 'الشتاء'
            elif m in [3, 4, 5]: return 'الربيع'
            elif m in [6, 7, 8]: return 'الصيف'
            else: return 'الخريف'
        
        self.df_clean['season'] = self.df_clean['month'].apply(get_season)
        
        # حساب الإحصائيات
        self._calculate_stats()
        
        print(f"✅ تم تنظيف البيانات: {len(self.df_clean)} رحلة")
        return self.df_clean
    
    def _calculate_stats(self):
        """حساب الإحصائيات"""
        if self.df_clean is not None:
            self.stats = {
                'total_flights': len(self.df_clean),
                'avg_delay': self.df_clean['arr_delay'].mean(),
                'max_delay': self.df_clean['arr_delay'].max(),
                'min_delay': self.df_clean['arr_delay'].min(),
                'std_delay': self.df_clean['arr_delay'].std(),
                'on_time_pct': (self.df_clean['arr_delay'] <= 15).mean() * 100,
                'carriers': self.df_clean['op_unique_carrier'].nunique(),
                'origins': self.df_clean['origin'].nunique(),
                'dests': self.df_clean['dest'].nunique(),
                'avg_distance': self.df_clean['distance'].mean()
            }
    
    def get_stats(self):
        return self.stats
    
    def get_features_target(self, features=None):
        if features is None:
            features = ['op_unique_carrier', 'origin', 'dest', 
                       'distance', 'dep_hour', 'day_of_week', 'month']
        X = self.df_clean[features]
        y = self.df_clean['arr_delay']
        return X, y
    
    def get_summary(self):
        if self.df_clean is None:
            return {}
        return {
            'delay_distribution': self.df_clean['delay_category'].value_counts().to_dict(),
            'carrier_delays': self.df_clean.groupby('op_unique_carrier')['arr_delay'].mean().sort_values(ascending=False).head(10).to_dict(),
            'hourly_delays': self.df_clean.groupby('dep_hour')['arr_delay'].mean().to_dict(),
            'daily_delays': self.df_clean.groupby('day_of_week')['arr_delay'].mean().to_dict(),
            'seasonal_delays': self.df_clean.groupby('season')['arr_delay'].mean().to_dict()
        }