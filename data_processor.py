# data_processor.py
"""تحميل وتنظيف بيانات الرحلات الجوية."""

from pathlib import Path

import pandas as pd

# أسماء الأيام بالعربية بالترتيب الموافق لـ pandas `dt.dayofweek`:
# الإثنين = 0 ، الثلاثاء = 1 ، ... ، الأحد = 6
DAY_NAMES_AR = [
    "الإثنين",
    "الثلاثاء",
    "الأربعاء",
    "الخميس",
    "الجمعة",
    "السبت",
    "الأحد",
]

# الأعمدة اللازمة لتشغيل النظام (أي عمود ناقص = خطأ واضح بدل انهيار غامض)
REQUIRED_COLUMNS = [
    "fl_date",
    "dep_time",
    "arr_time",
    "arr_delay",
    "op_unique_carrier",
    "origin",
    "dest",
    "distance",
]

# أعمدة الملخصات التفصيلية عن أسباب التأخير والإلغاء — لا حاجة لها هنا
DROP_COLUMNS = [
    "cancelled",
    "cancellation_code",
    "diverted",
    "taxi_out",
    "wheels_off",
    "wheels_on",
    "taxi_in",
    "carrier_delay",
    "weather_delay",
    "nas_delay",
    "security_delay",
    "late_aircraft_delay",
]

FEATURE_COLUMNS = [
    "op_unique_carrier",
    "origin",
    "dest",
    "distance",
    "dep_hour",
    "day_of_week",
    "month",
]


def _extract_hour(time_val):
    """استخراج ساعة الإقلاع من قيمة مثل 1015 أو 952.0 (HHMM)."""
    if pd.isna(time_val):
        return 12
    try:
        text = str(int(float(time_val))).zfill(4)
        return int(text[:2])
    except (TypeError, ValueError):
        return 12


def _classify_delay(delay):
    if delay <= -15:
        return "مبكر"
    if delay <= 15:
        return "في الوقت"
    if delay <= 60:
        return "تأخير قصير"
    if delay <= 180:
        return "تأخير متوسط"
    return "تأخير طويل"


def _get_season(month):
    if month in (12, 1, 2):
        return "الشتاء"
    if month in (3, 4, 5):
        return "الربيع"
    if month in (6, 7, 8):
        return "الصيف"
    return "الخريف"


class FlightDataProcessor:
    """معالج بيانات الرحلات الجوية."""

    def __init__(self, data_path):
        self.data_path = Path(data_path)
        self.df = None
        self.df_clean = None
        self.stats = {}

    def load_data(self):
        """تحميل البيانات، مع خطأ واضح عند غياب الملف أو الأعمدة."""
        if not self.data_path.exists():
            raise FileNotFoundError(
                f"ملف البيانات غير موجود: {self.data_path} "
                "(تأكد من وجوده في مجلد data/)"
            )
        self.df = pd.read_csv(self.data_path)
        missing = [c for c in REQUIRED_COLUMNS if c not in self.df.columns]
        if missing:
            raise ValueError(
                f"ملف البيانات ناقص أعمدة أساسية: {', '.join(missing)}"
            )
        return self.df

    def clean_data(self):
        """تنظيف البيانات وإرجاع نسخة نظيفة (بدون أي طباعة للإيموجي)."""
        if self.df is None:
            raise RuntimeError("لم يتم تحميل البيانات بعد — استدعِ load_data() أولاً")

        df = self.df.copy()
        df.drop(
            columns=[c for c in DROP_COLUMNS if c in df.columns],
            inplace=True,
        )

        # قيم رقمية سليمة + حذف الصفوف غير المكتملة
        for col in ("arr_delay", "distance"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["fl_date"] = pd.to_datetime(df["fl_date"], errors="coerce")
        df = df.dropna(subset=["fl_date", "dep_time", "arr_time", "arr_delay"])

        if df.empty:
            raise ValueError("لا توجد رحلات صالحة بعد حذف الصفوف الناقصة")

        # قصّ القيم الشاذة (أول وآخر 1%)
        low, high = df["arr_delay"].quantile(0.01), df["arr_delay"].quantile(0.99)
        df = df[(df["arr_delay"] >= low) & (df["arr_delay"] <= high)].copy()

        # ميزات مشتقة من التاريخ
        df["day_of_week"] = df["fl_date"].dt.dayofweek  # الإثنين=0 ... الأحد=6
        df["month"] = df["fl_date"].dt.month
        df["dep_hour"] = df["dep_time"].apply(_extract_hour)
        df["delay_category"] = df["arr_delay"].apply(_classify_delay)
        df["season"] = df["month"].apply(_get_season)

        self.df_clean = df.reset_index(drop=True)
        self._calculate_stats()
        return self.df_clean

    def _calculate_stats(self):
        if self.df_clean is None or self.df_clean.empty:
            self.stats = {}
            return
        self.stats = {
            "total_flights": len(self.df_clean),
            "avg_delay": float(self.df_clean["arr_delay"].mean()),
            "max_delay": float(self.df_clean["arr_delay"].max()),
            "min_delay": float(self.df_clean["arr_delay"].min()),
            "std_delay": float(self.df_clean["arr_delay"].std()),
            "on_time_pct": float((self.df_clean["arr_delay"] <= 15).mean() * 100),
            "carriers": int(self.df_clean["op_unique_carrier"].nunique()),
            "origins": int(self.df_clean["origin"].nunique()),
            "dests": int(self.df_clean["dest"].nunique()),
            "avg_distance": float(self.df_clean["distance"].mean()),
        }

    def get_stats(self):
        return self.stats

    def get_features_target(self, features=None):
        if self.df_clean is None:
            raise RuntimeError("البيانات غير نظيفة بعد — استدعِ clean_data() أولاً")
        features = features or FEATURE_COLUMNS
        return self.df_clean[features], self.df_clean["arr_delay"]

    def get_summary(self):
        if self.df_clean is None:
            return {}
        return {
            "delay_distribution": self.df_clean["delay_category"].value_counts().to_dict(),
            "carrier_delays": self.df_clean.groupby("op_unique_carrier")["arr_delay"]
            .mean()
            .sort_values(ascending=False)
            .head(10)
            .to_dict(),
            "hourly_delays": self.df_clean.groupby("dep_hour")["arr_delay"].mean().to_dict(),
            "daily_delays": self.df_clean.groupby("day_of_week")["arr_delay"].mean().to_dict(),
            "seasonal_delays": self.df_clean.groupby("season")["arr_delay"].mean().to_dict(),
        }
