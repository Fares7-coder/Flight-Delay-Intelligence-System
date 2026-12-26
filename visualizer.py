# visualizer.py
"""Interactive chart generator (Plotly)."""

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data_processor import DAY_NAMES


class FlightVisualizer:
    """Interactive visualization generator."""

    def __init__(self, df):
        if df is None or len(df) == 0:
            raise ValueError("Cannot build charts from empty data")
        self.df = df

    def _mean_delay_by_day(self):
        """Mean delay per weekday (Monday=0..Sunday=6), even if a day is absent."""
        return (
            self.df.groupby("day_of_week")["arr_delay"]
            .mean()
            .reindex(range(7))
        )

    def create_dashboard(self):
        """Build the integrated 3x3 dashboard (the Pie cell needs a domain subplot)."""
        specs = [
            [{"type": "xy"}, {"type": "xy"}, {"type": "xy"}],
            [{"type": "xy"}, {"type": "domain"}, {"type": "xy"}],
            [{"type": "xy"}, {"type": "xy"}, {"type": "xy"}],
        ]
        fig = make_subplots(
            rows=3,
            cols=3,
            specs=specs,
            subplot_titles=(
                "📊 Delay distribution",
                "📅 Delay by weekday",
                "✈️ Most-delayed carriers",
                "📍 Delay vs distance",
                "🎯 Delay categories",
                "🌤️ Delay by season",
                "🕐 Delay by departure hour",
                "🏠 Most-delayed origins",
                "🏁 Least-delayed origins",
            ),
        )

        # 1. Delay distribution
        fig.add_trace(
            go.Histogram(x=self.df["arr_delay"], nbinsx=50, name="Delay distribution"),
            row=1,
            col=1,
        )

        # 2. Delay by weekday
        day_delay = self._mean_delay_by_day()
        fig.add_trace(
            go.Bar(x=DAY_NAMES, y=day_delay.values, name="Delay by weekday"),
            row=1,
            col=2,
        )

        # 3. Carriers
        carrier_delay = (
            self.df.groupby("op_unique_carrier")["arr_delay"]
            .mean()
            .sort_values(ascending=False)
            .head(10)
        )
        fig.add_trace(
            go.Bar(
                x=carrier_delay.values,
                y=carrier_delay.index,
                orientation="h",
                name="Carriers",
            ),
            row=1,
            col=3,
        )

        # 4. Distance vs delay
        fig.add_trace(
            go.Scatter(
                x=self.df["distance"],
                y=self.df["arr_delay"],
                mode="markers",
                marker=dict(size=3, opacity=0.5, color="blue"),
                name="Distance",
            ),
            row=2,
            col=1,
        )

        # 5. Delay categories (Pie — domain cell)
        categories = self.df["delay_category"].value_counts()
        fig.add_trace(
            go.Pie(labels=categories.index, values=categories.values, name="Delay categories"),
            row=2,
            col=2,
        )

        # 6. Delay by season
        season_delay = self.df.groupby("season")["arr_delay"].mean()
        fig.add_trace(
            go.Bar(x=season_delay.index, y=season_delay.values, name="Season"),
            row=2,
            col=3,
        )

        # 7. Delay by departure hour
        hour_delay = self.df.groupby("dep_hour")["arr_delay"].mean()
        fig.add_trace(
            go.Scatter(
                x=hour_delay.index,
                y=hour_delay.values,
                mode="lines+markers",
                name="Departure hour",
                line=dict(color="red", width=2),
            ),
            row=3,
            col=1,
        )

        # 8. Most-delayed origins
        origin_delay = (
            self.df.groupby("origin")["arr_delay"]
            .mean()
            .sort_values(ascending=False)
            .head(10)
        )
        fig.add_trace(
            go.Bar(
                x=origin_delay.values,
                y=origin_delay.index,
                orientation="h",
                name="Most-delayed origins",
            ),
            row=3,
            col=2,
        )

        # 9. Least-delayed origins
        origin_delay_low = (
            self.df.groupby("origin")["arr_delay"]
            .mean()
            .sort_values()
            .head(10)
        )
        fig.add_trace(
            go.Bar(
                x=origin_delay_low.values,
                y=origin_delay_low.index,
                orientation="h",
                name="Least-delayed origins",
            ),
            row=3,
            col=3,
        )

        fig.update_layout(height=1200, showlegend=False)
        return fig

    def create_heatmap(self):
        """Heatmap of delay by weekday and departure hour."""
        pivot = self.df.pivot_table(
            values="arr_delay",
            index="day_of_week",
            columns="dep_hour",
            aggfunc="mean",
        ).reindex(index=range(7), columns=range(24))
        pivot.index = DAY_NAMES

        fig = px.imshow(
            pivot,
            title="🔥 Heatmap: delay by weekday and departure hour",
            labels=dict(x="Departure hour", y="Weekday", color="Mean delay"),
            color_continuous_scale="RdYlGn_r",
            aspect="auto",
        )
        return fig

    def create_correlation(self):
        """Correlation matrix of the numeric variables."""
        cols = ["arr_delay", "dep_hour", "day_of_week", "month", "distance"]
        corr = self.df[cols].corr()

        fig = px.imshow(
            corr,
            title="📈 Variable correlation matrix",
            labels=dict(color="Correlation coefficient"),
            color_continuous_scale="RdBu",
            aspect="auto",
        )
        return fig

    def create_trend(self):
        """Delay trend and flight volume across months."""
        monthly = (
            self.df.groupby("month")["arr_delay"]
            .agg(["mean", "count"])
            .rename(columns={"mean": "avg_delay", "count": "flights"})
            .reindex(range(1, 13))
        )

        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(
            go.Scatter(
                x=monthly.index,
                y=monthly["avg_delay"],
                mode="lines+markers",
                name="Mean delay",
                line=dict(color="red", width=3),
            ),
            secondary_y=False,
        )
        fig.add_trace(
            go.Bar(
                x=monthly.index,
                y=monthly["flights"],
                name="Flights",
                marker_color="lightblue",
                opacity=0.7,
            ),
            secondary_y=True,
        )

        fig.update_layout(
            title="📉 Delay trend and flight volume",
            xaxis_title="Month",
            hovermode="x unified",
        )
        fig.update_yaxes(title_text="Mean delay (minutes)", secondary_y=False)
        fig.update_yaxes(title_text="Flights", secondary_y=True)
        return fig
