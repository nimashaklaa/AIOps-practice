#!/usr/bin/env python3
"""
AI-Driven Forecasting - Prediction Script
AIOps Stack

This script uses trained Prophet models to generate forecasts and
predict capacity exhaustion dates for proactive planning.

Usage:
    python3 scripts/forecast_metrics.py
"""

import os
import sys
import pickle
import warnings
import logging
from datetime import datetime, timedelta

# Suppress warnings and logging
warnings.filterwarnings('ignore')
logging.getLogger('prophet').setLevel(logging.ERROR)
logging.getLogger('cmdstanpy').setLevel(logging.ERROR)

try:
    import pandas as pd
    import numpy as np
    from prometheus_api_client import PrometheusConnect
    from prophet import Prophet
except ImportError as e:
    print(f"Error: Missing required package: {e}")
    print("\nPlease install packages:")
    print("   pip install -r requirements.txt")
    sys.exit(1)


# Configuration
PROMETHEUS_URL = os.getenv("PROMETHEUS_URL", "http://localhost:9090")
MODEL_DIR = os.getenv("FORECAST_MODEL_DIR", "models/forecasting")

# Metrics configuration (must match train_forecasting_model.py)
METRICS_CONFIG = {
    'cpu_usage': {
        'query': '100 - (avg(rate(node_cpu_seconds_total{mode="idle"}[5m])) * 100)',
        'name': 'CPU Usage',
        'unit': '%',
        'threshold': 80,
        'threshold_type': 'upper',
        'format': '.1f'
    },
    'memory_usage': {
        'query': '(1 - node_memory_MemAvailable_bytes / node_memory_MemTotal_bytes) * 100',
        'name': 'Memory Usage',
        'unit': '%',
        'threshold': 85,
        'threshold_type': 'upper',
        'format': '.1f'
    },
    'disk_usage': {
        'query': '(1 - node_filesystem_avail_bytes{fstype=~"ext4|xfs|btrfs|apfs"} / node_filesystem_size_bytes{fstype=~"ext4|xfs|btrfs|apfs"}) * 100',
        'name': 'Disk Usage',
        'unit': '%',
        'threshold': 90,
        'threshold_type': 'upper',
        'format': '.1f'
    }
}


def print_header(text: str) -> None:
    """Print a formatted header."""
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70)


def connect_to_prometheus() -> PrometheusConnect:
    """Connect to Prometheus API."""
    try:
        prom = PrometheusConnect(url=PROMETHEUS_URL, disable_ssl=True)
        prom.check_prometheus_connection()
        return prom
    except Exception as e:
        print(f"   Warning: Could not connect to Prometheus: {e}")
        return None


def get_current_value(prom: PrometheusConnect, config: dict) -> float:
    """Fetch current metric value from Prometheus."""
    if prom is None:
        return None

    try:
        result = prom.custom_query(query=config['query'])

        if result and len(result) > 0:
            return float(result[0]['value'][1])
        return None
    except Exception as e:
        return None


def load_model(metric_key: str) -> Prophet:
    """Load trained model from disk."""
    model_path = os.path.join(MODEL_DIR, f"{metric_key}_forecast_model.pkl")

    if not os.path.exists(model_path):
        return None

    try:
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        return model
    except Exception as e:
        print(f"   Error loading model for {metric_key}: {e}")
        return None


def generate_forecast(model: Prophet, metric_key: str, config: dict, periods: int = 7):
    """Generate forecast for specified number of days."""
    try:
        # Create future dataframe (30-second intervals)
        future_periods = periods * 24 * 60 * 2  # days * hours * minutes * (60s/30s)
        future = model.make_future_dataframe(periods=future_periods, freq='30S')

        # For logistic growth models, add cap and floor
        if hasattr(model, 'growth') and model.growth == 'logistic':
            future['cap'] = 100.0
            if metric_key == 'cpu_usage':
                future['floor'] = 1.0
            else:
                future['floor'] = 0.0

        forecast = model.predict(future)
        return forecast

    except Exception as e:
        print(f"   Error generating forecast: {e}")
        return None


def analyze_forecast(forecast, config: dict, current_value: float, periods: int = 7) -> dict:
    """Analyze forecast results and identify capacity issues."""
    future_points = periods * 24 * 60 * 2
    forecast_period = forecast.tail(future_points)

    # Extract key metrics
    forecast_mean = forecast_period['yhat'].mean()
    forecast_max = forecast_period['yhat'].max()
    forecast_min = forecast_period['yhat'].min()

    # Calculate trend
    trend_start = forecast_period['yhat'].iloc[0]
    trend_end = forecast_period['yhat'].iloc[-1]
    trend_change = trend_end - trend_start
    trend_per_day = trend_change / periods

    # Check for threshold breach
    threshold = config['threshold']
    threshold_type = config['threshold_type']

    days_to_threshold = None
    threshold_breached = False

    if threshold_type == 'upper':
        breach_df = forecast_period[forecast_period['yhat'] > threshold]
        if not breach_df.empty:
            threshold_breached = True
            first_breach_idx = breach_df.index[0]
            forecast_start_idx = forecast_period.index[0]
            points_to_breach = first_breach_idx - forecast_start_idx
            days_to_threshold = (points_to_breach * 30) / (24 * 60 * 60)

    elif threshold_type == 'lower':
        breach_df = forecast_period[forecast_period['yhat'] < threshold]
        if not breach_df.empty:
            threshold_breached = True
            first_breach_idx = breach_df.index[0]
            forecast_start_idx = forecast_period.index[0]
            points_to_breach = first_breach_idx - forecast_start_idx
            days_to_threshold = (points_to_breach * 30) / (24 * 60 * 60)

    return {
        'current_value': current_value,
        'forecast_mean': forecast_mean,
        'forecast_max': forecast_max,
        'forecast_min': forecast_min,
        'trend_per_day': trend_per_day,
        'threshold_breached': threshold_breached,
        'days_to_threshold': days_to_threshold
    }


def print_forecast_report(metric_key: str, config: dict, analysis: dict, periods: int) -> None:
    """Print forecast report for a metric."""
    fmt = config['format']
    unit = config['unit']

    print(f"\n{config['name']} Forecast:")

    if analysis['current_value'] is not None:
        print(f"   Current: {analysis['current_value']:{fmt}}{unit}")

    forecast_range = f"{analysis['forecast_min']:{fmt}}{unit} - {analysis['forecast_max']:{fmt}}{unit}"
    print(f"   {periods}-day prediction: {analysis['forecast_mean']:{fmt}}{unit} (range: {forecast_range})")

    # Trend analysis
    trend = analysis['trend_per_day']
    if abs(trend) > 0.01:
        arrow = "^" if trend > 0 else "v"
        direction = "Increasing" if trend > 0 else "Decreasing"
        total_change = trend * periods
        print(f"   Trend: {arrow} {direction} ({total_change:+{fmt}}{unit} over {periods} days)")
    else:
        print(f"   Trend: - Stable (minimal change)")

    # Threshold status
    threshold = config['threshold']
    threshold_type = config['threshold_type']

    if analysis['threshold_breached']:
        days = analysis['days_to_threshold']

        if threshold_type == 'upper':
            threshold_msg = f"will exceed {threshold}{unit}"
        else:
            threshold_msg = f"will drop below {threshold}{unit}"

        # Urgency indicator
        if days < 7:
            urgency = "[CRITICAL]"
        elif days < 14:
            urgency = "[WARNING]"
        else:
            urgency = "[INFO]"

        print(f"   Alert: {urgency} {config['name']} {threshold_msg} in ~{days:.1f} days")

        # Recommendation
        if metric_key == 'disk_usage':
            recommendation = "Plan storage expansion or cleanup"
        elif metric_key == 'cpu_usage':
            recommendation = "Consider scaling up or optimizing workloads"
        elif metric_key == 'memory_usage':
            recommendation = "Investigate memory leaks or add more RAM"
        else:
            recommendation = "Review capacity planning"

        print(f"   Recommendation: {recommendation}")
    else:
        if threshold_type == 'upper':
            status_msg = f"will not exceed {threshold}{unit}"
        else:
            status_msg = f"will not drop below {threshold}{unit}"

        print(f"   Status: [OK] {config['name']} {status_msg} within {periods} days")


def prompt_forecast_horizon() -> int:
    """Ask user for forecast horizon."""
    print("\nSelect forecast horizon:")
    print("   1) 7 days (short-term planning)")
    print("   2) 14 days (capacity orders)")
    print("   3) 30 days (quarterly planning)")
    print("   4) Custom")

    while True:
        try:
            choice = input("\nEnter choice (1-4) [default: 1]: ").strip() or "1"

            if choice == '1':
                return 7
            elif choice == '2':
                return 14
            elif choice == '3':
                return 30
            elif choice == '4':
                days = input("Enter number of days (1-90): ").strip()
                days = int(days)
                if 1 <= days <= 90:
                    return days
                else:
                    print("   Please enter a value between 1 and 90")
            else:
                print("   Invalid choice, please enter 1-4")

        except (ValueError, KeyboardInterrupt):
            print("\n   Using default: 7 days")
            return 7


def main() -> int:
    """Main forecasting workflow."""
    print_header("AI-Driven Forecasting - Generate Predictions")

    # Check if model directory exists
    if not os.path.exists(MODEL_DIR):
        print(f"Error: Model directory not found: {MODEL_DIR}")
        print("\nPlease train models first:")
        print("   python3 scripts/train_forecasting_model.py")
        return 1

    # Load all available models
    print("\n[Step 1] Loading trained models...")
    models = {}
    for metric_key, config in METRICS_CONFIG.items():
        model = load_model(metric_key)
        if model:
            models[metric_key] = model
            print(f"   Loaded model for {config['name']}")
        else:
            print(f"   Model not found for {config['name']}")

    if not models:
        print("\nError: No trained models found!")
        print("Please train models first:")
        print("   python3 scripts/train_forecasting_model.py")
        return 1

    print(f"\n   Loaded {len(models)} model(s)")

    # Connect to Prometheus
    print("\n[Step 2] Connecting to Prometheus...")
    prom = connect_to_prometheus()
    if prom:
        print("   Connected to Prometheus")
    else:
        print("   Could not connect - will use training end values")

    # Get forecast horizon
    periods = prompt_forecast_horizon()

    print(f"\n[Step 3] Generating {periods}-day forecasts...")

    # Generate forecasts
    forecast_results = {}

    for metric_key, model in models.items():
        config = METRICS_CONFIG[metric_key]

        print(f"   Processing {config['name']}...")

        # Get current value
        current_value = get_current_value(prom, config)

        # Generate forecast
        forecast = generate_forecast(model, metric_key, config, periods=periods)

        if forecast is None:
            print(f"   Failed to generate forecast for {config['name']}")
            continue

        # Analyze forecast
        analysis = analyze_forecast(forecast, config, current_value, periods=periods)

        forecast_results[metric_key] = {
            'forecast': forecast,
            'analysis': analysis
        }

    # Print reports
    print_header(f"{periods}-Day Forecast Results")

    for metric_key, results in forecast_results.items():
        config = METRICS_CONFIG[metric_key]
        print_forecast_report(metric_key, config, results['analysis'], periods)

    # Summary
    print_header("Summary")

    alerts = []
    ok_metrics = []

    for metric_key, results in forecast_results.items():
        config = METRICS_CONFIG[metric_key]
        analysis = results['analysis']

        if analysis['threshold_breached']:
            alerts.append({
                'metric': config['name'],
                'days': analysis['days_to_threshold']
            })
        else:
            ok_metrics.append(config['name'])

    if alerts:
        print(f"\nCapacity Alerts ({len(alerts)}):")
        alerts.sort(key=lambda x: x['days'])
        for alert in alerts:
            urgency = "[CRITICAL]" if alert['days'] < 7 else "[WARNING]" if alert['days'] < 14 else "[INFO]"
            print(f"   {urgency} {alert['metric']}: Action needed in ~{alert['days']:.1f} days")

    if ok_metrics:
        print(f"\nHealthy Metrics ({len(ok_metrics)}):")
        for metric in ok_metrics:
            print(f"   [OK] {metric}")

    print("\n" + "=" * 70)
    print("\nNext steps:")
    print("   - Review forecasts weekly and retrain models monthly")
    print("   - Compare predictions to actual values to validate accuracy")
    print("   - View detailed metrics in Grafana dashboard")
    print("\n" + "=" * 70 + "\n")

    return 0


if __name__ == "__main__":
    exit(main())
