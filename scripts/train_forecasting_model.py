#!/usr/bin/env python3
"""
AI-Driven Forecasting - Model Training Script
AIOps Stack

This script trains Prophet time-series forecasting models on historical
metrics from Prometheus. It learns trends and patterns to enable
proactive capacity planning.

Usage:
    python3 scripts/train_forecasting_model.py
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
TRAINING_HOURS = 1  # Use last 1 hour of data for training
MIN_DATA_POINTS = 20  # Minimum data points required

# Metrics to forecast
METRICS_CONFIG = {
    'cpu_usage': {
        'query': '100 - (avg(rate(node_cpu_seconds_total{mode="idle"}[5m])) * 100)',
        'name': 'CPU Usage',
        'unit': '%',
        'threshold': 80,
        'threshold_type': 'upper'
    },
    'memory_usage': {
        'query': '(1 - node_memory_MemAvailable_bytes / node_memory_MemTotal_bytes) * 100',
        'name': 'Memory Usage',
        'unit': '%',
        'threshold': 85,
        'threshold_type': 'upper'
    },
    'disk_usage': {
        'query': '(1 - node_filesystem_avail_bytes{fstype=~"ext4|xfs|btrfs|apfs"} / node_filesystem_size_bytes{fstype=~"ext4|xfs|btrfs|apfs"}) * 100',
        'name': 'Disk Usage',
        'unit': '%',
        'threshold': 90,
        'threshold_type': 'upper'
    }
}


def print_header(text: str) -> None:
    """Print a formatted header."""
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70)


def print_step(step_num: int, text: str) -> None:
    """Print a formatted step."""
    print(f"\n[Step {step_num}] {text}")


def connect_to_prometheus() -> PrometheusConnect:
    """Connect to Prometheus API."""
    try:
        prom = PrometheusConnect(url=PROMETHEUS_URL, disable_ssl=True)
        prom.check_prometheus_connection()
        return prom
    except Exception as e:
        print(f"Error connecting to Prometheus: {e}")
        print("Make sure Prometheus is running: docker compose ps")
        sys.exit(1)


def fetch_metric_data(prom: PrometheusConnect, metric_key: str, config: dict, hours: int) -> pd.DataFrame:
    """Fetch historical metric data from Prometheus."""
    try:
        end_time = datetime.now()
        start_time = end_time - timedelta(hours=hours)

        result = prom.custom_query_range(
            query=config['query'],
            start_time=start_time,
            end_time=end_time,
            step='30s'  # 30-second resolution
        )

        if not result or len(result) == 0:
            print(f"   Warning: No data returned for {config['name']}")
            return None

        values = result[0]['values']

        if len(values) < MIN_DATA_POINTS:
            print(f"   Warning: Insufficient data for {config['name']}: {len(values)} points")
            print(f"   (Need at least {MIN_DATA_POINTS} points)")
            return None

        df = pd.DataFrame(values, columns=['timestamp', 'value'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
        df['value'] = pd.to_numeric(df['value'], errors='coerce')
        df = df.dropna()

        if len(df) < MIN_DATA_POINTS:
            print(f"   Warning: Insufficient valid data after cleaning: {len(df)} points")
            return None

        print(f"   Fetched {len(df)} data points")
        print(f"   Time range: {df['timestamp'].min()} to {df['timestamp'].max()}")
        print(f"   Current value: {df['value'].iloc[-1]:.2f}{config['unit']}")
        print(f"   Mean: {df['value'].mean():.2f}, Std: {df['value'].std():.2f}")

        return df

    except Exception as e:
        print(f"   Error fetching {config['name']}: {e}")
        return None


def prepare_prophet_data(df: pd.DataFrame, config: dict, metric_key: str) -> pd.DataFrame:
    """Convert DataFrame to Prophet format (ds, y)."""
    prophet_df = pd.DataFrame({
        'ds': df['timestamp'],
        'y': df['value']
    })

    # For percentage metrics, set cap and floor
    if config.get('unit') == '%':
        prophet_df['cap'] = 100.0
        if metric_key == 'cpu_usage':
            prophet_df['floor'] = 1.0  # CPU can't be 0% on running system
        else:
            prophet_df['floor'] = 0.0

    return prophet_df


def train_prophet_model(df: pd.DataFrame, config: dict, metric_key: str) -> Prophet:
    """Train Prophet model on historical data."""
    try:
        prophet_df = prepare_prophet_data(df, config, metric_key)

        # Use logistic growth for percentage metrics
        is_percentage = config.get('unit') == '%'
        growth_type = 'logistic' if is_percentage else 'linear'

        # Conservative settings for lab environment
        model = Prophet(
            growth=growth_type,
            daily_seasonality=False,
            weekly_seasonality=False,
            yearly_seasonality=False,
            n_changepoints=3,
            changepoint_prior_scale=0.001,
            interval_width=0.95,
            mcmc_samples=0,
            uncertainty_samples=100
        )

        print(f"   Training on {len(prophet_df)} data points...")
        model.fit(prophet_df)

        if not hasattr(model, 'params') or model.params is None:
            print(f"   Error: Model training failed - params is None")
            return None

        # Analyze learned patterns
        data_mean = prophet_df['y'].mean()
        data_std = prophet_df['y'].std()
        trend = prophet_df['y'].iloc[-1] - prophet_df['y'].iloc[0]

        print(f"   Model trained successfully")
        print(f"   Baseline: mean={data_mean:.2f}, std={data_std:.2f}")
        print(f"   Observed trend: {trend:+.2f}")
        print(f"   Growth type: {growth_type}")

        return model

    except Exception as e:
        print(f"   Error training model: {e}")
        return None


def save_model(model: Prophet, metric_key: str) -> str:
    """Save trained model to disk."""
    try:
        os.makedirs(MODEL_DIR, exist_ok=True)
        model_path = os.path.join(MODEL_DIR, f"{metric_key}_forecast_model.pkl")

        with open(model_path, 'wb') as f:
            pickle.dump(model, f)

        print(f"   Model saved: {model_path}")
        return model_path

    except Exception as e:
        print(f"   Error saving model: {e}")
        return None


def main() -> int:
    """Main training workflow."""
    print_header("AI-Driven Forecasting - Model Training")

    print("\nThis script will:")
    print("   1. Connect to Prometheus")
    print(f"   2. Fetch {TRAINING_HOURS} hour(s) of metrics")
    print("   3. Train Prophet forecasting models")
    print("   4. Save models for capacity prediction")

    # Step 1: Connect to Prometheus
    print_step(1, "Connecting to Prometheus")
    prom = connect_to_prometheus()
    print("   Successfully connected to Prometheus")

    # Track results
    trained_models = {}
    failed_metrics = []

    # Step 2-3: Fetch data and train models
    step = 2
    for metric_key, config in METRICS_CONFIG.items():
        print_step(step, f"Training {config['name']} forecasting model")

        # Fetch data
        df = fetch_metric_data(prom, metric_key, config, TRAINING_HOURS)

        if df is None:
            failed_metrics.append(metric_key)
            step += 1
            continue

        # Train model
        model = train_prophet_model(df, config, metric_key)

        if model is None:
            failed_metrics.append(metric_key)
            step += 1
            continue

        # Save model
        model_path = save_model(model, metric_key)

        if model_path:
            trained_models[metric_key] = {
                'model_path': model_path,
                'name': config['name'],
                'data_points': len(df)
            }

        step += 1

    # Summary
    print_header("Training Summary")

    if trained_models:
        print(f"\nSuccessfully trained {len(trained_models)} model(s):\n")
        for metric_key, info in trained_models.items():
            print(f"   - {info['name']}")
            print(f"     Model: {info['model_path']}")
            print(f"     Training data: {info['data_points']} points")

    if failed_metrics:
        print(f"\nFailed to train {len(failed_metrics)} model(s):")
        for metric_key in failed_metrics:
            print(f"   - {METRICS_CONFIG[metric_key]['name']}")

    if trained_models:
        print("\nModels are ready for forecasting!")
        print("\nNext step: Generate forecasts")
        print("   python3 scripts/forecast_metrics.py")
    else:
        print("\nNo models were trained successfully")
        print("   Check Prometheus has data: docker compose logs prometheus")
        return 1

    print("\n" + "=" * 70 + "\n")
    return 0


if __name__ == "__main__":
    exit(main())
