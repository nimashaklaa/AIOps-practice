#!/usr/bin/env python3
"""
AI-Powered Anomaly Detection - Live Detection Script
AIOps Stack

This script loads a trained IsolationForest model and uses it to detect
anomalies in live CPU metrics from Prometheus.

Usage:
    python3 scripts/detect_anomalies.py
"""

import os
import pickle
import warnings
import time
from datetime import datetime, timedelta

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from prometheus_api_client import PrometheusConnect

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Configuration
PROMETHEUS_URL = os.getenv("PROMETHEUS_URL", "http://localhost:9090")
MODEL_PATH = os.getenv("MODEL_PATH", "models/anomaly_model.pkl")
CHECK_INTERVAL = 15  # Seconds between checks

# PromQL query for CPU usage percentage
METRICS_QUERY = '100 - (avg(rate(node_cpu_seconds_total{mode="idle"}[5m])) * 100)'


def print_header(text: str) -> None:
    """Print a formatted header."""
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70)


def load_model(path: str) -> IsolationForest:
    """Load trained model from disk."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model not found at {path}. Run train_anomaly_model.py first."
        )

    with open(path, 'rb') as f:
        model = pickle.load(f)

    print(f"   Loaded model from: {path}")
    return model


def fetch_recent_metrics(prom: PrometheusConnect, minutes: int = 5) -> pd.DataFrame:
    """
    Fetch recent CPU usage metrics from Prometheus.

    Args:
        prom: Prometheus connection
        minutes: Number of minutes of historical data to fetch

    Returns:
        DataFrame with timestamp and cpu_usage columns
    """
    end_time = datetime.now()
    start_time = end_time - timedelta(minutes=minutes)

    result = prom.custom_query_range(
        query=METRICS_QUERY,
        start_time=start_time,
        end_time=end_time,
        step='15s'
    )

    if not result:
        return pd.DataFrame()

    timestamps = []
    values = []

    for sample in result[0]['values']:
        timestamps.append(datetime.fromtimestamp(sample[0]))
        values.append(float(sample[1]))

    return pd.DataFrame({
        'timestamp': timestamps,
        'cpu_usage': values
    })


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create features matching the training features."""
    df['rolling_mean'] = df['cpu_usage'].rolling(window=5, min_periods=1).mean()
    df['rolling_std'] = df['cpu_usage'].rolling(window=5, min_periods=1).std().fillna(0)
    df['rate_of_change'] = df['cpu_usage'].diff().fillna(0)
    df['hour'] = df['timestamp'].dt.hour
    return df.dropna()


def detect_anomalies(model: IsolationForest, df: pd.DataFrame) -> pd.DataFrame:
    """
    Use trained model to detect anomalies.

    Args:
        model: Trained IsolationForest model
        df: DataFrame with features

    Returns:
        DataFrame with anomaly predictions added
    """
    feature_columns = ['cpu_usage', 'rolling_mean', 'rolling_std', 'rate_of_change', 'hour']
    X = df[feature_columns]

    # Predict: 1 = normal, -1 = anomaly
    predictions = model.predict(X)
    scores = model.decision_function(X)

    df['is_anomaly'] = predictions == -1
    df['anomaly_score'] = scores

    return df


def print_status(df: pd.DataFrame) -> None:
    """Print current status with anomaly information."""
    if df.empty:
        print(f"[{datetime.now():%H:%M:%S}] No data available")
        return

    latest = df.iloc[-1]
    cpu = latest['cpu_usage']
    is_anomaly = latest['is_anomaly']
    score = latest['anomaly_score']

    # Count recent anomalies
    recent_anomalies = df['is_anomaly'].sum()

    if is_anomaly:
        status = "ANOMALY DETECTED"
        color = "\033[91m"  # Red
    else:
        status = "Normal"
        color = "\033[92m"  # Green
    reset = "\033[0m"

    print(f"[{datetime.now():%H:%M:%S}] CPU: {cpu:5.1f}% | Score: {score:+.3f} | "
          f"Status: {color}{status}{reset} | Recent anomalies: {recent_anomalies}/20")


def continuous_monitoring(prom: PrometheusConnect, model: IsolationForest) -> None:
    """Run continuous anomaly detection."""
    print("\nStarting continuous monitoring...")
    print("Press Ctrl+C to stop\n")
    print("-" * 70)

    try:
        while True:
            # Fetch recent data
            df = fetch_recent_metrics(prom, minutes=5)

            if not df.empty:
                # Engineer features and detect anomalies
                df = engineer_features(df)
                if not df.empty:
                    df = detect_anomalies(model, df)
                    print_status(df)

                    # If anomaly detected, show more details
                    if df.iloc[-1]['is_anomaly']:
                        latest = df.iloc[-1]
                        print(f"         Details: cpu={latest['cpu_usage']:.1f}%, "
                              f"mean={latest['rolling_mean']:.1f}%, "
                              f"std={latest['rolling_std']:.1f}, "
                              f"change={latest['rate_of_change']:+.1f}")
            else:
                print(f"[{datetime.now():%H:%M:%S}] Waiting for data...")

            time.sleep(CHECK_INTERVAL)

    except KeyboardInterrupt:
        print("\n\nMonitoring stopped.")


def main() -> int:
    """Main detection workflow."""
    print_header("AI-Powered Anomaly Detection - Live Monitoring")

    try:
        # Load model
        print("\n[Step 1] Loading trained model")
        model = load_model(MODEL_PATH)

        # Connect to Prometheus
        print("\n[Step 2] Connecting to Prometheus")
        prom = PrometheusConnect(url=PROMETHEUS_URL, disable_ssl=True)
        prom.check_prometheus_connection()
        print("   Successfully connected to Prometheus")

        # Start monitoring
        print("\n[Step 3] Starting anomaly detection")
        continuous_monitoring(prom, model)

        return 0

    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("\nRun the training script first:")
        print("   python3 scripts/train_anomaly_model.py")
        return 1
    except Exception as e:
        print(f"\nError: {str(e)}")
        return 1


if __name__ == "__main__":
    exit(main())
