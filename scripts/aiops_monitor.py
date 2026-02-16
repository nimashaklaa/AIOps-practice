#!/usr/bin/env python3
"""
Unified AIOps Monitor - Anomaly Detection + Forecasting
AIOps Stack

This script provides a unified interface for both:
1. Real-time anomaly detection (IsolationForest)
2. Capacity forecasting (Prophet)

It combines reactive monitoring (detecting unusual behavior now) with
proactive planning (predicting resource exhaustion).

Usage:
    python3 scripts/aiops_monitor.py

Modes:
    1. Full Analysis    - Run anomaly detection + forecasting together
    2. Real-time Monitor - Continuous anomaly detection only
    3. Capacity Forecast - Generate forecasts only
    4. Train All Models  - Train both anomaly + forecasting models
    5. Health Check      - Quick system status
"""

import os
import sys
import pickle
import warnings
import logging
import time
from datetime import datetime, timedelta

# Suppress warnings
warnings.filterwarnings('ignore')
logging.getLogger('prophet').setLevel(logging.ERROR)
logging.getLogger('cmdstanpy').setLevel(logging.ERROR)

try:
    import pandas as pd
    import numpy as np
    from prometheus_api_client import PrometheusConnect
    from sklearn.ensemble import IsolationForest
except ImportError as e:
    print(f"Error: Missing required package: {e}")
    print("\nPlease install packages:")
    print("   pip install -r requirements.txt")
    sys.exit(1)

# Try to import Prophet (optional for forecasting)
PROPHET_AVAILABLE = False
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    pass


# Configuration
PROMETHEUS_URL = os.getenv("PROMETHEUS_URL", "http://localhost:9090")
ANOMALY_MODEL_PATH = os.getenv("ANOMALY_MODEL_PATH", "models/anomaly_model.pkl")
FORECAST_MODEL_DIR = os.getenv("FORECAST_MODEL_DIR", "models/forecasting")

# Metrics configuration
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


def print_section(text: str) -> None:
    """Print a section divider."""
    print(f"\n--- {text} ---\n")


def connect_to_prometheus() -> PrometheusConnect:
    """Connect to Prometheus API."""
    try:
        prom = PrometheusConnect(url=PROMETHEUS_URL, disable_ssl=True)
        prom.check_prometheus_connection()
        return prom
    except Exception as e:
        print(f"Error connecting to Prometheus: {e}")
        return None


def get_current_metrics(prom: PrometheusConnect) -> dict:
    """Fetch current values for all metrics."""
    metrics = {}
    for key, config in METRICS_CONFIG.items():
        try:
            result = prom.custom_query(query=config['query'])
            if result and len(result) > 0:
                metrics[key] = float(result[0]['value'][1])
            else:
                metrics[key] = None
        except Exception:
            metrics[key] = None
    return metrics


# ============================================================================
# ANOMALY DETECTION
# ============================================================================

def load_anomaly_model() -> IsolationForest:
    """Load trained anomaly detection model."""
    if not os.path.exists(ANOMALY_MODEL_PATH):
        return None
    try:
        with open(ANOMALY_MODEL_PATH, 'rb') as f:
            return pickle.load(f)
    except Exception:
        return None


def fetch_recent_cpu_metrics(prom: PrometheusConnect, minutes: int = 5) -> pd.DataFrame:
    """Fetch recent CPU metrics for anomaly detection."""
    end_time = datetime.now()
    start_time = end_time - timedelta(minutes=minutes)

    result = prom.custom_query_range(
        query=METRICS_CONFIG['cpu_usage']['query'],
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

    return pd.DataFrame({'timestamp': timestamps, 'cpu_usage': values})


def engineer_anomaly_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create features for anomaly detection."""
    df['rolling_mean'] = df['cpu_usage'].rolling(window=5, min_periods=1).mean()
    df['rolling_std'] = df['cpu_usage'].rolling(window=5, min_periods=1).std().fillna(0)
    df['rate_of_change'] = df['cpu_usage'].diff().fillna(0)
    df['hour'] = df['timestamp'].dt.hour
    return df.dropna()


def detect_anomalies(model: IsolationForest, df: pd.DataFrame) -> dict:
    """Detect anomalies using trained model."""
    feature_columns = ['cpu_usage', 'rolling_mean', 'rolling_std', 'rate_of_change', 'hour']
    X = df[feature_columns]

    predictions = model.predict(X)
    scores = model.decision_function(X)

    df['is_anomaly'] = predictions == -1
    df['anomaly_score'] = scores

    latest = df.iloc[-1]

    return {
        'cpu_usage': latest['cpu_usage'],
        'is_anomaly': latest['is_anomaly'],
        'anomaly_score': latest['anomaly_score'],
        'recent_anomalies': df['is_anomaly'].sum(),
        'total_samples': len(df)
    }


def run_anomaly_check(prom: PrometheusConnect) -> dict:
    """Run single anomaly detection check."""
    model = load_anomaly_model()
    if model is None:
        return {'status': 'error', 'message': 'Anomaly model not found'}

    df = fetch_recent_cpu_metrics(prom)
    if df.empty:
        return {'status': 'error', 'message': 'No metrics data available'}

    df = engineer_anomaly_features(df)
    if df.empty:
        return {'status': 'error', 'message': 'Insufficient data for analysis'}

    result = detect_anomalies(model, df)
    result['status'] = 'anomaly' if result['is_anomaly'] else 'normal'
    return result


# ============================================================================
# FORECASTING
# ============================================================================

def load_forecast_model(metric_key: str):
    """Load trained forecasting model."""
    if not PROPHET_AVAILABLE:
        return None

    model_path = os.path.join(FORECAST_MODEL_DIR, f"{metric_key}_forecast_model.pkl")
    if not os.path.exists(model_path):
        return None

    try:
        with open(model_path, 'rb') as f:
            return pickle.load(f)
    except Exception:
        return None


def generate_quick_forecast(model, metric_key: str, config: dict, periods: int = 7) -> dict:
    """Generate quick forecast summary."""
    try:
        future_periods = periods * 24 * 60 * 2  # 30-second intervals
        future = model.make_future_dataframe(periods=future_periods, freq='30S')

        if hasattr(model, 'growth') and model.growth == 'logistic':
            future['cap'] = 100.0
            future['floor'] = 1.0 if metric_key == 'cpu_usage' else 0.0

        forecast = model.predict(future)
        forecast_period = forecast.tail(future_periods)

        # Check threshold breach
        threshold = config['threshold']
        threshold_breached = False
        days_to_threshold = None

        if config['threshold_type'] == 'upper':
            breach_df = forecast_period[forecast_period['yhat'] > threshold]
            if not breach_df.empty:
                threshold_breached = True
                first_breach_idx = breach_df.index[0]
                forecast_start_idx = forecast_period.index[0]
                points_to_breach = first_breach_idx - forecast_start_idx
                days_to_threshold = (points_to_breach * 30) / (24 * 60 * 60)

        return {
            'status': 'ok',
            'forecast_mean': forecast_period['yhat'].mean(),
            'forecast_max': forecast_period['yhat'].max(),
            'threshold_breached': threshold_breached,
            'days_to_threshold': days_to_threshold
        }

    except Exception as e:
        return {'status': 'error', 'message': str(e)}


def run_forecast_check(periods: int = 7) -> dict:
    """Run forecast check for all metrics."""
    if not PROPHET_AVAILABLE:
        return {'status': 'error', 'message': 'Prophet not installed'}

    results = {}
    for metric_key, config in METRICS_CONFIG.items():
        model = load_forecast_model(metric_key)
        if model is None:
            results[metric_key] = {'status': 'no_model'}
            continue

        results[metric_key] = generate_quick_forecast(model, metric_key, config, periods)

    return results


# ============================================================================
# UNIFIED ANALYSIS
# ============================================================================

def run_full_analysis(prom: PrometheusConnect) -> None:
    """Run combined anomaly detection + forecasting analysis."""
    print_header("AIOps Full Analysis")
    print(f"Timestamp: {datetime.now():%Y-%m-%d %H:%M:%S}")

    # Current Metrics
    print_section("Current Metrics")
    metrics = get_current_metrics(prom)
    for key, config in METRICS_CONFIG.items():
        value = metrics.get(key)
        if value is not None:
            status = ""
            if config['threshold_type'] == 'upper' and value > config['threshold']:
                status = " [ABOVE THRESHOLD]"
            elif config['threshold_type'] == 'lower' and value < config['threshold']:
                status = " [BELOW THRESHOLD]"
            print(f"   {config['name']}: {value:.1f}{config['unit']}{status}")
        else:
            print(f"   {config['name']}: N/A")

    # Anomaly Detection
    print_section("Anomaly Detection (Real-time)")
    anomaly_result = run_anomaly_check(prom)
    if anomaly_result['status'] == 'error':
        print(f"   Status: {anomaly_result['message']}")
        print("   Run: python3 scripts/train_anomaly_model.py")
    else:
        if anomaly_result['is_anomaly']:
            print(f"   Status: [ANOMALY DETECTED]")
        else:
            print(f"   Status: [NORMAL]")
        print(f"   CPU Usage: {anomaly_result['cpu_usage']:.1f}%")
        print(f"   Anomaly Score: {anomaly_result['anomaly_score']:.3f}")
        print(f"   Recent Anomalies: {anomaly_result['recent_anomalies']}/{anomaly_result['total_samples']}")

    # Capacity Forecasting
    print_section("Capacity Forecasting (7-day)")
    if not PROPHET_AVAILABLE:
        print("   Prophet not installed - forecasting unavailable")
        print("   Run: pip install prophet")
    else:
        forecast_results = run_forecast_check(periods=7)

        alerts = []
        for metric_key, result in forecast_results.items():
            config = METRICS_CONFIG[metric_key]
            if result['status'] == 'no_model':
                print(f"   {config['name']}: No model trained")
            elif result['status'] == 'error':
                print(f"   {config['name']}: Error - {result.get('message', 'Unknown')}")
            else:
                if result['threshold_breached']:
                    days = result['days_to_threshold']
                    urgency = "[CRITICAL]" if days < 7 else "[WARNING]"
                    print(f"   {config['name']}: {urgency} Threshold breach in ~{days:.1f} days")
                    alerts.append({'metric': config['name'], 'days': days})
                else:
                    print(f"   {config['name']}: [OK] No issues predicted")

        if not any(r['status'] == 'ok' for r in forecast_results.values()):
            print("\n   No forecast models found.")
            print("   Run: python3 scripts/train_forecasting_model.py")

    # Summary
    print_section("Summary")

    issues = []
    if anomaly_result.get('is_anomaly'):
        issues.append("Anomaly detected in CPU behavior")
    if PROPHET_AVAILABLE:
        for metric_key, result in forecast_results.items():
            if result.get('threshold_breached'):
                issues.append(f"{METRICS_CONFIG[metric_key]['name']} threshold breach predicted")

    if issues:
        print("   Issues Found:")
        for issue in issues:
            print(f"   - {issue}")
    else:
        print("   [OK] No issues detected")

    print("\n" + "=" * 70 + "\n")


def run_continuous_monitor(prom: PrometheusConnect) -> None:
    """Run continuous anomaly monitoring."""
    print_header("AIOps Continuous Monitor")
    print("Press Ctrl+C to stop\n")

    model = load_anomaly_model()
    if model is None:
        print("Error: Anomaly model not found")
        print("Run: python3 scripts/train_anomaly_model.py")
        return

    print("-" * 70)

    try:
        while True:
            df = fetch_recent_cpu_metrics(prom)
            if not df.empty:
                df = engineer_anomaly_features(df)
                if not df.empty:
                    result = detect_anomalies(model, df)

                    if result['is_anomaly']:
                        status = "[ANOMALY]"
                        color = "\033[91m"  # Red
                    else:
                        status = "[NORMAL]"
                        color = "\033[92m"  # Green
                    reset = "\033[0m"

                    print(f"[{datetime.now():%H:%M:%S}] CPU: {result['cpu_usage']:5.1f}% | "
                          f"Score: {result['anomaly_score']:+.3f} | "
                          f"Status: {color}{status}{reset}")

            time.sleep(15)

    except KeyboardInterrupt:
        print("\n\nMonitoring stopped.")


def run_health_check(prom: PrometheusConnect) -> None:
    """Quick health check of the system."""
    print_header("AIOps Health Check")

    # Prometheus connection
    print("\n[1] Prometheus Connection")
    if prom:
        print("   Status: [OK] Connected")
    else:
        print("   Status: [ERROR] Not connected")

    # Current metrics
    print("\n[2] Current Metrics")
    if prom:
        metrics = get_current_metrics(prom)
        for key, config in METRICS_CONFIG.items():
            value = metrics.get(key)
            if value is not None:
                print(f"   {config['name']}: {value:.1f}{config['unit']} [OK]")
            else:
                print(f"   {config['name']}: [ERROR] No data")
    else:
        print("   [ERROR] Cannot fetch metrics")

    # Anomaly model
    print("\n[3] Anomaly Detection Model")
    if os.path.exists(ANOMALY_MODEL_PATH):
        print(f"   Status: [OK] Found at {ANOMALY_MODEL_PATH}")
    else:
        print(f"   Status: [MISSING] Not trained")
        print("   Fix: python3 scripts/train_anomaly_model.py")

    # Forecasting models
    print("\n[4] Forecasting Models")
    if not PROPHET_AVAILABLE:
        print("   Status: [UNAVAILABLE] Prophet not installed")
        print("   Fix: pip install prophet")
    elif os.path.exists(FORECAST_MODEL_DIR):
        found = 0
        for key in METRICS_CONFIG.keys():
            model_path = os.path.join(FORECAST_MODEL_DIR, f"{key}_forecast_model.pkl")
            if os.path.exists(model_path):
                found += 1
                print(f"   {METRICS_CONFIG[key]['name']}: [OK]")
            else:
                print(f"   {METRICS_CONFIG[key]['name']}: [MISSING]")
        if found == 0:
            print("   Fix: python3 scripts/train_forecasting_model.py")
    else:
        print("   Status: [MISSING] No models trained")
        print("   Fix: python3 scripts/train_forecasting_model.py")

    print("\n" + "=" * 70 + "\n")


def train_all_models(prom: PrometheusConnect) -> None:
    """Train both anomaly and forecasting models."""
    print_header("Train All AIOps Models")

    print("\n[1] Training Anomaly Detection Model...")
    print("    Running: python3 scripts/train_anomaly_model.py")
    os.system("python3 scripts/train_anomaly_model.py")

    if PROPHET_AVAILABLE:
        print("\n[2] Training Forecasting Models...")
        print("    Running: python3 scripts/train_forecasting_model.py")
        os.system("python3 scripts/train_forecasting_model.py")
    else:
        print("\n[2] Forecasting Models: Skipped (Prophet not installed)")

    print_header("Training Complete")


def show_menu() -> str:
    """Display main menu and get user choice."""
    print("\n" + "=" * 70)
    print("  AIOps Unified Monitor")
    print("  Anomaly Detection + Capacity Forecasting")
    print("=" * 70)

    print("\nSelect mode:")
    print("   1) Full Analysis     - Anomaly detection + forecasting summary")
    print("   2) Real-time Monitor - Continuous anomaly detection")
    print("   3) Capacity Forecast - Generate detailed forecasts")
    print("   4) Train All Models  - Train anomaly + forecasting models")
    print("   5) Health Check      - Quick system status")
    print("   q) Quit")

    return input("\nEnter choice (1-5, q): ").strip().lower()


def main() -> int:
    """Main entry point."""
    # Connect to Prometheus
    prom = connect_to_prometheus()

    if len(sys.argv) > 1:
        # Command-line mode
        cmd = sys.argv[1].lower()
        if cmd in ['full', '1']:
            if prom:
                run_full_analysis(prom)
            else:
                print("Error: Could not connect to Prometheus")
                return 1
        elif cmd in ['monitor', '2']:
            if prom:
                run_continuous_monitor(prom)
            else:
                print("Error: Could not connect to Prometheus")
                return 1
        elif cmd in ['forecast', '3']:
            os.system("python3 scripts/forecast_metrics.py")
        elif cmd in ['train', '4']:
            if prom:
                train_all_models(prom)
            else:
                print("Error: Could not connect to Prometheus")
                return 1
        elif cmd in ['health', '5']:
            run_health_check(prom)
        else:
            print(f"Unknown command: {cmd}")
            print("Usage: python3 scripts/aiops_monitor.py [full|monitor|forecast|train|health]")
            return 1
        return 0

    # Interactive mode
    while True:
        choice = show_menu()

        if choice == '1':
            if prom:
                run_full_analysis(prom)
            else:
                print("Error: Could not connect to Prometheus")
        elif choice == '2':
            if prom:
                run_continuous_monitor(prom)
            else:
                print("Error: Could not connect to Prometheus")
        elif choice == '3':
            os.system("python3 scripts/forecast_metrics.py")
        elif choice == '4':
            if prom:
                train_all_models(prom)
            else:
                print("Error: Could not connect to Prometheus")
        elif choice == '5':
            run_health_check(prom)
        elif choice == 'q':
            print("\nGoodbye!")
            break
        else:
            print("\nInvalid choice. Please enter 1-5 or q.")

    return 0


if __name__ == "__main__":
    exit(main())
