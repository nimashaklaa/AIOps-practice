# AIOps Stack

A complete AIOps (AI for IT Operations) monitoring stack with ML-based anomaly detection.

## Components

| Component       | Port  | Description                              |
|-----------------|-------|------------------------------------------|
| Prometheus      | 9090  | Metrics collection and storage           |
| Grafana         | 3000  | Visualization dashboards                 |
| Node Exporter   | 9100  | System metrics (CPU, memory, disk, etc.) |
| ML Scripts      | -     | IsolationForest anomaly detection        |

## Quick Start

### 1. Start the Monitoring Stack

```bash
docker-compose up -d
```

### 2. Verify Services

- **Prometheus**: http://localhost:9090
- **Grafana**: http://localhost:3000 (login: admin/admin)
- **Node Exporter**: http://localhost:9100/metrics

### 3. Set Up Python Environment

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 4. Train the Anomaly Detection Model

Wait a few minutes for Prometheus to collect data, then:

```bash
python3 scripts/train_anomaly_model.py
```

### 5. Run Live Anomaly Detection

```bash
python3 scripts/detect_anomalies.py
```

### 6. Test with CPU Load (Optional)

In another terminal, generate CPU load to trigger anomalies:

```bash
python3 scripts/generate_load.py --workers 4 --duration 120
```

## Project Structure

```
aiops/
├── docker-compose.yml          # Docker services
├── requirements.txt            # Python dependencies
├── prometheus/
│   ├── prometheus.yml          # Prometheus config
│   └── alerts.yml              # Alert rules
├── grafana/
│   └── provisioning/
│       ├── datasources/        # Prometheus datasource
│       └── dashboards/         # Pre-built dashboards
├── scripts/
│   ├── train_anomaly_model.py  # ML model training
│   ├── detect_anomalies.py     # Live anomaly detection
│   └── generate_load.py        # Test load generator
└── models/
    └── anomaly_model.pkl       # Trained model (after training)
```

## How It Works

### Traditional Monitoring (Reactive)
- Set fixed thresholds (e.g., "alert if CPU > 80%")
- Wait for breach
- Investigate after users are affected

### AI-Powered Monitoring (Proactive)
- ML learns what "normal" looks like for your system
- Detects unusual patterns even below thresholds
- Catches issues before they impact users

### IsolationForest Algorithm

The ML model uses IsolationForest, which works by:

1. Building random decision trees
2. Counting how many splits needed to isolate each point
3. Anomalies are isolated quickly (short path)
4. Normal points need more splits (long path)

### Features Used

| Feature         | Description                           |
|-----------------|---------------------------------------|
| cpu_usage       | Current CPU usage percentage          |
| rolling_mean    | Average CPU over last ~75 seconds     |
| rolling_std     | CPU volatility/variability            |
| rate_of_change  | How fast CPU is changing              |
| hour            | Time of day (for daily patterns)      |

## Useful Queries

Run these in Prometheus (http://localhost:9090):

```promql
# CPU usage percentage
100 - (avg(rate(node_cpu_seconds_total{mode="idle"}[5m])) * 100)

# Memory usage percentage
(1 - node_memory_MemAvailable_bytes / node_memory_MemTotal_bytes) * 100

# Disk usage percentage
(1 - node_filesystem_avail_bytes{mountpoint="/"} / node_filesystem_size_bytes{mountpoint="/"}) * 100

# Check if targets are up
up
```

## Stopping the Stack

```bash
docker-compose down
```

To remove all data:

```bash
docker-compose down -v
```
