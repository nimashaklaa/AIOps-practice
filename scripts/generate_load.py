#!/usr/bin/env python3
"""
CPU Load Generator for Testing Anomaly Detection
AIOps Stack

This script generates artificial CPU load to test the anomaly detection system.

Usage:
    python3 scripts/generate_load.py
"""

import multiprocessing
import time
import argparse


def cpu_intensive_task(duration: int) -> None:
    """
    Run a CPU-intensive task for a specified duration.

    Args:
        duration: How long to run in seconds
    """
    end_time = time.time() + duration
    while time.time() < end_time:
        # CPU-intensive calculation
        _ = sum(i * i for i in range(10000))


def generate_load(workers: int, duration: int) -> None:
    """
    Generate CPU load using multiple worker processes.

    Args:
        workers: Number of CPU cores to stress
        duration: How long to run in seconds
    """
    print(f"\nStarting CPU load generation...")
    print(f"   Workers: {workers}")
    print(f"   Duration: {duration} seconds")
    print(f"\nThis should trigger anomaly detection if the model is trained.\n")

    processes = []
    for i in range(workers):
        p = multiprocessing.Process(target=cpu_intensive_task, args=(duration,))
        p.start()
        processes.append(p)
        print(f"   Started worker {i + 1}/{workers}")

    print(f"\nLoad running for {duration} seconds...")
    print("Press Ctrl+C to stop early\n")

    try:
        for p in processes:
            p.join()
    except KeyboardInterrupt:
        print("\nStopping early...")
        for p in processes:
            p.terminate()
            p.join()

    print("\nLoad generation complete.")
    print("Check the anomaly detector output to see if anomalies were detected.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CPU load for testing")
    parser.add_argument(
        "-w", "--workers",
        type=int,
        default=2,
        help="Number of CPU workers (default: 2)"
    )
    parser.add_argument(
        "-d", "--duration",
        type=int,
        default=60,
        help="Duration in seconds (default: 60)"
    )

    args = parser.parse_args()

    print("=" * 50)
    print("  CPU Load Generator for AIOps Testing")
    print("=" * 50)

    generate_load(args.workers, args.duration)


if __name__ == "__main__":
    main()
