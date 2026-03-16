"""
FreshKart — RL-Based Dynamic Vegetable Pricing Platform
========================================================
Main entry point.  Use this script to train models and/or
launch the web application.

Usage:
    python run.py                  # Launch web app (uses existing models if available)
    python run.py --train          # Train models first, then launch web app
    python run.py --train-only     # Train models only (no web server)
    python run.py --episodes 300   # Set number of training episodes
"""

import os
import sys
import argparse

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)


def main():
    parser = argparse.ArgumentParser(
        description="FreshKart — RL Dynamic Vegetable Pricing Platform"
    )
    parser.add_argument(
        "--train", action="store_true",
        help="Train RL models before starting the web server."
    )
    parser.add_argument(
        "--train-only", action="store_true",
        help="Train RL models and exit (don't start web server)."
    )
    parser.add_argument(
        "--episodes", type=int, default=200,
        help="Number of training episodes per vegetable (default: 200)."
    )
    parser.add_argument(
        "--port", type=int, default=5000,
        help="Port for the Flask web server (default: 5000)."
    )
    parser.add_argument(
        "--evaluate", action="store_true",
        help="Run evaluation after training."
    )
    args = parser.parse_args()

    # ── Training ──────────────────────────────
    if args.train or args.train_only:
        print("\n" + "=" * 60)
        print("  🧠 Training DQN Agents for All Vegetables")
        print("=" * 60)
        from training.train import train_all_vegetables
        train_all_vegetables(num_episodes=args.episodes)

        if args.evaluate:
            print("\n" + "=" * 60)
            print("  📊 Running Evaluation vs Static Baseline")
            print("=" * 60)
            from training.evaluate import evaluate_all
            evaluate_all()

        if args.train_only:
            print("\n✓ Training complete. Exiting.")
            return

    # ── Web Server ────────────────────────────
    print("\n" + "=" * 60)
    print(f"  🚀 Starting FreshKart on http://localhost:{args.port}")
    print("=" * 60)
    print("  📦 Shop:      http://localhost:{}/".format(args.port))
    print("  📊 Dashboard: http://localhost:{}/dashboard".format(args.port))
    print("=" * 60 + "\n")

    from frontend.app import app
    app.run(debug=False, port=args.port, host="0.0.0.0")


if __name__ == "__main__":
    main()
