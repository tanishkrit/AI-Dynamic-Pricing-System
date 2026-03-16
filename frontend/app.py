"""
Flask Backend — FreshKart Quick Delivery Platform
==================================================
REST API for live RL-driven pricing, product catalog with
vegetables and fruits, cart/orders, and analytics dashboard.
"""

import os
import sys
import json
import time
import numpy as np
from threading import Thread
from flask import Flask, render_template, jsonify, request
from flask_cors import CORS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    ALL_PRODUCTS, VEGETABLES, FRUITS,
    PRICE_ACTIONS, TIME_OF_DAY, WEATHER_CONDITIONS,
    DAY_TYPES, SUPPLIER_AVAILABILITY, MODEL_SAVE_DIR, LOG_DIR,
    MAX_EPISODES, INITIAL_STOCK, CURRENT_SEASON, get_seasonal_factor,
)
from environment.pricing_env import VegetablePricingEnv
from agent.dqn_agent import DQNAgent
from training.train import train_all_vegetables

app = Flask(
    __name__,
    template_folder=os.path.join(os.path.dirname(__file__), "templates"),
    static_folder=os.path.join(os.path.dirname(__file__), "static"),
)
CORS(app)

# ─────────────────────────────────────────────
# Global simulation state
# ─────────────────────────────────────────────
agents = {}
envs = {}
live_prices = {}
live_inventory = {}
price_history = {}
demand_history = {}
revenue_history = {}

simulation_running = False
simulation_step = 0
simulation_day = 1
current_weather = 0
current_time_of_day = 0
current_day_type = 0

training_in_progress = False
training_progress = {"current_veg": "", "episode": 0, "total": 0, "done": False}


def _init_simulation():
    """Initialise agents and environments for ALL products (vegetables + fruits)."""
    global live_prices, live_inventory, price_history, demand_history, revenue_history
    global simulation_step, simulation_day, current_weather, current_time_of_day, current_day_type

    rng = np.random.default_rng(int(time.time()) % 10000)
    current_weather = int(rng.integers(0, 4))
    current_day_type = int(rng.choice([0, 1], p=[5 / 7, 2 / 7]))
    current_time_of_day = 0
    simulation_step = 0
    simulation_day = 1

    for name, info in ALL_PRODUCTS.items():
        agent = DQNAgent()
        model_path = os.path.join(MODEL_SAVE_DIR, f"dqn_{name}.pt")
        if os.path.exists(model_path):
            agent.load(model_path)
            agent.epsilon = 0.0
        agents[name] = agent

        env = VegetablePricingEnv(vegetable_name=name)
        env.reset()
        envs[name] = env

        # Apply seasonal cost adjustment to starting price
        _, cost_mult = get_seasonal_factor(info.get("season", "all_year"))
        seasonal_base = round(info["base_price"] * cost_mult, 2)
        live_prices[name] = seasonal_base
        live_inventory[name] = INITIAL_STOCK
        price_history[name] = [seasonal_base]
        demand_history[name] = [0]
        revenue_history[name] = [0]


def _simulation_tick():
    """Advance one time step for all products."""
    global simulation_step, simulation_day, current_time_of_day, current_weather, current_day_type

    rng = np.random.default_rng()

    for name in ALL_PRODUCTS:
        env = envs[name]
        agent = agents[name]

        state = env._get_state()
        action = agent.select_action(state, greedy=True)
        next_state, reward, done, info = env.step(action)

        live_prices[name] = info["price"]
        live_inventory[name] = info["inventory"]
        price_history[name].append(info["price"])
        demand_history[name].append(info["demand"])
        revenue_history[name].append(info["revenue"])

        if done:
            env.reset()

    current_time_of_day = simulation_step % 4
    simulation_step += 1
    if simulation_step % 4 == 0:
        simulation_day += 1
        current_weather = int(rng.integers(0, 4))
        current_day_type = int(rng.choice([0, 1], p=[5 / 7, 2 / 7]))


_init_simulation()


# ─────────────────────────────────────────────
# ROUTES — Pages
# ─────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


# ─────────────────────────────────────────────
# API — Products & Prices
# ─────────────────────────────────────────────

@app.route("/api/products")
def api_products():
    """Return ALL products with live RL prices, stock, seasonal info, and images."""
    products = []
    for name, info in ALL_PRODUCTS.items():
        base = info["base_price"]
        _, cost_mult = get_seasonal_factor(info.get("season", "all_year"))
        seasonal_base = round(base * cost_mult, 2)
        current = live_prices.get(name, seasonal_base)
        discount_pct = round((1 - current / seasonal_base) * 100, 1) if current < seasonal_base else 0
        price_up_pct = round((current / seasonal_base - 1) * 100, 1) if current > seasonal_base else 0
        products.append({
            "id": name,
            "name": name.replace("_", " ").title(),
            "unit": info["unit"],
            "category": info.get("category", "vegetable"),
            "season": info.get("season", "all_year"),
            "season_label": info.get("season_label", ""),
            "image": info.get("image", ""),
            "base_price": base,
            "seasonal_base": seasonal_base,
            "current_price": round(current, 2),
            "discount_pct": discount_pct,
            "price_up_pct": price_up_pct,
            "stock": live_inventory.get(name, 0),
            "freshness": round(envs[name].freshness, 2) if name in envs else 1.0,
            "shelf_life_days": info["shelf_life_days"],
            "in_season": info.get("season", "all_year") in ("all_year", CURRENT_SEASON),
            "current_season": CURRENT_SEASON,
        })
    return jsonify(products)


@app.route("/api/market-status")
def api_market_status():
    return jsonify({
        "time_of_day": TIME_OF_DAY.get(current_time_of_day, "Morning"),
        "time_of_day_id": current_time_of_day,
        "day_type": DAY_TYPES.get(current_day_type, "Weekday"),
        "weather": WEATHER_CONDITIONS.get(current_weather, "Clear"),
        "weather_id": current_weather,
        "simulation_day": simulation_day,
        "simulation_step": simulation_step,
        "current_season": CURRENT_SEASON,
    })


@app.route("/api/tick", methods=["POST"])
def api_tick():
    _simulation_tick()
    return jsonify({"status": "ok", "step": simulation_step})


@app.route("/api/price-history/<name>")
def api_price_history(name):
    if name not in ALL_PRODUCTS:
        return jsonify({"error": "Unknown product"}), 404
    return jsonify({
        "product": name,
        "prices": price_history.get(name, []),
        "demand": demand_history.get(name, []),
        "revenue": revenue_history.get(name, []),
    })


@app.route("/api/analytics")
def api_analytics():
    analytics = {}
    for name, info in ALL_PRODUCTS.items():
        prices = price_history.get(name, [])
        demands = demand_history.get(name, [])
        revenues = revenue_history.get(name, [])
        analytics[name] = {
            "name": name.replace("_", " ").title(),
            "category": info.get("category", "vegetable"),
            "season": info.get("season", "all_year"),
            "image": info.get("image", ""),
            "current_price": live_prices.get(name, info["base_price"]),
            "base_price": info["base_price"],
            "avg_price": round(np.mean(prices), 2) if prices else 0,
            "min_price": round(min(prices), 2) if prices else 0,
            "max_price": round(max(prices), 2) if prices else 0,
            "total_revenue": round(sum(revenues), 2),
            "total_demand": sum(demands),
            "current_stock": live_inventory.get(name, 0),
            "price_history": prices[-50:],
            "demand_history": demands[-50:],
            "revenue_history": revenues[-50:],
        }
    return jsonify(analytics)


# ─────────────────────────────────────────────
# API — Training
# ─────────────────────────────────────────────

@app.route("/api/train", methods=["POST"])
def api_train():
    global training_in_progress, training_progress
    if training_in_progress:
        return jsonify({"status": "already_running", "progress": training_progress})
    episodes = request.json.get("episodes", 200) if request.json else 200

    def _run():
        global training_in_progress, training_progress
        training_in_progress = True
        training_progress = {"current_veg": "", "episode": 0, "total": episodes, "done": False}
        try:
            train_all_vegetables(num_episodes=episodes)
            training_progress["done"] = True
            _init_simulation()
        finally:
            training_in_progress = False

    Thread(target=_run, daemon=True).start()
    return jsonify({"status": "started", "episodes": episodes})

@app.route("/api/train/status")
def api_train_status():
    return jsonify({"in_progress": training_in_progress, "progress": training_progress})

@app.route("/api/training-history")
def api_training_history():
    log_path = os.path.join(LOG_DIR, "training_history.json")
    if os.path.exists(log_path):
        with open(log_path) as f:
            return jsonify(json.load(f))
    return jsonify({})


# ─────────────────────────────────────────────
# API — Cart & Orders
# ─────────────────────────────────────────────

orders = []

@app.route("/api/order", methods=["POST"])
def api_place_order():
    data = request.json
    items = data.get("items", [])
    total = 0
    order_items = []
    for item in items:
        pid = item["id"]
        qty = item.get("qty", 1)
        if pid in live_prices:
            price = live_prices[pid]
            available = live_inventory.get(pid, 0)
            fulfilled = min(qty, available)
            live_inventory[pid] = available - fulfilled
            subtotal = round(price * fulfilled, 2)
            total += subtotal
            order_items.append({
                "id": pid,
                "name": pid.replace("_", " ").title(),
                "qty": fulfilled,
                "price": price,
                "subtotal": subtotal,
                "image": ALL_PRODUCTS[pid].get("image", ""),
            })
    order = {
        "order_id": len(orders) + 1,
        "items": order_items,
        "total": round(total, 2),
        "timestamp": time.time(),
    }
    orders.append(order)
    return jsonify(order)

@app.route("/api/orders")
def api_orders():
    return jsonify(orders)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
