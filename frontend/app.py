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
    MAX_EPISODES, INITIAL_STOCK, TIME_STEPS_PER_DAY,
    CURRENT_SEASON, get_seasonal_factor,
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
base_procurement_costs = {name: info["procurement_cost"] for name, info in ALL_PRODUCTS.items()}

# Optional global overrides from the Test page.
test_factor_overrides = {
    "time_of_day": None,
    "day_type": None,
    "historical_demand": None,
    "inventory_level": None,
    "freshness": None,
    "procurement_cost": None,
    "supplier_availability": None,
    "weather": None,
}


def _clamp(value, low, high):
    return max(low, min(high, value))


def _apply_test_factors_to_envs():
    """Apply current test overrides to global market state and all envs."""
    global current_time_of_day, current_day_type, current_weather

    if test_factor_overrides["time_of_day"] is not None:
        current_time_of_day = int(test_factor_overrides["time_of_day"])
    if test_factor_overrides["day_type"] is not None:
        current_day_type = int(test_factor_overrides["day_type"])
    if test_factor_overrides["weather"] is not None:
        current_weather = int(test_factor_overrides["weather"])

    for name, env in envs.items():
        if test_factor_overrides["time_of_day"] is not None:
            env.current_step = int(test_factor_overrides["time_of_day"])
        if test_factor_overrides["day_type"] is not None:
            env.day_type = int(test_factor_overrides["day_type"])
        if test_factor_overrides["weather"] is not None:
            env.weather = int(test_factor_overrides["weather"])

        if test_factor_overrides["historical_demand"] is not None:
            norm = float(test_factor_overrides["historical_demand"])
            env.historical_demand = norm * max(env.veg["base_demand"], 1)

        if test_factor_overrides["inventory_level"] is not None:
            norm = float(test_factor_overrides["inventory_level"])
            env.inventory = int(round(norm * INITIAL_STOCK))

        if test_factor_overrides["freshness"] is not None:
            env.freshness = float(test_factor_overrides["freshness"])

        if test_factor_overrides["supplier_availability"] is not None:
            norm = float(test_factor_overrides["supplier_availability"])
            env.supplier_avail = int(round(norm * 2))

        if test_factor_overrides["procurement_cost"] is not None:
            norm = float(test_factor_overrides["procurement_cost"])
            cost = round(max(1.0, norm * 100.0), 2)
            env.veg["procurement_cost"] = cost
            ALL_PRODUCTS[name]["procurement_cost"] = cost


def _get_test_factor_snapshot():
    """Return effective test factor values shown on the Test page."""
    sample_env = next(iter(envs.values()), None)
    sample_product = next(iter(ALL_PRODUCTS.values()), None)

    default_historical = 0.0
    default_inventory = 1.0
    default_freshness = 1.0
    default_procurement = 0.2
    default_supplier = 0.5

    if sample_env is not None:
        default_historical = sample_env.historical_demand / max(sample_env.veg["base_demand"], 1)
        default_inventory = sample_env.inventory / max(INITIAL_STOCK, 1)
        default_freshness = sample_env.freshness
        default_supplier = sample_env.supplier_avail / 2.0
    if sample_product is not None:
        default_procurement = sample_product["procurement_cost"] / 100.0

    return {
        "time_of_day": int(current_time_of_day if test_factor_overrides["time_of_day"] is None else test_factor_overrides["time_of_day"]),
        "day_type": int(current_day_type if test_factor_overrides["day_type"] is None else test_factor_overrides["day_type"]),
        "historical_demand": round(
            default_historical if test_factor_overrides["historical_demand"] is None else test_factor_overrides["historical_demand"],
            3,
        ),
        "inventory_level": round(
            default_inventory if test_factor_overrides["inventory_level"] is None else test_factor_overrides["inventory_level"],
            3,
        ),
        "freshness": round(
            default_freshness if test_factor_overrides["freshness"] is None else test_factor_overrides["freshness"],
            3,
        ),
        "procurement_cost": round(
            default_procurement if test_factor_overrides["procurement_cost"] is None else test_factor_overrides["procurement_cost"],
            3,
        ),
        "supplier_availability": round(
            default_supplier if test_factor_overrides["supplier_availability"] is None else test_factor_overrides["supplier_availability"],
            3,
        ),
        "weather": int(current_weather if test_factor_overrides["weather"] is None else test_factor_overrides["weather"]),
    }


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

    _apply_test_factors_to_envs()


def _simulation_tick():
    """Advance one time step for all products."""
    global simulation_step, simulation_day, current_time_of_day, current_weather, current_day_type

    rng = np.random.default_rng()

    _apply_test_factors_to_envs()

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

    current_time_of_day = simulation_step % TIME_STEPS_PER_DAY
    simulation_step += 1
    if simulation_step % TIME_STEPS_PER_DAY == 0:
        simulation_day += 1
        if test_factor_overrides["weather"] is None:
            current_weather = int(rng.integers(0, 4))
        if test_factor_overrides["day_type"] is None:
            current_day_type = int(rng.choice([0, 1], p=[5 / 7, 2 / 7]))

    if test_factor_overrides["time_of_day"] is not None:
        current_time_of_day = int(test_factor_overrides["time_of_day"])
    if test_factor_overrides["day_type"] is not None:
        current_day_type = int(test_factor_overrides["day_type"])
    if test_factor_overrides["weather"] is not None:
        current_weather = int(test_factor_overrides["weather"])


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


@app.route("/test")
def test_page():
    return render_template("test.html")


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


@app.route("/api/test-factors", methods=["GET", "POST"])
def api_test_factors():
    if request.method == "POST":
        data = request.json or {}

        if data.get("reset") is True:
            for key in test_factor_overrides:
                test_factor_overrides[key] = None
            for name, base_cost in base_procurement_costs.items():
                ALL_PRODUCTS[name]["procurement_cost"] = base_cost
            _init_simulation()
            return jsonify({
                "factors": _get_test_factor_snapshot(),
                "labels": {
                    "time_of_day": TIME_OF_DAY,
                    "day_type": DAY_TYPES,
                    "weather": WEATHER_CONDITIONS,
                    "supplier_availability": SUPPLIER_AVAILABILITY,
                },
            })

        if "time_of_day" in data:
            test_factor_overrides["time_of_day"] = int(_clamp(int(data["time_of_day"]), 0, TIME_STEPS_PER_DAY - 1))
        if "day_type" in data:
            test_factor_overrides["day_type"] = int(_clamp(int(data["day_type"]), 0, 1))
        if "historical_demand" in data:
            test_factor_overrides["historical_demand"] = round(_clamp(float(data["historical_demand"]), 0.0, 3.0), 3)
        if "inventory_level" in data:
            test_factor_overrides["inventory_level"] = round(_clamp(float(data["inventory_level"]), 0.0, 1.0), 3)
        if "freshness" in data:
            test_factor_overrides["freshness"] = round(_clamp(float(data["freshness"]), 0.0, 1.0), 3)
        if "procurement_cost" in data:
            test_factor_overrides["procurement_cost"] = round(_clamp(float(data["procurement_cost"]), 0.05, 3.0), 3)
        if "supplier_availability" in data:
            test_factor_overrides["supplier_availability"] = round(_clamp(float(data["supplier_availability"]), 0.0, 1.0), 3)
        if "weather" in data:
            test_factor_overrides["weather"] = int(_clamp(int(data["weather"]), 0, len(WEATHER_CONDITIONS) - 1))

        _apply_test_factors_to_envs()

    return jsonify({
        "factors": _get_test_factor_snapshot(),
        "labels": {
            "time_of_day": TIME_OF_DAY,
            "day_type": DAY_TYPES,
            "weather": WEATHER_CONDITIONS,
            "supplier_availability": SUPPLIER_AVAILABILITY,
        },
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
