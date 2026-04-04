"""
Configuration for the RL-based Dynamic Pricing System — FreshKart
=================================================================
Hyperparameters, environment settings, and complete product catalog
for vegetables and fruits with seasonal pricing and real images.
"""

from datetime import datetime

# ─────────────────────────────────────────────
# SEASON DETECTION (Indian Climate)
# ─────────────────────────────────────────────

def get_current_season():
    """Determine season based on current month."""
    month = datetime.now().month
    if month in (12, 1, 2):      return "winter"
    elif month in (3, 4, 5):     return "summer"
    elif month in (6, 7, 8, 9):  return "monsoon"
    else:                         return "autumn"

CURRENT_SEASON = get_current_season()

# product_season → {current_season: (demand_multiplier, cost_multiplier)}
SEASONAL_MULTIPLIERS = {
    "all_year": {"winter": (1.0, 1.0), "summer": (1.0, 1.0),  "monsoon": (1.0, 1.05), "autumn": (1.0, 1.0)},
    "winter":   {"winter": (1.4, 0.7), "summer": (0.2, 2.0),  "monsoon": (0.4, 1.6),  "autumn": (0.8, 1.1)},
    "summer":   {"winter": (0.2, 2.0), "summer": (1.4, 0.7),  "monsoon": (0.6, 1.4),  "autumn": (0.4, 1.6)},
    "monsoon":  {"winter": (0.3, 1.8), "summer": (0.4, 1.5),  "monsoon": (1.4, 0.7),  "autumn": (0.7, 1.2)},
}

def get_seasonal_factor(product_season):
    """Return (demand_mult, cost_mult) for a product given the current season."""
    return SEASONAL_MULTIPLIERS.get(product_season, {}).get(CURRENT_SEASON, (1.0, 1.0))

# Image URL helper
_IMG = "https://images.unsplash.com/photo-"
_Q   = "?w=400&h=400&fit=crop&auto=format&q=80"

# ─────────────────────────────────────────────
# VEGETABLE CATALOG
# ─────────────────────────────────────────────
VEGETABLES = {
    "tomato": {
        "base_price": 40, "procurement_cost": 20, "shelf_life_days": 5, "base_demand": 50,
        "unit": "kg", "category": "vegetable", "season": "all_year", "season_label": "Year Round",
        "image": "https://images.pexels.com/photos/1327838/pexels-photo-1327838.jpeg?auto=compress&cs=tinysrgb&w=400&h=400&dpr=1",
    },
    "potato": {
        "base_price": 30, "procurement_cost": 15, "shelf_life_days": 15, "base_demand": 70,
        "unit": "kg", "category": "vegetable", "season": "all_year", "season_label": "Year Round",
        "image": "https://images.pexels.com/photos/2286776/pexels-photo-2286776.jpeg?auto=compress&cs=tinysrgb&w=400&h=400&dpr=1",
    },
    "onion": {
        "base_price": 35, "procurement_cost": 18, "shelf_life_days": 20, "base_demand": 65,
        "unit": "kg", "category": "vegetable", "season": "all_year", "season_label": "Year Round",
        "image": f"{_IMG}1618512496248-a07fe83aa8cb{_Q}",
    },
    "capsicum": {
        "base_price": 60, "procurement_cost": 35, "shelf_life_days": 4, "base_demand": 30,
        "unit": "kg", "category": "vegetable", "season": "all_year", "season_label": "Year Round",
        "image": f"{_IMG}1563565375-f3fdfdbefa83{_Q}",
    },
    "carrot": {
        "base_price": 45, "procurement_cost": 22, "shelf_life_days": 10, "base_demand": 40,
        "unit": "kg", "category": "vegetable", "season": "winter", "season_label": "Winter Special",
        "image": f"{_IMG}1598170845058-32b9d6a5da37{_Q}",
    },
    "spinach": {
        "base_price": 25, "procurement_cost": 12, "shelf_life_days": 2, "base_demand": 35,
        "unit": "bunch", "category": "vegetable", "season": "winter", "season_label": "Winter Special",
        "image": f"{_IMG}1576045057995-568f588f82fb{_Q}",
    },
    "brinjal": {
        "base_price": 35, "procurement_cost": 16, "shelf_life_days": 5, "base_demand": 30,
        "unit": "kg", "category": "vegetable", "season": "all_year", "season_label": "Year Round",
        "image": f"{_IMG}1615484477778-ca3b77940c25{_Q}",
    },
    "cauliflower": {
        "base_price": 50, "procurement_cost": 28, "shelf_life_days": 5, "base_demand": 25,
        "unit": "piece", "category": "vegetable", "season": "winter", "season_label": "Winter Special",
        "image": f"{_IMG}1568584711075-3d021a7c3ca3{_Q}",
    },
    "green_chilli": {
        "base_price": 80, "procurement_cost": 45, "shelf_life_days": 4, "base_demand": 20,
        "unit": "kg", "category": "vegetable", "season": "all_year", "season_label": "Year Round",
        "image": f"{_IMG}1526346698789-22fd84314424{_Q}",
    },
    "cucumber": {
        "base_price": 30, "procurement_cost": 14, "shelf_life_days": 5, "base_demand": 35,
        "unit": "kg", "category": "vegetable", "season": "summer", "season_label": "Summer Fresh",
        "image": f"{_IMG}1449300079323-02e209d9d3a6{_Q}",
    },
    "bitter_gourd": {
        "base_price": 55, "procurement_cost": 30, "shelf_life_days": 4, "base_demand": 15,
        "unit": "kg", "category": "vegetable", "season": "summer", "season_label": "Summer Fresh",
        "image": f"{_IMG}1604977042946-1eecc30f269e{_Q}",
    },
    "lady_finger": {
        "base_price": 45, "procurement_cost": 25, "shelf_life_days": 3, "base_demand": 25,
        "unit": "kg", "category": "vegetable", "season": "summer", "season_label": "Summer Fresh",
        "image": f"{_IMG}1425543103986-22abb7d7e8d2{_Q}",
    },
    "peas": {
        "base_price": 60, "procurement_cost": 32, "shelf_life_days": 3, "base_demand": 30,
        "unit": "kg", "category": "vegetable", "season": "winter", "season_label": "Winter Special",
        "image": f"{_IMG}1587735243615-c03f25aaff15{_Q}",
    },
    "mushroom": {
        "base_price": 70, "procurement_cost": 40, "shelf_life_days": 2, "base_demand": 20,
        "unit": "pack", "category": "vegetable", "season": "monsoon", "season_label": "Monsoon Harvest",
        "image": f"{_IMG}1504545102780-26774c1bb073{_Q}",
    },
    "corn": {
        "base_price": 35, "procurement_cost": 18, "shelf_life_days": 3, "base_demand": 25,
        "unit": "piece", "category": "vegetable", "season": "monsoon", "season_label": "Monsoon Harvest",
        "image": f"{_IMG}1551754655-cd27e38d2076{_Q}",
    },
}

# ─────────────────────────────────────────────
# FRUIT CATALOG
# ─────────────────────────────────────────────
FRUITS = {
    "apple": {
        "base_price": 150, "procurement_cost": 90, "shelf_life_days": 10, "base_demand": 40,
        "unit": "kg", "category": "fruit", "season": "winter", "season_label": "Winter Special",
        "image": f"{_IMG}1560806887-1e4cd0b6cbd6{_Q}",
    },
    "banana": {
        "base_price": 45, "procurement_cost": 25, "shelf_life_days": 4, "base_demand": 60,
        "unit": "dozen", "category": "fruit", "season": "all_year", "season_label": "Year Round",
        "image": f"{_IMG}1571771019784-3ff35f4f4277{_Q}",
    },
    "mango": {
        "base_price": 200, "procurement_cost": 100, "shelf_life_days": 5, "base_demand": 45,
        "unit": "kg", "category": "fruit", "season": "summer", "season_label": "Summer King",
        "image": f"{_IMG}1553279768-865429fa0078{_Q}",
    },
    "orange": {
        "base_price": 80, "procurement_cost": 45, "shelf_life_days": 12, "base_demand": 35,
        "unit": "kg", "category": "fruit", "season": "winter", "season_label": "Winter Special",
        "image": f"{_IMG}1547514701-42782101795e{_Q}",
    },
    "grapes": {
        "base_price": 90, "procurement_cost": 50, "shelf_life_days": 5, "base_demand": 30,
        "unit": "kg", "category": "fruit", "season": "winter", "season_label": "Winter-Spring",
        "image": f"{_IMG}1537640538966-79f369143f8f{_Q}",
    },
    "watermelon": {
        "base_price": 30, "procurement_cost": 12, "shelf_life_days": 7, "base_demand": 50,
        "unit": "kg", "category": "fruit", "season": "summer", "season_label": "Summer Cooler",
        "image": f"{_IMG}1563114773-84221bd62daa{_Q}",
    },
    "pomegranate": {
        "base_price": 160, "procurement_cost": 95, "shelf_life_days": 10, "base_demand": 25,
        "unit": "kg", "category": "fruit", "season": "winter", "season_label": "Winter Special",
        "image": f"{_IMG}1615485290382-441e4d049cb5{_Q}",
    },
    "strawberry": {
        "base_price": 200, "procurement_cost": 120, "shelf_life_days": 3, "base_demand": 20,
        "unit": "box", "category": "fruit", "season": "winter", "season_label": "Winter Delight",
        "image": f"{_IMG}1464965911861-746a04b4bca6{_Q}",
    },
    "pineapple": {
        "base_price": 60, "procurement_cost": 30, "shelf_life_days": 5, "base_demand": 20,
        "unit": "piece", "category": "fruit", "season": "summer", "season_label": "Summer Fresh",
        "image": f"{_IMG}1550258987-190a2d41a8ba{_Q}",
    },
    "papaya": {
        "base_price": 50, "procurement_cost": 25, "shelf_life_days": 4, "base_demand": 25,
        "unit": "kg", "category": "fruit", "season": "all_year", "season_label": "Year Round",
        "image": f"{_IMG}1517282009859-f000ec3b26fe{_Q}",
    },
    "guava": {
        "base_price": 60, "procurement_cost": 30, "shelf_life_days": 4, "base_demand": 30,
        "unit": "kg", "category": "fruit", "season": "winter", "season_label": "Winter Special",
        "image": f"{_IMG}1536511132770-e5058c7e8c46{_Q}",
    },
    "kiwi": {
        "base_price": 180, "procurement_cost": 110, "shelf_life_days": 10, "base_demand": 15,
        "unit": "box", "category": "fruit", "season": "winter", "season_label": "Imported",
        "image": f"{_IMG}1585059895524-72359e06133a{_Q}",
    },
}

# ─────────────────────────────────────────────
# COMBINED PRODUCT CATALOG
# ─────────────────────────────────────────────
ALL_PRODUCTS = {**VEGETABLES, **FRUITS}

# ─────────────────────────────────────────────
# ENVIRONMENT SETTINGS
# ─────────────────────────────────────────────
TIME_STEPS_PER_DAY = 4
INITIAL_STOCK = 100
MAX_EPISODES = 500
MAX_STEPS_PER_EPISODE = TIME_STEPS_PER_DAY

TIME_OF_DAY = {0: "Morning", 1: "Afternoon", 2: "Evening", 3: "Night"}
DAY_TYPES = {0: "Weekday", 1: "Weekend"}
WEATHER_CONDITIONS = {0: "Clear", 1: "Rainy", 2: "Hot", 3: "Cold"}
SUPPLIER_AVAILABILITY = {0: "Low", 1: "Medium", 2: "High"}

# ─────────────────────────────────────────────
# ACTION SPACE
# ─────────────────────────────────────────────
PRICE_ACTIONS = {
    0: -0.10,   # Decrease price by 10%
    1: -0.05,   # Decrease price by 5%
    2:  0.00,   # Keep price unchanged
    3:  0.05,   # Increase price by 5%
    4:  0.10,   # Increase price by 10%
}
NUM_ACTIONS = len(PRICE_ACTIONS)

# ─────────────────────────────────────────────
# DEMAND SIMULATION FACTORS
# ─────────────────────────────────────────────
TIME_FACTORS = {0: 1.3, 1: 0.8, 2: 1.2, 3: 0.5}
WEATHER_FACTORS = {0: 1.0, 1: 1.3, 2: 0.7, 3: 1.2}
DAY_TYPE_FACTORS = {0: 1.0, 1: 1.25}

PRICE_ELASTICITY = -1.5
DEMAND_NOISE_STD = 0.1

# ─────────────────────────────────────────────
# REWARD FUNCTION PARAMETERS
# ─────────────────────────────────────────────
WASTE_PENALTY_PER_UNIT = 5.0
STOCKOUT_PENALTY_PER_UNIT = 3.0

# ─────────────────────────────────────────────
# DQN HYPERPARAMETERS
# ─────────────────────────────────────────────
STATE_DIM = 8
HIDDEN_DIM = 128
LEARNING_RATE = 1e-3
GAMMA = 0.99
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY = 0.995
BATCH_SIZE = 64
REPLAY_BUFFER_SIZE = 10000
TARGET_UPDATE_FREQ = 10
TAU = 0.005

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
MODEL_SAVE_DIR = "models"
LOG_DIR = "logs"
