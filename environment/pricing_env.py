"""
Custom OpenAI Gym-Style Pricing Environment
============================================
Simulates a single-day market for one vegetable product.
The RL agent adjusts prices at each time step (4 per day)
and receives a reward based on revenue, waste, and stockouts.
"""

import numpy as np
from typing import Tuple, Dict, Any

from config import (
    ALL_PRODUCTS, TIME_STEPS_PER_DAY, INITIAL_STOCK,
    PRICE_ACTIONS, NUM_ACTIONS,
    WASTE_PENALTY_PER_UNIT, STOCKOUT_PENALTY_PER_UNIT,
    SUPPLIER_AVAILABILITY, WEATHER_CONDITIONS,
    STATE_DIM, get_seasonal_factor,
)
from environment.demand_simulator import simulate_demand


class VegetablePricingEnv:
    """
    Gym-style environment for dynamic vegetable pricing.

    Each episode represents one day with `TIME_STEPS_PER_DAY` steps.
    At each step the agent observes the market state and chooses a
    pricing action.  The environment returns (next_state, reward, done, info).

    State Vector (8-dim):
        [time_of_day, day_type, historical_demand, inventory_level,
         freshness, procurement_cost_norm, supplier_availability, weather]

    Action Space: 5 discrete actions (see config.PRICE_ACTIONS).
    """

    def __init__(self, vegetable_name: str = "tomato", seed: int = None):
        """
        Parameters
        ----------
        vegetable_name : str
            Key in VEGETABLES catalogue.
        seed : int, optional
            Random seed for reproducibility.
        """
        assert vegetable_name in ALL_PRODUCTS, f"Unknown product: {vegetable_name}"
        self.veg_name = vegetable_name
        self.veg = ALL_PRODUCTS[vegetable_name]

        self.rng = np.random.default_rng(seed)

        # Spaces
        self.state_dim = STATE_DIM
        self.action_dim = NUM_ACTIONS

        # Will be set during reset()
        self.current_step = 0
        self.current_price = self.veg["base_price"]
        self.inventory = INITIAL_STOCK
        self.freshness = 1.0
        self.day_type = 0
        self.weather = 0
        self.supplier_avail = 1
        self.historical_demand = 0.0
        self.total_revenue = 0.0
        self.total_waste = 0.0
        self.total_stockouts = 0.0

        # Episode logging
        self.episode_log = []

    # ------------------------------------------------------------------ #
    #  Gym-style API                                                      #
    # ------------------------------------------------------------------ #

    def reset(self) -> np.ndarray:
        """Reset the environment for a new episode (new day)."""
        self.current_step = 0
        self.current_price = self.veg["base_price"]
        self.inventory = INITIAL_STOCK

        # Freshness starts from shelf-life (days remaining / total shelf life)
        shelf_life = self.veg["shelf_life_days"]
        remaining = self.rng.integers(1, shelf_life + 1)
        self.freshness = remaining / shelf_life

        # Random day conditions
        self.day_type = int(self.rng.choice([0, 1], p=[5 / 7, 2 / 7]))
        self.weather = int(self.rng.integers(0, len(WEATHER_CONDITIONS)))
        self.supplier_avail = int(self.rng.integers(0, len(SUPPLIER_AVAILABILITY)))

        self.historical_demand = 0.0
        self.total_revenue = 0.0
        self.total_waste = 0.0
        self.total_stockouts = 0.0
        self.episode_log = []

        return self._get_state()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        Execute one time step.

        Parameters
        ----------
        action : int
            Index into PRICE_ACTIONS (0–4).

        Returns
        -------
        next_state : np.ndarray
        reward : float
        done : bool
        info : dict
        """
        assert 0 <= action < self.action_dim

        # 1. Apply pricing action
        price_change = PRICE_ACTIONS[action]
        self.current_price *= (1 + price_change)
        # Floor at procurement cost to avoid selling below cost
        self.current_price = max(
            self.current_price,
            self.veg["procurement_cost"] * 1.05,
        )
        # Cap to prevent absurd prices (3× base)
        self.current_price = min(
            self.current_price,
            self.veg["base_price"] * 3.0,
        )

        # 2. Simulate demand (with seasonal adjustment)
        seasonal_demand_mult, _ = get_seasonal_factor(self.veg.get("season", "all_year"))
        demand = simulate_demand(
            base_demand=self.veg["base_demand"],
            current_price=self.current_price,
            base_price=self.veg["base_price"],
            time_of_day=self.current_step,
            weather=self.weather,
            day_type=self.day_type,
            freshness=self.freshness,
            seasonal_factor=seasonal_demand_mult,
            rng=self.rng,
        )

        # 3. Fulfil demand from inventory
        units_sold = min(demand, self.inventory)
        unmet_demand = max(0, demand - self.inventory)
        self.inventory -= units_sold

        # 4. Freshness degrades each step
        self.freshness -= 1.0 / (self.veg["shelf_life_days"] * TIME_STEPS_PER_DAY)
        self.freshness = max(0.0, self.freshness)

        # 5. Compute waste (spoiled at freshness ≤ 0)
        waste = 0
        if self.freshness <= 0.0 and self.inventory > 0:
            waste = self.inventory
            self.inventory = 0

        # 6. Reward
        revenue = self.current_price * units_sold
        profit = (self.current_price - self.veg["procurement_cost"]) * units_sold
        waste_penalty = WASTE_PENALTY_PER_UNIT * waste
        stockout_penalty = STOCKOUT_PENALTY_PER_UNIT * unmet_demand

        reward = profit - waste_penalty - stockout_penalty

        # Accumulate
        self.total_revenue += revenue
        self.total_waste += waste
        self.total_stockouts += unmet_demand
        self.historical_demand = float(demand)

        # 7. Step forward
        self.current_step += 1
        done = self.current_step >= TIME_STEPS_PER_DAY

        info = {
            "price": round(self.current_price, 2),
            "demand": demand,
            "units_sold": units_sold,
            "unmet_demand": unmet_demand,
            "waste": waste,
            "revenue": round(revenue, 2),
            "profit": round(profit, 2),
            "inventory": self.inventory,
            "freshness": round(self.freshness, 3),
            "reward": round(reward, 2),
        }
        self.episode_log.append(info)

        return self._get_state(), reward, done, info

    # ------------------------------------------------------------------ #
    #  Helpers                                                            #
    # ------------------------------------------------------------------ #

    def _get_state(self) -> np.ndarray:
        """Return normalised state vector."""
        state = np.array([
            self.current_step / (TIME_STEPS_PER_DAY - 1),       # time_of_day [0,1]
            float(self.day_type),                                 # day_type {0,1}
            self.historical_demand / max(self.veg["base_demand"], 1),  # norm demand
            self.inventory / INITIAL_STOCK,                       # norm inventory
            self.freshness,                                       # [0,1]
            self.veg["procurement_cost"] / 100.0,                 # norm cost
            self.supplier_avail / 2.0,                            # [0,1]
            self.weather / 3.0,                                   # [0,1]
        ], dtype=np.float32)
        return state

    def get_episode_summary(self) -> Dict[str, Any]:
        """Return a summary dict for the completed episode."""
        return {
            "vegetable": self.veg_name,
            "total_revenue": round(self.total_revenue, 2),
            "total_waste": self.total_waste,
            "total_stockouts": self.total_stockouts,
            "final_price": round(self.current_price, 2),
            "day_type": self.day_type,
            "weather": self.weather,
            "steps": self.episode_log,
        }
