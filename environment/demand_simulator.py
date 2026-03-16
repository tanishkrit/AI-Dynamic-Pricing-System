"""
Demand Simulation Module
========================
Simulates realistic vegetable demand as a function of price, weather,
time of day, day type, freshness, and random noise.
"""

import numpy as np
from config import (
    TIME_FACTORS, WEATHER_FACTORS, DAY_TYPE_FACTORS,
    PRICE_ELASTICITY, DEMAND_NOISE_STD
)


def simulate_demand(
    base_demand: float,
    current_price: float,
    base_price: float,
    time_of_day: int,
    weather: int,
    day_type: int,
    freshness: float,
    seasonal_factor: float = 1.0,
    rng: np.random.Generator = None,
) -> int:
    """
    Calculate simulated demand for a vegetable.

    Demand = base_demand
             × time_factor
             × weather_factor
             × day_type_factor
             × freshness_factor
             × price_elasticity_factor
             + random_noise

    Parameters
    ----------
    base_demand : float
        Average demand under neutral conditions.
    current_price : float
        The agent's current selling price.
    base_price : float
        The reference price (catalogue price).
    time_of_day : int
        0=Morning, 1=Afternoon, 2=Evening, 3=Night.
    weather : int
        0=Clear, 1=Rainy, 2=Hot, 3=Cold.
    day_type : int
        0=Weekday, 1=Weekend.
    freshness : float
        Freshness score in [0, 1].  1 = perfectly fresh.
    seasonal_factor : float
        Multiplier for seasonal demand variation (default 1.0).
    rng : np.random.Generator, optional
        Random number generator for reproducibility.

    Returns
    -------
    int
        Non-negative integer demand (units).
    """
    if rng is None:
        rng = np.random.default_rng()

    # ---------- multiplicative factors ----------
    time_factor = TIME_FACTORS.get(time_of_day, 1.0)
    weather_factor = WEATHER_FACTORS.get(weather, 1.0)
    day_type_factor = DAY_TYPE_FACTORS.get(day_type, 1.0)

    # Freshness factor: linear scaling — stale vegetables get less demand
    freshness_factor = 0.3 + 0.7 * freshness  # range [0.3, 1.0]

    # Price elasticity: demand changes inversely with price ratio
    price_ratio = current_price / max(base_price, 1.0)
    price_factor = max(0.1, 1.0 + PRICE_ELASTICITY * (price_ratio - 1.0))

    # ---------- combine ----------
    mean_demand = (
        base_demand
        * time_factor
        * weather_factor
        * day_type_factor
        * freshness_factor
        * price_factor
        * seasonal_factor
    )

    # Add Gaussian noise (clipped to keep demand non-negative)
    noise = rng.normal(0, DEMAND_NOISE_STD * base_demand)
    demand = mean_demand + noise

    return max(0, int(round(demand)))
