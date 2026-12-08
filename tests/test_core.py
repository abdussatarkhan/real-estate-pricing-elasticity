"""Unit & econometrics utility tests for Dynamic Pricing Elasticity Engine."""

import numpy as np
from scripts.data_collection import SyntheticDataGenerator
from scripts.preprocessing import parse_boolean, parse_currency
from scripts.utils import (
    calculate_price_elasticity,
    haversine_distance,
    load_config,
    optimal_monopoly_price,
)


def test_parsers_and_spatial_math():
    assert parse_currency("$1,250.50") == 1250.50
    assert parse_boolean("t") == 1
    assert parse_boolean("false") == 0

    dist = haversine_distance(np.array([30.2672]), np.array([-97.7431]), 30.2672, -97.7431)
    assert dist[0] == 0.0

    eps = calculate_price_elasticity(np.array([-0.20]), np.array([0.10]))
    assert np.isclose(eps[0], -2.0)
    p_star = optimal_monopoly_price(marginal_cost=50.0, elasticity=-2.0)
    assert np.isclose(p_star, 100.0)


def test_synthetic_data_generation_in_tmp_path(tmp_path):
    cfg = load_config()
    cfg["paths"]["raw_dir"] = str(tmp_path)
    gen = SyntheticDataGenerator(cfg, n_listings=25, n_days=10)
    listings, calendar, geojson = gen.generate()
    assert len(listings) == 25
    assert len(calendar) == 25 * 10
    assert isinstance(geojson, dict) and "features" in geojson
