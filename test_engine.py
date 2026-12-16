"""
Unit and Integration Tests for Dynamic Ride-Matching & Surge Pricing Engine.
"""

import pytest
from datetime import datetime
from fastapi.testclient import TestClient

from app.domain.models import Location, Driver, Rider, DriverStatus, RideStatus
from app.spatial.indexer import SpatialIndexer
from app.pricing.strategy import (
    SupplyDemandRatioSurgeStrategy, TimeOfDaySurgeStrategy, TieredSurgeStrategy, FareCalculator
)
from app.matching.matcher import HungarianRideMatcher, GreedyPQMatcher
from app.services.ride_engine import RideEngineService
from app.main import app


def test_haversine_distance():
    # San Francisco Downtown to SFO Airport (~18-20 km)
    sf_downtown = Location(latitude=37.7749, longitude=-122.4194)
    sfo_airport = Location(latitude=37.6213, longitude=-122.3790)

    dist_km = sf_downtown.haversine_distance_km(sfo_airport)
    assert 17.0 <= dist_km <= 21.0

    travel_time = sf_downtown.estimated_travel_time_minutes(sfo_airport, avg_speed_kmh=40.0)
    assert travel_time > 0


def test_spatial_indexer():
    indexer = SpatialIndexer(resolution=8)
    d1 = Driver(
        driver_id="d1",
        name="Driver One",
        location=Location(latitude=37.7749, longitude=-122.4194),
        status=DriverStatus.IDLE
    )
    d2 = Driver(
        driver_id="d2",
        name="Driver Two",
        location=Location(latitude=37.7750, longitude=-122.4195),
        status=DriverStatus.IDLE
    )

    indexer.update_driver_location(d1)
    indexer.update_driver_location(d2)

    nearby = indexer.find_nearby_drivers(Location(latitude=37.7749, longitude=-122.4194), max_radius_km=2.0)
    assert len(nearby) == 2
    assert nearby[0][0].driver_id in ["d1", "d2"]


def test_surge_pricing_strategies():
    # 1. SupplyDemandRatio Strategy
    sd_strategy = SupplyDemandRatioSurgeStrategy(gamma=0.6, max_multiplier=5.0)
    # Balanced
    assert sd_strategy.calculate_multiplier(supply_count=5, demand_count=5) == 1.0
    # High demand (10 demand vs 1 supply)
    high_surge = sd_strategy.calculate_multiplier(supply_count=1, demand_count=10)
    assert high_surge > 1.5

    # 2. TimeOfDay Strategy
    tod_strategy = TimeOfDaySurgeStrategy(base_strategy=sd_strategy)
    morning_rush = datetime(2026, 7, 24, 8, 30)  # 8:30 AM
    tod_multiplier = tod_strategy.calculate_multiplier(supply_count=2, demand_count=4, now=morning_rush)
    assert tod_multiplier > 1.0

    # 3. Tiered Strategy
    tiered = TieredSurgeStrategy()
    assert tiered.calculate_multiplier(supply_count=10, demand_count=5) == 1.0
    assert tiered.calculate_multiplier(supply_count=2, demand_count=5) == 2.2


def test_matching_algorithms():
    service = RideEngineService()

    # Add 2 drivers
    d1 = Driver(driver_id="d1", name="D1", location=Location(latitude=37.7749, longitude=-122.4194), status=DriverStatus.IDLE)
    d2 = Driver(driver_id="d2", name="D2", location=Location(latitude=37.7800, longitude=-122.4100), status=DriverStatus.IDLE)
    service.register_or_update_driver(d1)
    service.register_or_update_driver(d2)

    # Add 2 ride requests
    r1 = service.create_ride_request(
        rider_id="r1",
        pickup_location=Location(latitude=37.7748, longitude=-122.4193),
        dropoff_location=Location(latitude=37.7700, longitude=-122.4000)
    )
    r2 = service.create_ride_request(
        rider_id="r2",
        pickup_location=Location(latitude=37.7799, longitude=-122.4099),
        dropoff_location=Location(latitude=37.7700, longitude=-122.4000)
    )

    # Perform batch match
    matches = service.match_pending_requests()
    assert len(matches) == 2
    matched_driver_ids = {m.driver_id for m in matches}
    assert matched_driver_ids == {"d1", "d2"}


def test_fastapi_endpoints():
    client = TestClient(app)

    # Test System Health
    resp = client.get("/")
    assert resp.status_code == 200

    # Register Driver via REST
    driver_payload = {
        "driver_id": "drv_test_100",
        "name": "Test Driver",
        "latitude": 37.7749,
        "longitude": -122.4194,
        "status": "IDLE",
        "vehicle_type": "UberX"
    }
    resp = client.post("/api/v1/drivers/location", json=driver_payload)
    assert resp.status_code == 200
    assert resp.json()["driver_id"] == "drv_test_100"

    # Request Ride via REST
    ride_payload = {
        "rider_id": "rider_test_200",
        "pickup": {"latitude": 37.7750, "longitude": -122.4195},
        "dropoff": {"latitude": 37.7900, "longitude": -122.4000},
        "vehicle_type": "UberX"
    }
    resp = client.post("/api/v1/rides/request", json=ride_payload)
    assert resp.status_code == 200
    assert "request_id" in resp.json()

    # Trigger Match via REST
    resp = client.post("/api/v1/rides/match?radius_km=8.0")
    assert resp.status_code == 200
    matches = resp.json()
    assert len(matches) >= 1
