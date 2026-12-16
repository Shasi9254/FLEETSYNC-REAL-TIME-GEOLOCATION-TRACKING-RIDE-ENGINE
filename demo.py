"""
Runnable Simulation Demo for Dynamic Ride-Matching & Surge Pricing Engine.

Run using: python demo.py
"""

from app.domain.models import Location, Driver, DriverStatus, Rider
from app.services.ride_engine import RideEngineService
from app.pricing.strategy import SupplyDemandRatioSurgeStrategy, TieredSurgeStrategy
from app.matching.matcher import HungarianRideMatcher, GreedyPQMatcher


def run_simulation():
    print("================================================================================")
    print("   UBER DYNAMIC RIDE-MATCHING & SURGE PRICING ENGINE - DEMO SIMULATION          ")
    print("================================================================================\n")

    # Initialize Engine Service
    engine = RideEngineService(spatial_resolution=8)

    # 1. Register Idle Drivers in San Francisco area
    drivers_data = [
        ("drv_001", "Marcus Vance", 37.7749, -122.4194),  # Civic Center
        ("drv_002", "Elena Rostova", 37.7833, -122.4167),  # Tenderloin / Union Sq
        ("drv_003", "David Kim", 37.7895, -122.4014),      # Financial District
        ("drv_004", "Sarah Jenkins", 37.7699, -122.4469),  # Haight-Ashbury
        ("drv_005", "Carlos Mendez", 37.7800, -122.4080),  # Powell St
    ]

    print("[1] Registering Drivers in Spatial Index (Uber H3)...")
    for d_id, name, lat, lng in drivers_data:
        driver = Driver(
            driver_id=d_id,
            name=name,
            location=Location(latitude=lat, longitude=lng),
            status=DriverStatus.IDLE,
            vehicle_type="UberX"
        )
        engine.register_or_update_driver(driver)
        h3_cell = engine.spatial_indexer.lat_lng_to_h3(driver.location)
        print(f"  - Driver '{name}' ({d_id}) indexed at ({lat:.4f}, {lng:.4f}) -> H3 Cell: {h3_cell}")

    print("\n--------------------------------------------------------------------------------")
    print("[2] Simulating High-Demand Surge Event in Downtown SF (Civic Center / Market St)...")

    # 4 Riders requesting rides around Civic Center (37.7749, -122.4194) where driver supply is low!
    requests_data = [
        ("r_101", 37.7750, -122.4195, 37.7890, -122.4010),
        ("r_102", 37.7752, -122.4192, 37.8080, -122.4170),
        ("r_103", 37.7745, -122.4198, 37.7600, -122.4350),
        ("r_104", 37.7748, -122.4190, 37.7950, -122.3930),
    ]

    created_requests = []
    for r_id, p_lat, p_lng, d_lat, d_lng in requests_data:
        pickup = Location(latitude=p_lat, longitude=p_lng)
        dropoff = Location(latitude=d_lat, longitude=d_lng)
        req = engine.create_ride_request(rider_id=r_id, pickup_location=pickup, dropoff_location=dropoff)
        created_requests.append(req)
        print(f"  - Ride Request '{req.request_id}' (Rider: {r_id}):")
        print(f"      Pickup: ({p_lat:.4f}, {p_lng:.4f}) -> Dropoff: ({d_lat:.4f}, {d_lng:.4f})")
        print(f"      Calculated Surge Multiplier: {req.surge_multiplier}x")
        print(f"      Estimated Fare: ${req.total_fare:.2f} (Base: ${req.base_fare:.2f})")

    # Inspect Surge for Market St area
    market_st_loc = Location(latitude=37.7750, longitude=-122.4195)
    surge_info = engine.get_surge_for_location(market_st_loc)
    print(f"\n  [Spatial Surge Summary for Cell {surge_info.h3_index}]:")
    print(f"    Active Supply (Drivers): {surge_info.active_drivers_count}")
    print(f"    Pending Demand (Riders): {surge_info.pending_requests_count}")
    print(f"    Surge Multiplier: {surge_info.surge_multiplier}x (Strategy: {surge_info.strategy_used})")

    print("\n--------------------------------------------------------------------------------")
    print("[3] Executing Global Optimal Batch Matching (Hungarian Algorithm)...")

    matches = engine.match_pending_requests(max_search_radius_km=8.0)

    print(f"  Successfully matched {len(matches)} ride requests with optimal wait times:\n")
    print(f"  {'Request ID':<12} | {'Rider':<8} | {'Driver ID':<10} | {'Pickup Dist':<12} | {'ETA Wait':<10} | {'Fare':<8}")
    print("  " + "-" * 75)
    for m in matches:
        print(f"  {m.request_id:<12} | {m.rider_id:<8} | {m.driver_id:<10} | {m.pickup_distance_km:5.2f} km    | {m.estimated_pickup_time_minutes:5.1f} min   | ${m.estimated_total_fare:6.2f}")

    print("\n--------------------------------------------------------------------------------")
    print("[4] Dynamic Strategy Swapping (Runtime Strategy Pattern Demonstration)...")

    # Swap Matching Strategy to Greedy Priority Queue
    print("  Switching Matching Strategy to: Greedy Priority Queue Matcher")
    engine.set_matching_strategy(GreedyPQMatcher())

    # Swap Pricing Strategy to Tiered Surge Strategy
    print("  Switching Pricing Strategy to: Tiered Surge Strategy")
    engine.set_pricing_strategy(TieredSurgeStrategy())

    # Create new ride request under new strategies
    new_req = engine.create_ride_request(
        rider_id="r_201",
        pickup_location=Location(latitude=37.7800, longitude=-122.4080),
        dropoff_location=Location(latitude=37.7600, longitude=-122.4200)
    )
    print(f"\n  New Request '{new_req.request_id}' under Tiered Pricing Strategy:")
    print(f"    Surge Multiplier: {new_req.surge_multiplier}x")
    print(f"    Total Fare: ${new_req.total_fare:.2f}")

    print("\n--------------------------------------------------------------------------------")
    print("[5] Current System Metrics & State:")
    stats = engine.get_system_status()
    for key, val in stats.items():
        print(f"  - {key:<28}: {val}")

    print("\n================================================================================")
    print("   DEMO COMPLETED SUCCESSFULLY! Run 'uvicorn app.main:app --reload' for REST API ")
    print("================================================================================\n")


if __name__ == "__main__":
    run_simulation()
