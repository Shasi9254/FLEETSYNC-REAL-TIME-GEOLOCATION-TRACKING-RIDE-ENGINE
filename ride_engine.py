"""
Ride Engine Facade & Orchestration Service.

Acts as the single point of entry coordinating Spatial Indexing, Surge Pricing Engine,
and Global Batch Matching. Thread-safe for concurrent API access.
"""

from typing import Dict, List, Optional
import threading
import uuid
from datetime import datetime, timezone

from app.domain.models import (
    Driver, Rider, RideRequest, MatchResult, Location,
    DriverStatus, RideStatus, SurgeInfo
)
from app.spatial.indexer import SpatialIndexer
from app.pricing.strategy import SurgeEngine, SurgePricingStrategy, SupplyDemandRatioSurgeStrategy
from app.matching.matcher import IRideMatcher, HungarianRideMatcher


class RideEngineService:
    """
    Facade service orchestrating Ride Dispatch operations.
    Thread-safe implementation with thread locks.
    """

    def __init__(
        self,
        spatial_resolution: int = 8,
        matcher: Optional[IRideMatcher] = None,
        pricing_strategy: Optional[SurgePricingStrategy] = None
    ):
        self._lock = threading.Lock()

        # Components
        self.spatial_indexer = SpatialIndexer(resolution=spatial_resolution)
        self.surge_engine = SurgeEngine(strategy=pricing_strategy or SupplyDemandRatioSurgeStrategy())
        self.matcher: IRideMatcher = matcher or HungarianRideMatcher()

        # In-memory data store
        self.drivers: Dict[str, Driver] = {}
        self.riders: Dict[str, Rider] = {}
        self.ride_requests: Dict[str, RideRequest] = {}
        self.match_results: Dict[str, MatchResult] = {}

    def set_matching_strategy(self, matcher: IRideMatcher) -> None:
        """Dynamically updates matching algorithm strategy at runtime."""
        with self._lock:
            self.matcher = matcher

    def set_pricing_strategy(self, strategy: SurgePricingStrategy) -> None:
        """Dynamically updates pricing strategy at runtime."""
        with self._lock:
            self.surge_engine.set_strategy(strategy)

    def register_or_update_driver(self, driver: Driver) -> Driver:
        """Updates driver location and state in store and spatial index."""
        with self._lock:
            driver.last_updated = datetime.now(timezone.utc)
            self.drivers[driver.driver_id] = driver
            self.spatial_indexer.update_driver_location(driver)
            return driver

    def register_rider(self, rider: Rider) -> Rider:
        """Registers rider in system."""
        with self._lock:
            self.riders[rider.rider_id] = rider
            return rider

    def get_surge_for_location(self, location: Location) -> SurgeInfo:
        """Calculates surge information for a given coordinate."""
        h3_cell = self.spatial_indexer.lat_lng_to_h3(location)

        with self._lock:
            supply_count = self.spatial_indexer.count_active_drivers_in_cell_region(h3_cell, k=1)
            # Count pending requests in the cell region
            demand_count = 0
            for req in self.ride_requests.values():
                if req.status == RideStatus.PENDING:
                    req_h3 = self.spatial_indexer.lat_lng_to_h3(req.pickup_location)
                    if req_h3 in self.spatial_indexer.get_k_ring_cells(h3_cell, k=1):
                        demand_count += 1

            return self.surge_engine.get_surge_info(
                h3_cell=h3_cell,
                supply_count=supply_count,
                demand_count=demand_count
            )

    def create_ride_request(
        self,
        rider_id: str,
        pickup_location: Location,
        dropoff_location: Location,
        vehicle_type: str = "UberX"
    ) -> RideRequest:
        """
        Creates a new ride request.
        Calculates real-time surge multiplier and estimated fare.
        """
        request_id = f"req_{uuid.uuid4().hex[:8]}"

        # Calculate surge for pickup area
        surge_info = self.get_surge_for_location(pickup_location)

        # Calculate estimated fare
        unadjusted_fare, total_fare, dist_km = self.surge_engine.fare_calculator.calculate_fare(
            pickup=pickup_location,
            dropoff=dropoff_location,
            surge_multiplier=surge_info.surge_multiplier
        )

        ride_request = RideRequest(
            request_id=request_id,
            rider_id=rider_id,
            pickup_location=pickup_location,
            dropoff_location=dropoff_location,
            status=RideStatus.PENDING,
            vehicle_type=vehicle_type,
            surge_multiplier=surge_info.surge_multiplier,
            base_fare=unadjusted_fare,
            total_fare=total_fare,
            created_at=datetime.now(timezone.utc)
        )

        with self._lock:
            self.ride_requests[request_id] = ride_request

        return ride_request

    def match_pending_requests(self, max_search_radius_km: float = 8.0) -> List[MatchResult]:
        """
        Runs batch matching across all pending ride requests and available idle drivers.
        Updates state atomically upon successful matches.
        """
        with self._lock:
            pending = [req for req in self.ride_requests.values() if req.status == RideStatus.PENDING]
            available_drivers = [d for d in self.drivers.values() if d.status == DriverStatus.IDLE]

            if not pending or not available_drivers:
                return []

            # Execute matching strategy
            matches = self.matcher.match(
                pending_requests=pending,
                available_drivers=available_drivers,
                max_search_radius_km=max_search_radius_km
            )

            # Apply updates
            for match in matches:
                # Update Ride Request
                req = self.ride_requests[match.request_id]
                req.status = RideStatus.MATCHED
                req.matched_driver_id = match.driver_id

                # Update Driver Status
                driver = self.drivers[match.driver_id]
                driver.status = DriverStatus.EN_ROUTE
                self.spatial_indexer.update_driver_location(driver)

                # Store match result
                self.match_results[match.request_id] = match

            return matches

    def get_system_status(self) -> dict:
        """Returns overall system state metrics."""
        with self._lock:
            total_drivers = len(self.drivers)
            idle_drivers = sum(1 for d in self.drivers.values() if d.status == DriverStatus.IDLE)
            en_route_drivers = sum(1 for d in self.drivers.values() if d.status == DriverStatus.EN_ROUTE)
            on_trip_drivers = sum(1 for d in self.drivers.values() if d.status == DriverStatus.ON_TRIP)

            pending_requests = sum(1 for r in self.ride_requests.values() if r.status == RideStatus.PENDING)
            matched_requests = sum(1 for r in self.ride_requests.values() if r.status == RideStatus.MATCHED)

            return {
                "total_drivers": total_drivers,
                "idle_drivers": idle_drivers,
                "en_route_drivers": en_route_drivers,
                "on_trip_drivers": on_trip_drivers,
                "total_ride_requests": len(self.ride_requests),
                "pending_requests": pending_requests,
                "matched_requests": matched_requests,
                "active_matching_strategy": self.matcher.name,
                "active_pricing_strategy": self.surge_engine.strategy.name,
            }
