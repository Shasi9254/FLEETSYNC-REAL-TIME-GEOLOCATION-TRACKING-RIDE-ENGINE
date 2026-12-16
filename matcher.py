"""
Ride Matching Engine implementations.

Supports:
1. Hungarian Ride Matcher (scipy.optimize.linear_sum_assignment) for global min-cost bipartite matching.
2. Greedy Priority Queue Matcher for fast local optimal matching.
"""

from abc import ABC, abstractmethod
from typing import List, Tuple, Dict, Set
import heapq
import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

from app.domain.models import RideRequest, Driver, MatchResult, DriverStatus, RideStatus
from app.spatial.indexer import SpatialIndexer


class IRideMatcher(ABC):
    """Abstract Interface for Ride Matching Algorithm."""

    @abstractmethod
    def match(
        self,
        pending_requests: List[RideRequest],
        available_drivers: List[Driver],
        max_search_radius_km: float = 8.0
    ) -> List[MatchResult]:
        """
        Pairs pending ride requests with available idle drivers.
        Returns a list of MatchResult objects.
        """
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Returns matcher algorithm name."""
        pass


class HungarianRideMatcher(IRideMatcher):
    """
    Global Optimal Bipartite Matcher using the Hungarian Algorithm (Kuhn-Munkres).
    Minimizes aggregate pickup wait time across all concurrent ride requests in a batch.
    """

    @property
    def name(self) -> str:
        return "HungarianOptimalMatcher"

    def match(
        self,
        pending_requests: List[RideRequest],
        available_drivers: List[Driver],
        max_search_radius_km: float = 8.0
    ) -> List[MatchResult]:

        if not pending_requests or not available_drivers:
            return []

        num_requests = len(pending_requests)
        num_drivers = len(available_drivers)

        # Huge penalty for unreachable or invalid pairings
        INF_COST = 1e6

        # Build Cost Matrix M x N (Rows = Requests, Cols = Drivers)
        cost_matrix = np.full((num_requests, num_drivers), fill_value=INF_COST)

        for i, req in enumerate(pending_requests):
            for j, drv in enumerate(available_drivers):
                # Ensure driver is IDLE
                if drv.status != DriverStatus.IDLE:
                    continue

                # Check vehicle compatibility
                if req.vehicle_type and req.vehicle_type != drv.vehicle_type:
                    continue

                dist_km = req.pickup_location.haversine_distance_km(drv.location)
                if dist_km <= max_search_radius_km:
                    pickup_time_min = req.pickup_location.estimated_travel_time_minutes(drv.location)
                    cost_matrix[i, j] = pickup_time_min

        matches: List[MatchResult] = []

        if SCIPY_AVAILABLE:
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            for r, c in zip(row_ind, col_ind):
                cost = cost_matrix[r, c]
                if cost < INF_COST:
                    req = pending_requests[r]
                    drv = available_drivers[c]
                    dist_km = req.pickup_location.haversine_distance_km(drv.location)

                    matches.append(
                        MatchResult(
                            request_id=req.request_id,
                            driver_id=drv.driver_id,
                            rider_id=req.rider_id,
                            pickup_distance_km=round(dist_km, 2),
                            estimated_pickup_time_minutes=round(cost, 2),
                            surge_multiplier=req.surge_multiplier,
                            estimated_total_fare=req.total_fare
                        )
                    )
        else:
            # Fallback to Greedy matching if scipy is not installed
            greedy_matcher = GreedyPQMatcher()
            return greedy_matcher.match(pending_requests, available_drivers, max_search_radius_km)

        return matches


class GreedyPQMatcher(IRideMatcher):
    """
    Greedy Matching algorithm using a Min-Heap / Priority Queue.
    Matches the shortest driver-rider pair first. Fast O(N log N) alternative.
    """

    @property
    def name(self) -> str:
        return "GreedyPriorityQueueMatcher"

    def match(
        self,
        pending_requests: List[RideRequest],
        available_drivers: List[Driver],
        max_search_radius_km: float = 8.0
    ) -> List[MatchResult]:

        if not pending_requests or not available_drivers:
            return []

        # Min-heap storing tuples: (pickup_time_minutes, request_index, driver_index)
        heap = []

        for r_idx, req in enumerate(pending_requests):
            for d_idx, drv in enumerate(available_drivers):
                if drv.status != DriverStatus.IDLE:
                    continue

                if req.vehicle_type and req.vehicle_type != drv.vehicle_type:
                    continue

                dist_km = req.pickup_location.haversine_distance_km(drv.location)
                if dist_km <= max_search_radius_km:
                    pickup_time_min = req.pickup_location.estimated_travel_time_minutes(drv.location)
                    heapq.heappush(heap, (pickup_time_min, dist_km, r_idx, d_idx))

        matched_requests: Set[str] = set()
        matched_drivers: Set[str] = set()
        matches: List[MatchResult] = []

        while heap:
            pickup_time_min, dist_km, r_idx, d_idx = heapq.heappop(heap)
            req = pending_requests[r_idx]
            drv = available_drivers[d_idx]

            if req.request_id in matched_requests or drv.driver_id in matched_drivers:
                continue

            matched_requests.add(req.request_id)
            matched_drivers.add(drv.driver_id)

            matches.append(
                MatchResult(
                    request_id=req.request_id,
                    driver_id=drv.driver_id,
                    rider_id=req.rider_id,
                    pickup_distance_km=round(dist_km, 2),
                    estimated_pickup_time_minutes=round(pickup_time_min, 2),
                    surge_multiplier=req.surge_multiplier,
                    estimated_total_fare=req.total_fare
                )
            )

        return matches
