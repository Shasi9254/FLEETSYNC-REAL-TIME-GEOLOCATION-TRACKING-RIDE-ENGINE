"""
Spatial Indexer Module using Uber's H3 Hexagonal Hierarchical Spatial Index.

Provides real-time location indexing, fast spatial lookup of nearby drivers,
and cell-level aggregation for supply/demand density.
"""

from typing import Dict, List, Set, Tuple
import math
from app.domain.models import Driver, Location, DriverStatus

# Graceful compatibility layer for Uber H3 (v3 / v4 API differences) or Fallback
try:
    import h3
    H3_AVAILABLE = True
except ImportError:
    H3_AVAILABLE = False


class SpatialIndexer:
    """
    Spatial Indexer using Uber H3 hexagonal grid cells.
    Maintains index mapping: H3_Cell -> Set of Driver IDs.
    Default H3 resolution 8 (~0.737 sq km hex area, ~460m edge length) is optimal for urban dispatch.
    """

    def __init__(self, resolution: int = 8):
        self.resolution = resolution
        # h3_index -> set of driver_ids
        self._cell_to_drivers: Dict[str, Set[str]] = {}
        # driver_id -> current h3_index
        self._driver_to_cell: Dict[str, str] = {}
        # driver_id -> Driver entity
        self._drivers: Dict[str, Driver] = {}

    def lat_lng_to_h3(self, location: Location) -> str:
        """Converts lat/lng coordinates to H3 hex cell index."""
        if H3_AVAILABLE:
            # Check h3 version v4 vs v3 syntax
            if hasattr(h3, 'latlng_to_cell'):
                return h3.latlng_to_cell(location.latitude, location.longitude, self.resolution)
            elif hasattr(h3, 'geo_to_h3'):
                return h3.geo_to_h3(location.latitude, location.longitude, self.resolution)

        # Fallback pseudo-geohash grid if h3 C-extension is unavailable
        lat_b = round(location.latitude, 2)
        lng_b = round(location.longitude, 2)
        return f"grid_r{self.resolution}_{lat_b}_{lng_b}"

    def get_k_ring_cells(self, center_h3: str, k: int = 1) -> Set[str]:
        """Returns the set of hex cells within distance k of the center cell."""
        if H3_AVAILABLE:
            if hasattr(h3, 'grid_disk'):
                return set(h3.grid_disk(center_h3, k))
            elif hasattr(h3, 'k_ring'):
                return set(h3.k_ring(center_h3, k))

        # Fallback neighbor generator for mock grid
        if center_h3.startswith("grid_"):
            parts = center_h3.split("_")
            lat_b = float(parts[2])
            lng_b = float(parts[3])
            cells = set()
            step = 0.01 * (k + 1)
            for d_lat in [-step, 0.0, step]:
                for d_lng in [-step, 0.0, step]:
                    cells.add(f"grid_r{self.resolution}_{round(lat_b + d_lat, 2)}_{round(lng_b + d_lng, 2)}")
            return cells
        return {center_h3}

    def update_driver_location(self, driver: Driver) -> str:
        """
        Updates driver location in spatial index. Thread-safe logic handled by caller.
        Returns the new H3 cell index.
        """
        driver_id = driver.driver_id
        new_h3 = self.lat_lng_to_h3(driver.location)

        # Remove from old cell if moving
        if driver_id in self._driver_to_cell:
            old_h3 = self._driver_to_cell[driver_id]
            if old_h3 in self._cell_to_drivers:
                self._cell_to_drivers[old_h3].discard(driver_id)
                if not self._cell_to_drivers[old_h3]:
                    del self._cell_to_drivers[old_h3]

        # Register in new cell
        if driver.status == DriverStatus.IDLE:
            if new_h3 not in self._cell_to_drivers:
                self._cell_to_drivers[new_h3] = set()
            self._cell_to_drivers[new_h3].add(driver_id)
            self._driver_to_cell[driver_id] = new_h3

        self._drivers[driver_id] = driver
        return new_h3

    def remove_driver(self, driver_id: str) -> None:
        """Removes driver from spatial index."""
        if driver_id in self._driver_to_cell:
            old_h3 = self._driver_to_cell[driver_id]
            if old_h3 in self._cell_to_drivers:
                self._cell_to_drivers[old_h3].discard(driver_id)
                if not self._cell_to_drivers[old_h3]:
                    del self._cell_to_drivers[old_h3]
            del self._driver_to_cell[driver_id]

        if driver_id in self._drivers:
            del self._drivers[driver_id]

    def find_nearby_drivers(
        self,
        location: Location,
        max_radius_km: float = 5.0,
        max_results: int = 20
    ) -> List[Tuple[Driver, float]]:
        """
        Locates IDLE drivers near a given location up to max_radius_km.
        Expands H3 k-ring rings incrementally until candidates are found.
        Returns a sorted list of (Driver, distance_in_km) tuples.
        """
        center_h3 = self.lat_lng_to_h3(location)
        candidate_driver_ids: Set[str] = set()

        # Expand search ring (k = 0, 1, 2, 3...)
        for k in range(4):
            ring_cells = self.get_k_ring_cells(center_h3, k=k)
            for cell in ring_cells:
                if cell in self._cell_to_drivers:
                    candidate_driver_ids.update(self._cell_to_drivers[cell])
            if len(candidate_driver_ids) >= max_results * 2:
                break

        # Calculate exact Haversine distance and filter
        results: List[Tuple[Driver, float]] = []
        for d_id in candidate_driver_ids:
            driver = self._drivers.get(d_id)
            if driver and driver.status == DriverStatus.IDLE:
                dist_km = location.haversine_distance_km(driver.location)
                if dist_km <= max_radius_km:
                    results.append((driver, dist_km))

        # Sort by proximity
        results.sort(key=lambda item: item[1])
        return results[:max_results]

    def count_active_drivers_in_cell_region(self, h3_cell: str, k: int = 1) -> int:
        """Counts total IDLE drivers in cell and its immediate k-ring neighbors."""
        region_cells = self.get_k_ring_cells(h3_cell, k=k)
        total_drivers = 0
        for cell in region_cells:
            total_drivers += len(self._cell_to_drivers.get(cell, set()))
        return total_drivers
