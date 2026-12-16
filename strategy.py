"""
Surge Pricing Engine using the Strategy Design Pattern.

Allows dynamic swapping of pricing strategies (Supply/Demand Ratio, Time-of-Day, Tiers)
to calculate spatial price multipliers and final ride fares.
"""

from abc import ABC, abstractmethod
from datetime import datetime, timezone
import math
from app.domain.models import SurgeInfo, Location


class SurgePricingStrategy(ABC):
    """Abstract Strategy Interface for Surge Pricing calculation."""

    @abstractmethod
    def calculate_multiplier(self, supply_count: int, demand_count: int, now: datetime = None) -> float:
        """
        Calculates price multiplier based on driver supply and rider demand.
        Must return a float >= 1.0.
        """
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Returns the strategy name."""
        pass


class SupplyDemandRatioSurgeStrategy(SurgePricingStrategy):
    """
    Standard Supply/Demand Exponential Ratio Strategy.
    Calculates multiplier M = max(1.0, min(max_cap, (demand / max(1, supply))^gamma)).
    """

    def __init__(self, gamma: float = 0.6, max_multiplier: float = 5.0):
        self.gamma = gamma
        self.max_multiplier = max_multiplier

    @property
    def name(self) -> str:
        return "SupplyDemandRatioStrategy"

    def calculate_multiplier(self, supply_count: int, demand_count: int, now: datetime = None) -> float:
        safe_supply = max(1, supply_count)

        if demand_count <= safe_supply:
            return 1.0

        ratio = demand_count / safe_supply
        multiplier = 1.0 + (ratio - 1.0) ** self.gamma
        return round(min(self.max_multiplier, max(1.0, multiplier)), 2)


class TimeOfDaySurgeStrategy(SurgePricingStrategy):
    """
    Combines Supply/Demand ratio with peak time-of-day rush hour boost.
    Morning Rush (08:00 - 10:00) & Evening Rush (17:00 - 20:00).
    """

    def __init__(self, base_strategy: SurgePricingStrategy = None):
        self.base_strategy = base_strategy or SupplyDemandRatioSurgeStrategy()

    @property
    def name(self) -> str:
        return "TimeOfDaySurgeStrategy"

    def calculate_multiplier(self, supply_count: int, demand_count: int, now: datetime = None) -> float:
        base_multiplier = self.base_strategy.calculate_multiplier(supply_count, demand_count, now)
        current_time = now or datetime.now(timezone.utc)
        hour = current_time.hour

        # Morning rush or Evening rush
        if (8 <= hour <= 10) or (17 <= hour <= 20):
            rush_multiplier = 1.25
        elif 0 <= hour <= 4:
            # Late night factor
            rush_multiplier = 1.15
        else:
            rush_multiplier = 1.0

        final_multiplier = base_multiplier * rush_multiplier
        return round(min(5.0, max(1.0, final_multiplier)), 2)


class TieredSurgeStrategy(SurgePricingStrategy):
    """
    Categorizes surge into discrete consumer-friendly tiers (e.g. 1.0x, 1.3x, 1.7x, 2.2x, 3.0x).
    """

    @property
    def name(self) -> str:
        return "TieredSurgeStrategy"

    def calculate_multiplier(self, supply_count: int, demand_count: int, now: datetime = None) -> float:
        safe_supply = max(1, supply_count)
        ratio = demand_count / safe_supply

        if ratio < 1.2:
            return 1.0
        elif ratio < 1.8:
            return 1.3
        elif ratio < 2.5:
            return 1.7
        elif ratio < 4.0:
            return 2.2
        else:
            return 3.0


class FareCalculator:
    """
    Calculates estimated ride fare based on distance, duration, base rates, and surge multiplier.
    Standard Uber pricing formula:
    Fare = Base Fare + (Distance * Rate/km) + (Time * Rate/min) * Surge Multiplier
    """

    def __init__(
        self,
        base_fare: float = 2.50,
        per_km_rate: float = 1.15,
        per_minute_rate: float = 0.25,
        minimum_fare: float = 5.00
    ):
        self.base_fare = base_fare
        self.per_km_rate = per_km_rate
        self.per_minute_rate = per_minute_rate
        self.minimum_fare = minimum_fare

    def calculate_fare(
        self,
        pickup: Location,
        dropoff: Location,
        surge_multiplier: float = 1.0,
        avg_speed_kmh: float = 30.0
    ) -> Tuple[float, float, float]:
        """
        Calculates fare and return tuple (base_fare, total_fare, distance_km).
        """
        distance_km = pickup.haversine_distance_km(dropoff) * 1.35  # Urban distance factor
        travel_time_min = (distance_km / max(avg_speed_kmh, 1.0)) * 60.0

        unadjusted_fare = (
            self.base_fare +
            (distance_km * self.per_km_rate) +
            (travel_time_min * self.per_minute_rate)
        )

        total_fare = max(self.minimum_fare, unadjusted_fare * surge_multiplier)
        return round(unadjusted_fare, 2), round(total_fare, 2), round(distance_km, 2)


class SurgeEngine:
    """
    Context class managing active Surge Pricing Strategy and Fare Computation.
    Supports runtime strategy swapping (Strategy Pattern).
    """

    def __init__(self, strategy: SurgePricingStrategy = None):
        self._strategy = strategy or SupplyDemandRatioSurgeStrategy()
        self.fare_calculator = FareCalculator()

    @property
    def strategy(self) -> SurgePricingStrategy:
        return self._strategy

    def set_strategy(self, strategy: SurgePricingStrategy) -> None:
        """Runtime strategy change."""
        self._strategy = strategy

    def get_surge_info(
        self,
        h3_cell: str,
        supply_count: int,
        demand_count: int,
        now: datetime = None
    ) -> SurgeInfo:
        multiplier = self._strategy.calculate_multiplier(supply_count, demand_count, now)
        return SurgeInfo(
            h3_index=h3_cell,
            active_drivers_count=supply_count,
            pending_requests_count=demand_count,
            surge_multiplier=multiplier,
            strategy_used=self._strategy.name,
            calculated_at=now or datetime.now(timezone.utc)
        )
