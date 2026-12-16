"""
Domain Models for Dynamic Ride-Matching & Surge Pricing Engine.

Defines key entities: Location, Driver, Rider, RideRequest, MatchResult, and SurgeInfo.
Follows SOLID principles and robust Pydantic schemas.
"""

from enum import Enum
from typing import Optional
from datetime import datetime, timezone
import math
from pydantic import BaseModel, Field


class DriverStatus(str, Enum):
    IDLE = "IDLE"
    EN_ROUTE = "EN_ROUTE"
    ON_TRIP = "ON_TRIP"
    OFFLINE = "OFFLINE"


class RideStatus(str, Enum):
    PENDING = "PENDING"
    MATCHED = "MATCHED"
    IN_PROGRESS = "IN_PROGRESS"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"


class Location(BaseModel):
    latitude: float = Field(..., ge=-90.0, le=90.0, description="Latitude in degrees")
    longitude: float = Field(..., ge=-180.0, le=180.0, description="Longitude in degrees")

    def haversine_distance_km(self, other: "Location") -> float:
        """
        Calculates the great-circle distance between two points on the Earth
        using the Haversine formula in kilometers.
        """
        R = 6371.0  # Earth's radius in kilometers

        lat1_rad = math.radians(self.latitude)
        lon1_rad = math.radians(self.longitude)
        lat2_rad = math.radians(other.latitude)
        lon2_rad = math.radians(other.longitude)

        dlat = lat2_rad - lat1_rad
        dlon = lon2_rad - lon1_rad

        a = (math.sin(dlat / 2.0) ** 2 +
             math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2.0) ** 2)
        c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))

        return R * c

    def estimated_travel_time_minutes(self, destination: "Location", avg_speed_kmh: float = 30.0) -> float:
        """
        Estimates travel time in minutes based on Haversine distance and average speed.
        """
        dist_km = self.haversine_distance_km(destination)
        # Add 1.35 multiplier to account for road curvature / urban routing factor
        road_distance_km = dist_km * 1.35
        hours = road_distance_km / max(avg_speed_kmh, 1.0)
        return hours * 60.0


class Driver(BaseModel):
    driver_id: str = Field(..., description="Unique driver identifier")
    name: str = Field(..., description="Driver full name")
    location: Location = Field(..., description="Current GPS coordinates")
    status: DriverStatus = Field(default=DriverStatus.IDLE, description="Current availability state")
    rating: float = Field(default=5.0, ge=1.0, le=5.0, description="Driver rating from 1 to 5")
    vehicle_type: str = Field(default="UberX", description="Vehicle category (UberX, UberXL, Black)")
    last_updated: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Rider(BaseModel):
    rider_id: str = Field(..., description="Unique rider identifier")
    name: str = Field(..., description="Rider full name")
    rating: float = Field(default=5.0, ge=1.0, le=5.0)


class RideRequest(BaseModel):
    request_id: str = Field(..., description="Unique ride request ID")
    rider_id: str = Field(..., description="ID of rider placing the request")
    pickup_location: Location = Field(..., description="Requested pickup point")
    dropoff_location: Location = Field(..., description="Requested destination")
    status: RideStatus = Field(default=RideStatus.PENDING, description="Ride request state")
    vehicle_type: str = Field(default="UberX", description="Requested vehicle type")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    matched_driver_id: Optional[str] = None
    surge_multiplier: float = Field(default=1.0, ge=1.0)
    base_fare: float = Field(default=0.0, ge=0.0)
    total_fare: float = Field(default=0.0, ge=0.0)


class MatchResult(BaseModel):
    request_id: str
    driver_id: str
    rider_id: str
    pickup_distance_km: float
    estimated_pickup_time_minutes: float
    surge_multiplier: float
    estimated_total_fare: float
    matched_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SurgeInfo(BaseModel):
    h3_index: str = Field(..., description="Uber H3 spatial cell ID")
    active_drivers_count: int = Field(..., ge=0)
    pending_requests_count: int = Field(..., ge=0)
    surge_multiplier: float = Field(..., ge=1.0)
    strategy_used: str = Field(...)
    calculated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
