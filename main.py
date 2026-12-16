"""
FastAPI Main Application for Dynamic Ride-Matching & Surge Pricing Engine.

Provides RESTful endpoints for driver updates, ride requests, surge estimation,
batch matching triggers, and dynamic strategy configuration.
"""

from typing import List, Optional
from fastapi import FastAPI, HTTPException, Query, status
from pydantic import BaseModel, Field

from app.domain.models import Driver, Rider, RideRequest, MatchResult, Location, DriverStatus, SurgeInfo
from app.services.ride_engine import RideEngineService
from app.pricing.strategy import (
    SupplyDemandRatioSurgeStrategy, TimeOfDaySurgeStrategy, TieredSurgeStrategy
)
from app.matching.matcher import HungarianRideMatcher, GreedyPQMatcher


app = FastAPI(
    title="Uber Dynamic Ride-Matching & Surge Pricing Engine",
    description="Principal-Engineer grade Low-Level Design (LLD) project featuring Uber H3 spatial indexing, Hungarian optimal matching, and Strategy pattern surge pricing.",
    version="1.0.0"
)

# Instantiate Global Engine Service
engine = RideEngineService()


# --- Request/Response DTOs ---

class LocationDTO(BaseModel):
    latitude: float = Field(..., ge=-90.0, le=90.0, example=37.7749)
    longitude: float = Field(..., ge=-180.0, le=180.0, example=-122.4194)


class DriverUpdateDTO(BaseModel):
    driver_id: str = Field(..., example="drv_101")
    name: str = Field(..., example="Alex Driver")
    latitude: float = Field(..., ge=-90.0, le=90.0, example=37.7749)
    longitude: float = Field(..., ge=-180.0, le=180.0, example=-122.4194)
    status: DriverStatus = Field(default=DriverStatus.IDLE)
    vehicle_type: str = Field(default="UberX")


class RideRequestDTO(BaseModel):
    rider_id: str = Field(..., example="rider_501")
    pickup: LocationDTO
    dropoff: LocationDTO
    vehicle_type: str = Field(default="UberX")


class StrategyConfigDTO(BaseModel):
    matching_strategy: Optional[str] = Field(None, example="hungarian", description="'hungarian' or 'greedy'")
    pricing_strategy: Optional[str] = Field(None, example="supply_demand", description="'supply_demand', 'time_of_day', or 'tiered'")


# --- API Routes ---

@app.get("/", tags=["Health"])
def root():
    return {
        "service": "Uber Dynamic Ride-Matching Engine",
        "status": "ONLINE",
        "docs": "/docs"
    }


@app.post("/api/v1/drivers/location", response_model=Driver, tags=["Drivers"])
def update_driver_location(dto: DriverUpdateDTO):
    """Updates driver coordinates, vehicle type, and status in spatial index."""
    driver = Driver(
        driver_id=dto.driver_id,
        name=dto.name,
        location=Location(latitude=dto.latitude, longitude=dto.longitude),
        status=dto.status,
        vehicle_type=dto.vehicle_type
    )
    return engine.register_or_update_driver(driver)


@app.post("/api/v1/riders", response_model=Rider, tags=["Riders"])
def register_rider(rider: Rider):
    """Registers a new rider."""
    return engine.register_rider(rider)


@app.post("/api/v1/rides/request", response_model=RideRequest, tags=["Rides"])
def create_ride_request(dto: RideRequestDTO):
    """Creates a ride request, calculates spatial surge, and provides fare estimate."""
    pickup = Location(latitude=dto.pickup.latitude, longitude=dto.pickup.longitude)
    dropoff = Location(latitude=dto.dropoff.latitude, longitude=dto.dropoff.longitude)

    return engine.create_ride_request(
        rider_id=dto.rider_id,
        pickup_location=pickup,
        dropoff_location=dropoff,
        vehicle_type=dto.vehicle_type
    )


@app.post("/api/v1/rides/match", response_model=List[MatchResult], tags=["Matching"])
def trigger_batch_matching(radius_km: float = Query(8.0, ge=1.0, le=20.0)):
    """Triggers global batch ride matching using the configured matching algorithm."""
    return engine.match_pending_requests(max_search_radius_km=radius_km)


@app.get("/api/v1/surge", response_model=SurgeInfo, tags=["Surge Pricing"])
def get_surge_multiplier(
    latitude: float = Query(..., ge=-90.0, le=90.0),
    longitude: float = Query(..., ge=-180.0, le=180.0)
):
    """Retrieves real-time spatial surge info and multiplier for a location."""
    loc = Location(latitude=latitude, longitude=longitude)
    return engine.get_surge_for_location(loc)


@app.post("/api/v1/config/strategy", tags=["Configuration"])
def configure_strategies(config: StrategyConfigDTO):
    """Allows dynamic runtime switching of Matching and Pricing strategies."""
    updated = {}

    if config.matching_strategy:
        if config.matching_strategy.lower() == "hungarian":
            engine.set_matching_strategy(HungarianRideMatcher())
            updated["matching_strategy"] = "HungarianRideMatcher"
        elif config.matching_strategy.lower() == "greedy":
            engine.set_matching_strategy(GreedyPQMatcher())
            updated["matching_strategy"] = "GreedyPQMatcher"
        else:
            raise HTTPException(status_code=400, detail="Invalid matching strategy. Choose 'hungarian' or 'greedy'.")

    if config.pricing_strategy:
        if config.pricing_strategy.lower() == "supply_demand":
            engine.set_pricing_strategy(SupplyDemandRatioSurgeStrategy())
            updated["pricing_strategy"] = "SupplyDemandRatioSurgeStrategy"
        elif config.pricing_strategy.lower() == "time_of_day":
            engine.set_pricing_strategy(TimeOfDaySurgeStrategy())
            updated["pricing_strategy"] = "TimeOfDaySurgeStrategy"
        elif config.pricing_strategy.lower() == "tiered":
            engine.set_pricing_strategy(TieredSurgeStrategy())
            updated["pricing_strategy"] = "TieredSurgeStrategy"
        else:
            raise HTTPException(status_code=400, detail="Invalid pricing strategy. Choose 'supply_demand', 'time_of_day', or 'tiered'.")

    return {"message": "Strategy updated successfully", "active": updated}


@app.get("/api/v1/system/status", tags=["System"])
def get_system_status():
    """Returns active metrics for drivers, requests, and current active strategies."""
    return engine.get_system_status()
