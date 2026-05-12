from __future__ import annotations

from typing import Optional

from pydantic import BaseModel


class LiftFeatures(BaseModel):
    livingSpace: Optional[float] = None
    baseRent: Optional[float] = None
    totalRent: Optional[float] = None
    floor: Optional[float] = None
    yearConstructed: Optional[float] = None
    noParkSpaces: Optional[float] = None
    numberOfFloors: Optional[float] = None
    typeOfFlat: Optional[str] = None
    condition: Optional[str] = None
    interiorQual: Optional[str] = None
    regio1: Optional[str] = None
    regio2: Optional[str] = None
    cellar: Optional[bool] = None
    garden: Optional[bool] = None


class BaseRentFeatures(BaseModel):
    livingSpace: Optional[float] = None
    floor: Optional[float] = None
    yearConstructed: Optional[float] = None
    lift: Optional[bool] = None
    serviceCharge: Optional[float] = None
    pricetrend: Optional[float] = None
    picturecount: Optional[float] = None
    facilities_word_count: Optional[float] = None
    noRooms: Optional[float] = None
    numberOfFloors: Optional[float] = None
    interiorQual: Optional[str] = None
    regio1: Optional[str] = None
    regio2: Optional[str] = None
    garden: Optional[bool] = None
