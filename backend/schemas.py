"""
Pydantic schemas for request/response validation
"""
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime


class PropertyCreate(BaseModel):
    address: str
    city: str
    state: str
    zip_code: str
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    
    price: float
    bedrooms: int
    bathrooms: float
    square_feet: float
    lot_size: Optional[float] = None
    year_built: int
    property_type: str = "single_family"
    
    condition: str = "good"  # excellent, good, fair, poor
    renovation_level: str = "light"  # none, light, medium, heavy
    estimated_renovation_cost: Optional[float] = None


class PropertyResponse(PropertyCreate):
    id: int
    created_at: datetime
    
    class Config:
        from_attributes = True


class ComparableCreate(BaseModel):
    address: str
    city: str
    state: str
    zip_code: str
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    
    sale_price: float
    sale_date: datetime
    bedrooms: int
    bathrooms: float
    square_feet: float
    lot_size: Optional[float] = None
    year_built: int
    property_type: str
    days_on_market: Optional[int] = None
    price_per_sqft: Optional[float] = None


class AnalysisRequest(BaseModel):
    property_id: int
    holding_period_months: int = 6
    selling_costs_percent: float = 6.0  # realtor fees
    closing_costs_percent: float = 2.0


class SensitivityAnalysis(BaseModel):
    scenario: str
    purchase_price: float
    renovation_cost: float
    arv: float
    profit: float
    roi: float


class AnalysisResponse(BaseModel):
    property_id: int
    
    # Purchase details
    purchase_price: float
    estimated_renovation_cost: float
    holding_costs: float
    closing_costs: float
    total_investment: float
    
    # Expected outcomes
    arv: float
    expected_profit: float
    roi_percentage: float
    profitability_score: float
    
    # Market context
    price_per_sqft: float
    market_avg_price_per_sqft: float
    market_trend: str
    predicted_appreciation: float
    
    # Comps
    num_comps_used: int
    avg_comp_price: float
    
    # Timeline
    estimated_renovation_time: int
    estimated_time_to_sell: int
    
    # Risk
    risk_level: str
    risk_factors: List[str]
    
    # Recommendation
    recommendation: str
    max_purchase_price: float
    recommendation_details: str
    
    # Sensitivity
    sensitivity_scenarios: List[SensitivityAnalysis]
    
    class Config:
        from_attributes = True


class BulkAnalysisRequest(BaseModel):
    properties: List[PropertyCreate]
    holding_period_months: int = 6
    selling_costs_percent: float = 6.0
    closing_costs_percent: float = 2.0


class BulkAnalysisResponse(BaseModel):
    results: List[AnalysisResponse]
    summary: Dict[str, Any]