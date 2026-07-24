"""
Database configuration and models for Real Estate Analyzer
"""
from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime, JSON, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
import os

# Database URL - using SQLite for simplicity (switch to PostgreSQL in production)
# For PostgreSQL: postgresql://user:password@localhost/real_estate_db
SQLALCHEMY_DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./real_estate.db")

engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False} if "sqlite" in SQLALCHEMY_DATABASE_URL else {}
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# Database Models
class Property(Base):
    __tablename__ = "properties"
    
    id = Column(Integer, primary_key=True, index=True)
    address = Column(String, index=True)
    city = Column(String, index=True)
    state = Column(String)
    zip_code = Column(String)
    latitude = Column(Float)
    longitude = Column(Float)
    
    # Property characteristics
    price = Column(Float)
    bedrooms = Column(Integer)
    bathrooms = Column(Float)
    square_feet = Column(Float)
    lot_size = Column(Float)
    year_built = Column(Integer)
    property_type = Column(String)  # single_family, condo, townhouse, multi_family
    
    # Condition and renovation
    condition = Column(String)  # excellent, good, fair, poor
    renovation_level = Column(String)  # none, light, medium, heavy
    
    # Financial
    estimated_renovation_cost = Column(Float)
    
    # Metadata
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class Comparable(Base):
    __tablename__ = "comparables"
    
    id = Column(Integer, primary_key=True, index=True)
    address = Column(String)
    city = Column(String)
    state = Column(String)
    zip_code = Column(String)
    latitude = Column(Float)
    longitude = Column(Float)
    
    # Property characteristics
    sale_price = Column(Float)
    sale_date = Column(DateTime)
    bedrooms = Column(Integer)
    bathrooms = Column(Float)
    square_feet = Column(Float)
    lot_size = Column(Float)
    year_built = Column(Integer)
    property_type = Column(String)
    
    # Additional data
    days_on_market = Column(Integer)
    price_per_sqft = Column(Float)
    
    created_at = Column(DateTime, default=datetime.utcnow)


class AnalysisResult(Base):
    __tablename__ = "analysis_results"
    
    id = Column(Integer, primary_key=True, index=True)
    property_id = Column(Integer, index=True)
    
    # Core metrics
    purchase_price = Column(Float)
    arv = Column(Float)  # After Repair Value
    estimated_renovation_cost = Column(Float)
    holding_costs = Column(Float)
    closing_costs = Column(Float)
    
    # Calculated metrics
    total_investment = Column(Float)
    expected_profit = Column(Float)
    roi_percentage = Column(Float)
    profitability_score = Column(Float)  # 0-100
    
    # Market analysis
    price_per_sqft = Column(Float)
    market_avg_price_per_sqft = Column(Float)
    market_trend = Column(String)  # up, down, flat
    predicted_appreciation = Column(Float)
    
    # Comps analysis
    num_comps_used = Column(Integer)
    comp_ids = Column(JSON)
    avg_comp_price = Column(Float)
    
    # Time estimates
    estimated_renovation_time = Column(Integer)  # days
    estimated_time_to_sell = Column(Integer)  # days
    
    # Risk assessment
    risk_level = Column(String)  # low, medium, high
    risk_factors = Column(JSON)
    
    # Recommendation
    recommendation = Column(String)  # buy, negotiate, pass
    max_purchase_price = Column(Float)
    recommendation_details = Column(String)
    
    # Sensitivity analysis
    sensitivity_data = Column(JSON)
    
    created_at = Column(DateTime, default=datetime.utcnow)


class MarketData(Base):
    __tablename__ = "market_data"
    
    id = Column(Integer, primary_key=True, index=True)
    zip_code = Column(String, index=True)
    city = Column(String)
    date = Column(DateTime, index=True)
    
    # Market metrics
    median_price = Column(Float)
    avg_price_per_sqft = Column(Float)
    num_sales = Column(Integer)
    avg_days_on_market = Column(Integer)
    inventory_level = Column(Integer)
    
    created_at = Column(DateTime, default=datetime.utcnow)


# Database initialization
def init_db():
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()