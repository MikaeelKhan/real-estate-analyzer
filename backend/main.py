"""
FastAPI Main Application
Real Estate Investment Analyzer Backend
"""
from fastapi import FastAPI, Depends, HTTPException, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from typing import List
import pandas as pd
import io
from datetime import datetime, timedelta

from database import get_db, init_db, Property, Comparable, AnalysisResult
from schemas import (
    PropertyCreate, PropertyResponse, AnalysisRequest, AnalysisResponse,
    BulkAnalysisRequest, BulkAnalysisResponse, SensitivityAnalysis
)
from analysis.comps_selector import CompsSelector
from analysis.avm_model import AVMModel
from analysis.renovation_estimator import RenovationEstimator
from analysis.market_forecaster import MarketForecaster
from analysis.profitability_scorer import ProfitabilityScorer

# Initialize FastAPI app
app = FastAPI(
    title="Real Estate Investment Analyzer",
    description="API for analyzing fix-and-flip investment opportunities",
    version="1.0.0"
)

# CORS middleware for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],  # Vite default port
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize analysis engines
comps_selector = CompsSelector()
avm_model = AVMModel()
renovation_estimator = RenovationEstimator()
market_forecaster = MarketForecaster()
profitability_scorer = ProfitabilityScorer()

# Initialize database on startup
@app.on_event("startup")
def startup_event():
    init_db()
    print("Database initialized")
    # Optionally load sample data or train models here

@app.get("/")
def read_root():
    return {
        "message": "Real Estate Investment Analyzer API",
        "version": "1.0.0",
        "endpoints": {
            "properties": "/properties",
            "analyze": "/analyze/{property_id}",
            "upload": "/upload-csv"
        }
    }

@app.post("/properties", response_model=PropertyResponse)
def create_property(property: PropertyCreate, db: Session = Depends(get_db)):
    """
    Create a new property for analysis
    """
    # Convert Pydantic model to dict and create DB object
    prop_data = property.dict()
    db_property = Property(**prop_data)
    
    db.add(db_property)
    db.commit()
    db.refresh(db_property)
    
    return db_property

@app.get("/properties", response_model=List[PropertyResponse])
def get_properties(skip: int = 0, limit: int = 100, db: Session = Depends(get_db)):
    """
    Get list of all properties
    """
    properties = db.query(Property).offset(skip).limit(limit).all()
    return properties

@app.get("/properties/{property_id}", response_model=PropertyResponse)
def get_property(property_id: int, db: Session = Depends(get_db)):
    """
    Get specific property by ID
    """
    property = db.query(Property).filter(Property.id == property_id).first()
    if not property:
        raise HTTPException(status_code=404, detail="Property not found")
    return property

@app.post("/analyze/{property_id}", response_model=AnalysisResponse)
def analyze_property(
    property_id: int,
    analysis_request: AnalysisRequest,
    db: Session = Depends(get_db)
):
    """
    Main analysis endpoint - analyzes investment potential of a property
    """
    # 1. Get property from database
    property = db.query(Property).filter(Property.id == property_id).first()
    if not property:
        raise HTTPException(status_code=404, detail="Property not found")
    
    # Convert to dict for analysis functions
    property_dict = {
        'id': property.id,
        'address': property.address,
        'city': property.city,
        'state': property.state,
        'zip_code': property.zip_code,
        'latitude': property.latitude,
        'longitude': property.longitude,
        'price': property.price,
        'bedrooms': property.bedrooms,
        'bathrooms': property.bathrooms,
        'square_feet': property.square_feet,
        'lot_size': property.lot_size,
        'year_built': property.year_built,
        'property_type': property.property_type,
        'condition': property.condition,
        'renovation_level': property.renovation_level
    }
    
    # 2. Find comparable sales
    available_comps = db.query(Comparable).filter(
        Comparable.zip_code == property.zip_code
    ).all()
    
    # Convert comps to dict format
    comps_list = []
    for comp in available_comps:
        comps_list.append({
            'id': comp.id,
            'address': comp.address,
            'city': comp.city,
            'state': comp.state,
            'zip_code': comp.zip_code,
            'latitude': comp.latitude,
            'longitude': comp.longitude,
            'sale_price': comp.sale_price,
            'sale_date': comp.sale_date,
            'bedrooms': comp.bedrooms,
            'bathrooms': comp.bathrooms,
            'square_feet': comp.square_feet,
            'lot_size': comp.lot_size,
            'year_built': comp.year_built,
            'property_type': comp.property_type,
            'days_on_market': comp.days_on_market,
            'price_per_sqft': comp.price_per_sqft
        })
    
    selected_comps = comps_selector.select_comps(property_dict, comps_list)
    comps_stats = comps_selector.get_comp_statistics(selected_comps)
    
    # 3. Estimate ARV (After Repair Value)
    arv, arv_details = avm_model.predict_arv(property_dict, selected_comps)
    
    # 4. Estimate renovation cost
    renovation_cost, reno_details = renovation_estimator.estimate_renovation_cost(
        property_dict,
        property.renovation_level
    )
    
    # 5. Analyze market trend
    market_trend = market_forecaster.analyze_market_trend(selected_comps)
    
    # 6. Estimate time to sell
    time_to_sell, time_details = market_forecaster.estimate_time_to_sell(
        property_dict,
        arv,
        selected_comps,
        market_trend
    )
    
    # 7. Project ARV at future sale date
    renovation_time = reno_details['estimated_timeline_days']
    future_arv = market_forecaster.project_arv_at_sale(
        arv,
        renovation_time,
        time_to_sell,
        market_trend
    )
    
    # 8. Calculate holding costs
    holding_months = analysis_request.holding_period_months
    monthly_holding = property.price * 0.01  # 1% of purchase price per month (property tax, insurance, utilities, loan interest)
    holding_costs = monthly_holding * holding_months
    
    # 9. Calculate selling costs
    selling_costs = future_arv * (analysis_request.selling_costs_percent / 100)
    closing_costs = property.price * (analysis_request.closing_costs_percent / 100)
    
    # 10. Calculate total investment and profit
    total_investment = property.price + renovation_cost + holding_costs + closing_costs
    expected_profit = future_arv - total_investment - selling_costs
    roi = (expected_profit / total_investment * 100) if total_investment > 0 else 0
    
    # 11. Assess risk
    risk_assessment = profitability_scorer.assess_risk(
        property.price,
        future_arv,
        renovation_cost,
        market_trend,
        arv_details.get('confidence', 'medium'),
        comps_stats
    )
    
    # 12. Calculate profitability score
    profitability_score, score_details = profitability_scorer.calculate_profitability_score(
        property.price,
        future_arv,
        renovation_cost,
        holding_costs,
        selling_costs + closing_costs,
        market_trend,
        risk_assessment,
        time_to_sell,
        arv_details.get('confidence', 'medium')
    )
    
    # 13. Generate recommendation
    recommendation_data = profitability_scorer.generate_recommendation(
        profitability_score,
        roi,
        expected_profit,
        property.price,
        future_arv,
        risk_assessment['risk_level'],
        market_trend
    )
    
    # 14. Sensitivity analysis
    sensitivity_scenarios = profitability_scorer.generate_sensitivity_analysis(
        property.price,
        renovation_cost,
        future_arv,
        holding_costs,
        selling_costs + closing_costs
    )
    
    # 15. Save analysis to database
    analysis_result = AnalysisResult(
        property_id=property_id,
        purchase_price=property.price,
        arv=future_arv,
        estimated_renovation_cost=renovation_cost,
        holding_costs=holding_costs,
        closing_costs=closing_costs + selling_costs,
        total_investment=total_investment,
        expected_profit=expected_profit,
        roi_percentage=roi,
        profitability_score=profitability_score,
        price_per_sqft=property.price / property.square_feet,
        market_avg_price_per_sqft=comps_stats.get('avg_price_per_sqft', 0),
        market_trend=market_trend.get('trend', 'unknown'),
        predicted_appreciation=market_trend.get('annual_appreciation', 0),
        num_comps_used=comps_stats.get('count', 0),
        comp_ids=[],
        avg_comp_price=comps_stats.get('avg_price', 0),
        estimated_renovation_time=renovation_time,
        estimated_time_to_sell=time_to_sell,
        risk_level=risk_assessment['risk_level'],
        risk_factors=risk_assessment['risk_factors'],
        recommendation=recommendation_data['recommendation'],
        max_purchase_price=recommendation_data['max_purchase_price'],
        recommendation_details=recommendation_data['message'],
        sensitivity_data=sensitivity_scenarios
    )
    
    db.add(analysis_result)
    db.commit()
    
    # 16. Prepare response
    response = AnalysisResponse(
        property_id=property_id,
        purchase_price=property.price,
        estimated_renovation_cost=renovation_cost,
        holding_costs=holding_costs,
        closing_costs=closing_costs + selling_costs,
        total_investment=total_investment,
        arv=future_arv,
        expected_profit=expected_profit,
        roi_percentage=roi,
        profitability_score=profitability_score,
        price_per_sqft=property.price / property.square_feet,
        market_avg_price_per_sqft=comps_stats.get('avg_price_per_sqft', 0),
        market_trend=market_trend.get('trend', 'unknown'),
        predicted_appreciation=market_trend.get('annual_appreciation', 0),
        num_comps_used=comps_stats.get('count', 0),
        avg_comp_price=comps_stats.get('avg_price', 0),
        estimated_renovation_time=renovation_time,
        estimated_time_to_sell=time_to_sell,
        risk_level=risk_assessment['risk_level'],
        risk_factors=risk_assessment['risk_factors'],
        recommendation=recommendation_data['recommendation'],
        max_purchase_price=recommendation_data['max_purchase_price'],
        recommendation_details=recommendation_data['message'],
        sensitivity_scenarios=sensitivity_scenarios
    )
    
    return response

@app.post("/upload-csv")
async def upload_csv(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    Upload CSV file with multiple properties and/or comparables
    Expected columns: address, city, state, zip_code, price/sale_price, bedrooms, bathrooms, 
                     square_feet, year_built, property_type, etc.
    """
    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        
        properties_added = 0
        comps_added = 0
        
        # Check if this is a property file or comp file based on columns
        is_comp_file = 'sale_price' in df.columns and 'sale_date' in df.columns
        
        for _, row in df.iterrows():
            try:
                if is_comp_file:
                    # Add as comparable
                    comp = Comparable(
                        address=row.get('address'),
                        city=row.get('city'),
                        state=row.get('state'),
                        zip_code=str(row.get('zip_code')),
                        latitude=row.get('latitude'),
                        longitude=row.get('longitude'),
                        sale_price=float(row.get('sale_price')),
                        sale_date=pd.to_datetime(row.get('sale_date')),
                        bedrooms=int(row.get('bedrooms', 3)),
                        bathrooms=float(row.get('bathrooms', 2)),
                        square_feet=float(row.get('square_feet')),
                        lot_size=float(row.get('lot_size', 0)),
                        year_built=int(row.get('year_built')),
                        property_type=row.get('property_type', 'single_family'),
                        days_on_market=int(row.get('days_on_market', 45)),
                        price_per_sqft=float(row.get('sale_price')) / float(row.get('square_feet'))
                    )
                    db.add(comp)
                    comps_added += 1
                else:
                    # Add as property
                    prop = Property(
                        address=row.get('address'),
                        city=row.get('city'),
                        state=row.get('state'),
                        zip_code=str(row.get('zip_code')),
                        latitude=row.get('latitude'),
                        longitude=row.get('longitude'),
                        price=float(row.get('price')),
                        bedrooms=int(row.get('bedrooms', 3)),
                        bathrooms=float(row.get('bathrooms', 2)),
                        square_feet=float(row.get('square_feet')),
                        lot_size=float(row.get('lot_size', 0)),
                        year_built=int(row.get('year_built')),
                        property_type=row.get('property_type', 'single_family'),
                        condition=row.get('condition', 'fair'),
                        renovation_level=row.get('renovation_level', 'medium')
                    )
                    db.add(prop)
                    properties_added += 1
            except Exception as e:
                print(f"Error processing row: {e}")
                continue
        
        db.commit()
        
        return {
            "message": "CSV processed successfully",
            "properties_added": properties_added,
            "comparables_added": comps_added,
            "total_rows": len(df)
        }
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing CSV: {str(e)}")

@app.post("/seed-sample-data")
def seed_sample_data(db: Session = Depends(get_db)):
    """
    Seed database with sample data for testing
    """
    # Sample properties
    sample_properties = [
        {
            'address': '123 Main St',
            'city': 'Houston',
            'state': 'TX',
            'zip_code': '77001',
            'latitude': 29.7604,
            'longitude': -95.3698,
            'price': 250000,
            'bedrooms': 3,
            'bathrooms': 2,
            'square_feet': 1800,
            'lot_size': 6000,
            'year_built': 1985,
            'property_type': 'single_family',
            'condition': 'fair',
            'renovation_level': 'medium'
        }
    ]
    
    # Sample comps
    sample_comps = [
        {
            'address': '456 Oak Ave',
            'city': 'Houston',
            'state': 'TX',
            'zip_code': '77001',
            'latitude': 29.7614,
            'longitude': -95.3688,
            'sale_price': 320000,
            'sale_date': datetime.utcnow() - timedelta(days=45),
            'bedrooms': 3,
            'bathrooms': 2,
            'square_feet': 1850,
            'lot_size': 6200,
            'year_built': 1987,
            'property_type': 'single_family',
            'days_on_market': 35,
            'price_per_sqft': 173
        },
        {
            'address': '789 Elm St',
            'city': 'Houston',
            'state': 'TX',
            'zip_code': '77001',
            'latitude': 29.7624,
            'longitude': -95.3708,
            'sale_price': 305000,
            'sale_date': datetime.utcnow() - timedelta(days=25),
            'bedrooms': 3,
            'bathrooms': 2,
            'square_feet': 1780,
            'lot_size': 5800,
            'year_built': 1983,
            'property_type': 'single_family',
            'days_on_market': 42,
            'price_per_sqft': 171
        }
    ]
    
    for prop_data in sample_properties:
        prop = Property(**prop_data)
        db.add(prop)
    
    for comp_data in sample_comps:
        comp = Comparable(**comp_data)
        db.add(comp)
    
    db.commit()
    
    return {"message": "Sample data seeded successfully"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)