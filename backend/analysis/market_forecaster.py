"""
Market Trend Forecaster
Predicts future price trends using time series analysis
"""
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Tuple
from sklearn.linear_model import LinearRegression


class MarketForecaster:
    """
    Forecasts market trends using:
    1. Historical price trends (simple time series)
    2. Comp sale date analysis
    3. Seasonal adjustments
    """
    
    def __init__(self):
        self.trend_model = LinearRegression()
        self.seasonal_factors = {
            'spring': 1.05,   # March-May (hot market)
            'summer': 1.08,   # June-Aug (peak season)
            'fall': 0.98,     # Sept-Nov (cooling)
            'winter': 0.92    # Dec-Feb (slowest)
        }
    
    def analyze_market_trend(self, comps: List[Tuple[dict, float, dict]]) -> Dict:
        """
        Analyze market trend from comparable sales
        Returns trend direction, appreciation rate, and forecast
        """
        if not comps or len(comps) < 3:
            return {
                'trend': 'insufficient_data',
                'annual_appreciation': 0.0,
                'confidence': 'low',
                'forecast_6_months': 0.0,
                'forecast_12_months': 0.0
            }
        
        # Extract sale dates and prices
        sales_data = []
        for comp, similarity, _ in comps:
            comp_data = comp[0] if isinstance(comp, tuple) else comp
            if comp_data.get('sale_date') and comp_data.get('sale_price'):
                sales_data.append({
                    'date': comp_data['sale_date'],
                    'price': comp_data['sale_price'],
                    'price_per_sqft': comp_data['sale_price'] / comp_data['square_feet']
                })
        
        if len(sales_data) < 3:
            return self._default_market_analysis()
        
        # Sort by date
        sales_data.sort(key=lambda x: x['date'])
        
        # Convert dates to days from earliest sale
        earliest_date = sales_data[0]['date']
        X = []
        y_price = []
        y_price_sqft = []
        
        for sale in sales_data:
            days_elapsed = (sale['date'] - earliest_date).days
            X.append([days_elapsed])
            y_price.append(sale['price'])
            y_price_sqft.append(sale['price_per_sqft'])
        
        X = np.array(X)
        y_price_sqft = np.array(y_price_sqft)
        
        # Fit linear trend model
        self.trend_model.fit(X, y_price_sqft)
        slope = self.trend_model.coef_[0]
        
        # Calculate annual appreciation rate
        avg_price_sqft = np.mean(y_price_sqft)
        daily_change_rate = slope / avg_price_sqft if avg_price_sqft > 0 else 0
        annual_appreciation = daily_change_rate * 365 * 100  # Convert to percentage
        
        # Determine trend direction
        if annual_appreciation > 2:
            trend = 'appreciating'
        elif annual_appreciation < -2:
            trend = 'depreciating'
        else:
            trend = 'stable'
        
        # Forecast future prices
        current_days = X[-1][0]
        forecast_6_months = current_days + 180
        forecast_12_months = current_days + 365
        
        predicted_6m_sqft = self.trend_model.predict([[forecast_6_months]])[0]
        predicted_12m_sqft = self.trend_model.predict([[forecast_12_months]])[0]
        
        current_price_sqft = y_price_sqft[-1]
        appreciation_6m = ((predicted_6m_sqft - current_price_sqft) / current_price_sqft * 100) if current_price_sqft > 0 else 0
        appreciation_12m = ((predicted_12m_sqft - current_price_sqft) / current_price_sqft * 100) if current_price_sqft > 0 else 0
        
        # Calculate confidence based on R² and data quality
        y_pred = self.trend_model.predict(X)
        ss_res = np.sum((y_price_sqft - y_pred) ** 2)
        ss_tot = np.sum((y_price_sqft - np.mean(y_price_sqft)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        if r_squared > 0.7 and len(sales_data) >= 5:
            confidence = 'high'
        elif r_squared > 0.4 and len(sales_data) >= 3:
            confidence = 'medium'
        else:
            confidence = 'low'
        
        # Calculate volatility
        price_std = np.std(y_price_sqft)
        volatility = (price_std / avg_price_sqft * 100) if avg_price_sqft > 0 else 0
        
        return {
            'trend': trend,
            'annual_appreciation': annual_appreciation,
            'forecast_6_months': appreciation_6m,
            'forecast_12_months': appreciation_12m,
            'confidence': confidence,
            'r_squared': r_squared,
            'volatility': volatility,
            'avg_price_per_sqft': avg_price_sqft,
            'current_price_per_sqft': current_price_sqft,
            'predicted_6m_price_sqft': predicted_6m_sqft,
            'predicted_12m_price_sqft': predicted_12m_sqft,
            'num_data_points': len(sales_data),
            'date_range_days': (sales_data[-1]['date'] - sales_data[0]['date']).days
        }
    
    def _default_market_analysis(self) -> Dict:
        """Return conservative default when insufficient data"""
        return {
            'trend': 'unknown',
            'annual_appreciation': 3.0,  # Assume average market appreciation
            'forecast_6_months': 1.5,
            'forecast_12_months': 3.0,
            'confidence': 'low',
            'r_squared': 0.0,
            'volatility': 0.0,
            'note': 'Using market averages due to insufficient comp data'
        }
    
    def estimate_time_to_sell(
        self, 
        property_data: dict, 
        arv: float,
        comps: List[Tuple[dict, float, dict]],
        market_trend: Dict
    ) -> Tuple[int, Dict]:
        """
        Estimate days on market (DOM) for the property
        """
        # Base DOM from comps
        if comps:
            comp_doms = [c[0].get('days_on_market', 45) for c in comps if c[0].get('days_on_market')]
            if comp_doms:
                base_dom = np.median(comp_doms)
            else:
                base_dom = 45  # National average
        else:
            base_dom = 45
        
        # Adjust for market trend
        trend_multipliers = {
            'appreciating': 0.85,  # Faster sales in hot market
            'stable': 1.0,
            'depreciating': 1.25,  # Slower sales in cold market
            'unknown': 1.0
        }
        trend_multiplier = trend_multipliers.get(market_trend.get('trend', 'unknown'), 1.0)
        
        # Adjust for pricing strategy (ARV vs comp avg)
        if comps:
            comp_avg_price = np.mean([c[0]['sale_price'] for c in comps])
            price_ratio = arv / comp_avg_price if comp_avg_price > 0 else 1.0
            
            if price_ratio > 1.1:  # Priced 10% above comps
                price_multiplier = 1.4
            elif price_ratio > 1.05:
                price_multiplier = 1.2
            elif price_ratio < 0.95:  # Priced below comps
                price_multiplier = 0.8
            else:
                price_multiplier = 1.0
        else:
            price_multiplier = 1.0
        
        # Adjust for property condition (after renovation)
        condition_multipliers = {
            'excellent': 0.9,
            'good': 1.0,
            'fair': 1.2,
            'poor': 1.5
        }
        # Assume excellent condition after renovation
        condition_multiplier = condition_multipliers.get('excellent', 0.9)
        
        # Seasonal adjustment
        current_month = datetime.now().month
        if current_month in [3, 4, 5]:
            seasonal_multiplier = 1 / self.seasonal_factors['spring']
        elif current_month in [6, 7, 8]:
            seasonal_multiplier = 1 / self.seasonal_factors['summer']
        elif current_month in [9, 10, 11]:
            seasonal_multiplier = 1 / self.seasonal_factors['fall']
        else:
            seasonal_multiplier = 1 / self.seasonal_factors['winter']
        
        # Final estimate
        estimated_dom = int(
            base_dom * 
            trend_multiplier * 
            price_multiplier * 
            condition_multiplier * 
            seasonal_multiplier
        )
        
        # Cap at reasonable bounds
        estimated_dom = max(7, min(estimated_dom, 180))
        
        return estimated_dom, {
            'base_dom': base_dom,
            'trend_multiplier': trend_multiplier,
            'price_multiplier': price_multiplier,
            'condition_multiplier': condition_multiplier,
            'seasonal_multiplier': seasonal_multiplier,
            'estimated_dom': estimated_dom
        }
    
    def project_arv_at_sale(
        self, 
        current_arv: float, 
        renovation_time: int,
        time_to_sell: int,
        market_trend: Dict
    ) -> float:
        """
        Project what the ARV will be at time of sale (accounting for appreciation)
        """
        total_days = renovation_time + time_to_sell
        annual_appreciation = market_trend.get('annual_appreciation', 3.0) / 100
        
        # Simple compound appreciation
        days_fraction = total_days / 365
        appreciated_value = current_arv * ((1 + annual_appreciation) ** days_fraction)
        
        return appreciated_value