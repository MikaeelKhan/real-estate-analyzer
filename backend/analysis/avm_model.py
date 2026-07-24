"""
Automated Valuation Model (AVM) for ARV Prediction
Uses ensemble of regression models and comp-based adjustments
"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from typing import List, Dict, Tuple
import warnings
warnings.filterwarnings('ignore')


class AVMModel:
    """
    Predicts After Repair Value (ARV) using multiple approaches:
    1. Comp-based valuation (CMA - Comparative Market Analysis)
    2. ML regression models (when sufficient training data exists)
    3. Price per square foot adjustments
    """
    
    def __init__(self):
        self.models = {
            'linear': LinearRegression(),
            'random_forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'gradient_boost': GradientBoostingRegressor(n_estimators=100, random_state=42)
        }
        self.scaler = StandardScaler()
        self.is_trained = False
    
    def prepare_features(self, property_data: dict) -> np.ndarray:
        """
        Extract features for ML model
        """
        features = [
            property_data['square_feet'],
            property_data['bedrooms'],
            property_data['bathrooms'],
            property_data.get('lot_size', 0),
            2024 - property_data['year_built'],  # age of property
            self._encode_property_type(property_data['property_type']),
            self._encode_condition(property_data.get('condition', 'good'))
        ]
        return np.array(features).reshape(1, -1)
    
    def _encode_property_type(self, prop_type: str) -> int:
        """One-hot encode property type"""
        mapping = {
            'single_family': 1,
            'condo': 2,
            'townhouse': 3,
            'multi_family': 4
        }
        return mapping.get(prop_type, 1)
    
    def _encode_condition(self, condition: str) -> int:
        """Encode condition as numeric"""
        mapping = {
            'excellent': 4,
            'good': 3,
            'fair': 2,
            'poor': 1
        }
        return mapping.get(condition, 3)
    
    def train(self, training_data: List[dict]):
        """
        Train ML models on historical sales data
        training_data: List of properties with sale_price
        """
        if len(training_data) < 10:
            print("Warning: Insufficient training data for ML models")
            return
        
        X = []
        y = []
        
        for prop in training_data:
            features = self.prepare_features(prop)[0]
            X.append(features)
            y.append(prop['sale_price'])
        
        X = np.array(X)
        y = np.array(y)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train all models
        for name, model in self.models.items():
            model.fit(X_scaled, y)
        
        self.is_trained = True
        print(f"AVM models trained on {len(training_data)} properties")
    
    def predict_arv_comp_based(self, subject_property: dict, comps: List[Tuple[dict, float, dict]]) -> Tuple[float, dict]:
        """
        Predict ARV using Comparative Market Analysis (CMA) approach
        This is the primary method and most reliable
        """
        if not comps:
            # Fallback: use subject property price if no comps
            return subject_property['price'], {
                'method': 'fallback',
                'confidence': 'low'
            }
        
        # Method 1: Weighted average based on similarity
        weighted_prices = []
        total_weight = 0
        
        for comp, similarity, _ in comps:
            # Adjust comp price for differences
            adjusted_price = self._adjust_comp_price(subject_property, comp[0] if isinstance(comp, tuple) else comp)
            weight = similarity  # Use similarity as weight
            weighted_prices.append(adjusted_price * weight)
            total_weight += weight
        
        weighted_avg = sum(weighted_prices) / total_weight if total_weight > 0 else np.mean([c[0]['sale_price'] for c in comps])
        
        # Method 2: Price per square foot approach
        comp_price_per_sqft = np.mean([c[0]['sale_price'] / c[0]['square_feet'] for c in comps])
        sqft_based_value = comp_price_per_sqft * subject_property['square_feet']
        
        # Method 3: Median comp price with adjustment
        median_comp_price = np.median([c[0]['sale_price'] for c in comps])
        median_adj = self._adjust_comp_price(subject_property, comps[0][0])
        
        # Ensemble: weighted average of methods
        arv_estimate = (
            weighted_avg * 0.50 +      # Primary method
            sqft_based_value * 0.35 +  # Price per sqft
            median_adj * 0.15          # Median adjustment
        )
        
        # Calculate confidence based on comp quality
        comp_prices = [c[0]['sale_price'] for c in comps]
        price_std = np.std(comp_prices)
        price_cv = price_std / np.mean(comp_prices) if np.mean(comp_prices) > 0 else 1
        avg_similarity = np.mean([c[1] for c in comps])
        
        confidence = self._calculate_confidence(len(comps), price_cv, avg_similarity)
        
        return arv_estimate, {
            'method': 'comp_based_cma',
            'weighted_avg': weighted_avg,
            'sqft_based': sqft_based_value,
            'median_based': median_adj,
            'confidence': confidence,
            'comp_price_range': (min(comp_prices), max(comp_prices)),
            'comp_price_std': price_std,
            'avg_similarity': avg_similarity
        }
    
    def _adjust_comp_price(self, subject: dict, comp: dict) -> float:
        """
        Adjust comparable sale price for differences with subject property
        Uses rule-based adjustments
        """
        base_price = comp['sale_price']
        
        # Square footage adjustment
        sqft_diff = subject['square_feet'] - comp['square_feet']
        price_per_sqft = base_price / comp['square_feet']
        sqft_adjustment = sqft_diff * price_per_sqft
        
        # Bedroom adjustment (~$10k per bedroom difference)
        bed_diff = subject['bedrooms'] - comp['bedrooms']
        bed_adjustment = bed_diff * 10000
        
        # Bathroom adjustment (~$7k per bathroom difference)
        bath_diff = subject['bathrooms'] - comp['bathrooms']
        bath_adjustment = bath_diff * 7000
        
        # Age adjustment (~$1k per year for properties < 20 years old)
        age_diff = (2024 - subject['year_built']) - (2024 - comp['year_built'])
        age_adjustment = 0
        if abs(age_diff) < 20:
            age_adjustment = -age_diff * 1000
        
        # Lot size adjustment (if available)
        lot_adjustment = 0
        if subject.get('lot_size') and comp.get('lot_size'):
            lot_diff = subject['lot_size'] - comp['lot_size']
            lot_adjustment = lot_diff * 2  # $2 per sqft of lot
        
        adjusted_price = base_price + sqft_adjustment + bed_adjustment + bath_adjustment + age_adjustment + lot_adjustment
        
        return max(adjusted_price, base_price * 0.5)  # Don't adjust more than 50% down
    
    def _calculate_confidence(self, num_comps: int, price_cv: float, avg_similarity: float) -> str:
        """
        Calculate confidence level in valuation
        """
        score = 0
        
        # More comps = higher confidence
        if num_comps >= 5:
            score += 3
        elif num_comps >= 3:
            score += 2
        else:
            score += 1
        
        # Lower price variation = higher confidence
        if price_cv < 0.1:
            score += 3
        elif price_cv < 0.2:
            score += 2
        else:
            score += 1
        
        # Higher similarity = higher confidence
        if avg_similarity > 0.7:
            score += 3
        elif avg_similarity > 0.5:
            score += 2
        else:
            score += 1
        
        if score >= 8:
            return 'high'
        elif score >= 5:
            return 'medium'
        else:
            return 'low'
    
    def predict_arv_ml_based(self, subject_property: dict) -> float:
        """
        Predict ARV using trained ML models (secondary method)
        Only used when models are trained
        """
        if not self.is_trained:
            return None
        
        features = self.prepare_features(subject_property)
        features_scaled = self.scaler.transform(features)
        
        predictions = []
        for name, model in self.models.items():
            pred = model.predict(features_scaled)[0]
            predictions.append(pred)
        
        # Return ensemble average
        return np.mean(predictions)
    
    def predict_arv(self, subject_property: dict, comps: List[Tuple[dict, float, dict]]) -> Tuple[float, dict]:
        """
        Main ARV prediction method - combines comp-based and ML approaches
        """
        # Primary: Comp-based valuation
        comp_arv, comp_details = self.predict_arv_comp_based(subject_property, comps)
        
        # Secondary: ML-based (if available)
        ml_arv = self.predict_arv_ml_based(subject_property)
        
        if ml_arv and self.is_trained:
            # Ensemble both approaches
            final_arv = comp_arv * 0.75 + ml_arv * 0.25
            comp_details['ml_estimate'] = ml_arv
            comp_details['final_method'] = 'ensemble'
        else:
            final_arv = comp_arv
            comp_details['final_method'] = 'comp_only'
        
        return final_arv, comp_details