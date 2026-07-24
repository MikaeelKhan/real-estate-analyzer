"""
Comparable Sales Selection Algorithm
Uses weighted similarity scoring to find the best comparable properties
"""
import numpy as np
from datetime import datetime, timedelta
from typing import List, Tuple
from geopy.distance import geodesic


class CompsSelector:
    """
    Selects comparable properties using weighted K-Nearest Neighbors approach
    """
    
    def __init__(self, max_distance_miles=5.0, max_age_days=365, min_comps=3, max_comps=10):
        self.max_distance_miles = max_distance_miles
        self.max_age_days = max_age_days
        self.min_comps = min_comps
        self.max_comps = max_comps
        
        # Feature weights for similarity calculation
        self.weights = {
            'distance': 0.25,
            'square_feet': 0.20,
            'bedrooms': 0.15,
            'bathrooms': 0.10,
            'age': 0.10,
            'lot_size': 0.10,
            'property_type': 0.05,
            'sale_recency': 0.05
        }
    
    def calculate_similarity(self, subject_property: dict, comp: dict) -> Tuple[float, dict]:
        """
        Calculate similarity score between subject property and comparable
        Returns: (similarity_score, feature_scores_dict)
        Higher score = more similar
        """
        scores = {}
        
        # 1. Distance score (0-1, closer is better)
        if subject_property.get('latitude') and comp.get('latitude'):
            distance = geodesic(
                (subject_property['latitude'], subject_property['longitude']),
                (comp['latitude'], comp['longitude'])
            ).miles
            
            if distance > self.max_distance_miles:
                return 0.0, {}  # Too far, exclude
            
            scores['distance'] = 1 - (distance / self.max_distance_miles)
        else:
            # Fallback: use zip code matching
            scores['distance'] = 1.0 if subject_property['zip_code'] == comp['zip_code'] else 0.3
        
        # 2. Square footage score
        sqft_diff = abs(subject_property['square_feet'] - comp['square_feet'])
        sqft_pct_diff = sqft_diff / subject_property['square_feet']
        scores['square_feet'] = max(0, 1 - sqft_pct_diff)  # Perfect match = 1, large diff = 0
        
        # 3. Bedroom score
        bed_diff = abs(subject_property['bedrooms'] - comp['bedrooms'])
        scores['bedrooms'] = max(0, 1 - (bed_diff * 0.3))  # Each bedroom difference reduces score
        
        # 4. Bathroom score
        bath_diff = abs(subject_property['bathrooms'] - comp['bathrooms'])
        scores['bathrooms'] = max(0, 1 - (bath_diff * 0.25))
        
        # 5. Age score (year built)
        age_diff = abs(subject_property['year_built'] - comp['year_built'])
        scores['age'] = max(0, 1 - (age_diff / 50))  # 50 year difference = score 0
        
        # 6. Lot size score
        if subject_property.get('lot_size') and comp.get('lot_size'):
            lot_diff = abs(subject_property['lot_size'] - comp['lot_size'])
            lot_pct_diff = lot_diff / max(subject_property['lot_size'], 1)
            scores['lot_size'] = max(0, 1 - lot_pct_diff)
        else:
            scores['lot_size'] = 0.5  # Neutral if data missing
        
        # 7. Property type score
        scores['property_type'] = 1.0 if subject_property['property_type'] == comp['property_type'] else 0.3
        
        # 8. Sale recency score
        if isinstance(comp['sale_date'], datetime):
            days_old = (datetime.now() - comp['sale_date']).days
        else:
            days_old = (datetime.now() - datetime.fromisoformat(str(comp['sale_date']))).days
        
        if days_old > self.max_age_days:
            return 0.0, {}  # Too old, exclude
        
        scores['sale_recency'] = 1 - (days_old / self.max_age_days)
        
        # Calculate weighted total similarity
        total_similarity = sum(scores[k] * self.weights[k] for k in scores.keys())
        
        return total_similarity, scores
    
    def select_comps(self, subject_property: dict, available_comps: List[dict]) -> List[Tuple[dict, float, dict]]:
        """
        Select best comparable properties
        Returns: List of (comp, similarity_score, feature_scores)
        """
        if not available_comps:
            return []
        
        # Calculate similarity for all comps
        scored_comps = []
        for comp in available_comps:
            similarity, feature_scores = self.calculate_similarity(subject_property, comp)
            if similarity > 0:  # Only include valid comps
                scored_comps.append((comp, similarity, feature_scores))
        
        # Sort by similarity (highest first)
        scored_comps.sort(key=lambda x: x[1], reverse=True)
        
        # Return top N comps
        return scored_comps[:self.max_comps]
    
    def get_comp_statistics(self, selected_comps: List[Tuple[dict, float, dict]]) -> dict:
        """
        Calculate statistics from selected comps
        """
        if not selected_comps:
            return {
                'count': 0,
                'avg_price': 0,
                'median_price': 0,
                'avg_price_per_sqft': 0,
                'price_range': (0, 0),
                'avg_similarity': 0
            }
        
        prices = [comp[0]['sale_price'] for comp in selected_comps]
        price_per_sqft = [comp[0]['sale_price'] / comp[0]['square_feet'] for comp in selected_comps]
        similarities = [comp[1] for comp in selected_comps]
        
        return {
            'count': len(selected_comps),
            'avg_price': np.mean(prices),
            'median_price': np.median(prices),
            'std_price': np.std(prices),
            'avg_price_per_sqft': np.mean(price_per_sqft),
            'median_price_per_sqft': np.median(price_per_sqft),
            'std_price_per_sqft': np.std(price_per_sqft),
            'price_range': (min(prices), max(prices)),
            'avg_similarity': np.mean(similarities),
            'min_similarity': min(similarities)
        }