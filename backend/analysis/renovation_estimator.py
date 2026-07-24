"""
Renovation Cost Estimator
Estimates renovation costs based on property characteristics and renovation level
"""
import numpy as np
from typing import Dict, Tuple


class RenovationEstimator:
    """
    Estimates renovation costs using rule-based system and cost databases
    """
    
    def __init__(self):
        # Base costs per square foot by renovation level (national averages)
        self.base_cost_per_sqft = {
            'none': 0,
            'light': 15,      # Paint, flooring, minor updates
            'medium': 40,     # Kitchen, bathrooms, HVAC
            'heavy': 80       # Full gut, structural, major systems
        }
        
        # Component-specific costs
        self.component_costs = {
            'kitchen_light': 8000,
            'kitchen_full': 25000,
            'bathroom_light': 3000,
            'bathroom_full': 10000,
            'flooring_per_sqft': 8,
            'paint_per_sqft': 3,
            'roof': 15000,
            'hvac': 12000,
            'electrical': 8000,
            'plumbing': 6000,
            'windows_per_unit': 800,
            'siding_per_sqft': 8,
            'landscaping': 5000
        }
        
        # Age-based adjustments (older properties need more work)
        self.age_multipliers = {
            'new': 0.8,        # < 10 years
            'modern': 1.0,     # 10-30 years
            'older': 1.3,      # 30-60 years
            'historic': 1.6    # 60+ years
        }
        
        # Condition multipliers
        self.condition_multipliers = {
            'excellent': 0.5,
            'good': 0.8,
            'fair': 1.0,
            'poor': 1.4
        }
    
    def estimate_renovation_cost(
        self, 
        property_data: dict, 
        renovation_level: str = 'light'
    ) -> Tuple[float, Dict]:
        """
        Estimate total renovation cost
        Returns: (total_cost, breakdown_dict)
        """
        square_feet = property_data['square_feet']
        year_built = property_data['year_built']
        condition = property_data.get('condition', 'fair')
        bedrooms = property_data['bedrooms']
        bathrooms = property_data['bathrooms']
        
        # Base cost calculation
        base_cost_sqft = self.base_cost_per_sqft.get(renovation_level, 15)
        base_cost = square_feet * base_cost_sqft
        
        # Age category and multiplier
        age = 2024 - year_built
        if age < 10:
            age_category = 'new'
        elif age < 30:
            age_category = 'modern'
        elif age < 60:
            age_category = 'older'
        else:
            age_category = 'historic'
        
        age_multiplier = self.age_multipliers[age_category]
        condition_multiplier = self.condition_multipliers.get(condition, 1.0)
        
        # Component-specific estimates based on renovation level
        component_breakdown = {}
        
        if renovation_level == 'light':
            component_breakdown = {
                'paint': square_feet * self.component_costs['paint_per_sqft'],
                'flooring': square_feet * 0.5 * self.component_costs['flooring_per_sqft'],  # 50% of area
                'kitchen_updates': self.component_costs['kitchen_light'],
                'bathroom_updates': bathrooms * self.component_costs['bathroom_light'],
                'landscaping': self.component_costs['landscaping'] * 0.5,
                'contingency': 0  # Will add later
            }
        
        elif renovation_level == 'medium':
            component_breakdown = {
                'paint': square_feet * self.component_costs['paint_per_sqft'],
                'flooring': square_feet * 0.8 * self.component_costs['flooring_per_sqft'],
                'kitchen_remodel': self.component_costs['kitchen_full'],
                'bathroom_remodel': bathrooms * self.component_costs['bathroom_full'],
                'hvac': self.component_costs['hvac'] if age > 15 else 0,
                'electrical_updates': self.component_costs['electrical'] * 0.5,
                'plumbing_updates': self.component_costs['plumbing'] * 0.5,
                'landscaping': self.component_costs['landscaping'],
                'contingency': 0
            }
        
        elif renovation_level == 'heavy':
            num_windows = int(square_feet / 150)  # Estimate windows
            component_breakdown = {
                'paint': square_feet * self.component_costs['paint_per_sqft'],
                'flooring': square_feet * self.component_costs['flooring_per_sqft'],
                'kitchen_remodel': self.component_costs['kitchen_full'] * 1.5,  # High-end
                'bathroom_remodel': bathrooms * self.component_costs['bathroom_full'] * 1.5,
                'hvac': self.component_costs['hvac'],
                'electrical': self.component_costs['electrical'],
                'plumbing': self.component_costs['plumbing'],
                'roof': self.component_costs['roof'] if age > 20 else 0,
                'windows': num_windows * self.component_costs['windows_per_unit'],
                'siding': square_feet * 0.3 * self.component_costs['siding_per_sqft'],  # 30% needs siding
                'landscaping': self.component_costs['landscaping'] * 1.5,
                'structural': square_feet * 5,  # Structural repairs
                'contingency': 0
            }
        
        else:  # none
            component_breakdown = {
                'minor_repairs': 2000,
                'cleaning': 500,
                'contingency': 0
            }
        
        # Calculate component total
        component_total = sum(component_breakdown.values())
        
        # Apply multipliers
        adjusted_cost = component_total * age_multiplier * condition_multiplier
        
        # Add contingency (10-20% depending on scope)
        contingency_rate = {
            'none': 0.05,
            'light': 0.10,
            'medium': 0.15,
            'heavy': 0.20
        }.get(renovation_level, 0.10)
        
        contingency = adjusted_cost * contingency_rate
        component_breakdown['contingency'] = contingency
        
        total_cost = adjusted_cost + contingency
        
        # Estimate timeline
        timeline_days = self._estimate_timeline(renovation_level, square_feet)
        
        return total_cost, {
            'total_cost': total_cost,
            'base_cost': base_cost,
            'component_breakdown': component_breakdown,
            'age_multiplier': age_multiplier,
            'condition_multiplier': condition_multiplier,
            'contingency': contingency,
            'contingency_rate': contingency_rate,
            'estimated_timeline_days': timeline_days,
            'cost_per_sqft': total_cost / square_feet
        }
    
    def _estimate_timeline(self, renovation_level: str, square_feet: float) -> int:
        """
        Estimate renovation timeline in days
        """
        base_days = {
            'none': 3,
            'light': 14,
            'medium': 45,
            'heavy': 120
        }.get(renovation_level, 30)
        
        # Adjust for size
        if square_feet > 3000:
            base_days = int(base_days * 1.3)
        elif square_feet < 1500:
            base_days = int(base_days * 0.8)
        
        return base_days
    
    def calculate_renovation_roi(
        self, 
        renovation_cost: float, 
        pre_reno_value: float, 
        post_reno_value: float
    ) -> Dict:
        """
        Calculate ROI for renovation
        """
        value_added = post_reno_value - pre_reno_value
        roi = (value_added - renovation_cost) / renovation_cost * 100 if renovation_cost > 0 else 0
        cost_recovered = value_added / renovation_cost * 100 if renovation_cost > 0 else 0
        
        return {
            'renovation_cost': renovation_cost,
            'value_added': value_added,
            'roi_percentage': roi,
            'cost_recovery_percentage': cost_recovered,
            'net_value_gain': value_added - renovation_cost
        }
    
    def suggest_optimal_renovation_level(
        self, 
        property_data: dict,
        comps_avg_condition: str = 'good'
    ) -> str:
        """
        Suggest optimal renovation level based on property condition and market
        """
        current_condition = property_data.get('condition', 'fair')
        age = 2024 - property_data['year_built']
        
        condition_scores = {
            'excellent': 4,
            'good': 3,
            'fair': 2,
            'poor': 1
        }
        
        current_score = condition_scores.get(current_condition, 2)
        market_score = condition_scores.get(comps_avg_condition, 3)
        
        # Need to match or exceed market average
        score_gap = market_score - current_score
        
        if score_gap <= 0:
            return 'light'  # Already at market level
        elif score_gap == 1:
            return 'medium'
        else:
            return 'heavy'