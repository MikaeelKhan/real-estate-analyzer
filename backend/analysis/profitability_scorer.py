"""
Profitability Scorer and Recommendation Engine
Calculates comprehensive investment score and provides buy/pass recommendations
"""
import numpy as np
from typing import Dict, List, Tuple


class ProfitabilityScorer:
    """
    Scores investment opportunity 0-100 and provides actionable recommendations
    """
    
    def __init__(self):
        # Score weights for different factors
        self.weights = {
            'roi': 0.30,            # Return on investment
            'profit_margin': 0.25,  # Net profit as % of ARV
            'market_trend': 0.15,   # Market appreciation
            'risk': 0.15,           # Risk level (inverse)
            'liquidity': 0.10,      # Time to exit
            'confidence': 0.05      # Data confidence
        }
        
        # Thresholds for recommendations
        self.min_roi_buy = 20       # Minimum 20% ROI to recommend buy
        self.min_profit_buy = 30000  # Minimum $30k profit to recommend buy
        self.excellent_score = 80
        self.good_score = 60
        self.poor_score = 40
    
    def calculate_profitability_score(
        self,
        purchase_price: float,
        arv: float,
        renovation_cost: float,
        holding_costs: float,
        selling_costs: float,
        market_trend: Dict,
        risk_assessment: Dict,
        time_to_sell: int,
        valuation_confidence: str
    ) -> Tuple[float, Dict]:
        """
        Calculate comprehensive profitability score (0-100)
        """
        # Calculate core financial metrics
        total_costs = purchase_price + renovation_cost + holding_costs + selling_costs
        net_profit = arv - total_costs
        roi = (net_profit / total_costs * 100) if total_costs > 0 else 0
        profit_margin = (net_profit / arv * 100) if arv > 0 else 0
        
        # Score each component (0-100)
        scores = {}
        
        # 1. ROI Score
        scores['roi'] = self._score_roi(roi)
        
        # 2. Profit Margin Score
        scores['profit_margin'] = self._score_profit_margin(profit_margin)
        
        # 3. Market Trend Score
        scores['market_trend'] = self._score_market_trend(market_trend)
        
        # 4. Risk Score (inverted - lower risk = higher score)
        scores['risk'] = self._score_risk(risk_assessment)
        
        # 5. Liquidity Score (time to exit)
        scores['liquidity'] = self._score_liquidity(time_to_sell)
        
        # 6. Confidence Score
        scores['confidence'] = self._score_confidence(valuation_confidence, risk_assessment)
        
        # Calculate weighted total score
        total_score = sum(scores[k] * self.weights[k] for k in scores.keys())
        
        # Cap at 0-100
        total_score = max(0, min(100, total_score))
        
        return total_score, {
            'total_score': total_score,
            'component_scores': scores,
            'weights': self.weights,
            'roi': roi,
            'profit_margin': profit_margin,
            'net_profit': net_profit
        }
    
    def _score_roi(self, roi: float) -> float:
        """
        Score ROI on 0-100 scale
        0% = 0, 30% = 75, 50%+ = 100
        """
        if roi <= 0:
            return 0
        elif roi >= 50:
            return 100
        else:
            # Linear scaling
            return (roi / 50) * 100
    
    def _score_profit_margin(self, margin: float) -> float:
        """
        Score profit margin
        0% = 0, 15% = 75, 25%+ = 100
        """
        if margin <= 0:
            return 0
        elif margin >= 25:
            return 100
        else:
            return (margin / 25) * 100
    
    def _score_market_trend(self, market_trend: Dict) -> float:
        """
        Score market trend
        """
        trend = market_trend.get('trend', 'unknown')
        annual_appreciation = market_trend.get('annual_appreciation', 3.0)
        
        # Base score from trend direction
        trend_scores = {
            'appreciating': 80,
            'stable': 60,
            'depreciating': 30,
            'unknown': 50
        }
        base_score = trend_scores.get(trend, 50)
        
        # Adjust for appreciation rate
        if annual_appreciation > 5:
            base_score += 15
        elif annual_appreciation > 8:
            base_score += 20
        elif annual_appreciation < 0:
            base_score -= 20
        
        return max(0, min(100, base_score))
    
    def _score_risk(self, risk_assessment: Dict) -> float:
        """
        Score risk (lower risk = higher score)
        """
        risk_level = risk_assessment.get('risk_level', 'medium')
        
        risk_scores = {
            'low': 90,
            'medium': 65,
            'high': 30,
            'very_high': 10
        }
        
        base_score = risk_scores.get(risk_level, 50)
        
        # Adjust for specific risk factors
        num_risk_factors = len(risk_assessment.get('risk_factors', []))
        if num_risk_factors > 3:
            base_score -= 10
        
        return max(0, base_score)
    
    def _score_liquidity(self, time_to_sell: int) -> float:
        """
        Score based on time to exit (faster = better)
        30 days = 100, 90 days = 70, 180 days = 40
        """
        if time_to_sell <= 30:
            return 100
        elif time_to_sell >= 180:
            return 30
        else:
            # Linear interpolation
            return 100 - ((time_to_sell - 30) / 150 * 70)
    
    def _score_confidence(self, valuation_confidence: str, risk_assessment: Dict) -> float:
        """
        Score data confidence
        """
        confidence_scores = {
            'high': 90,
            'medium': 70,
            'low': 40
        }
        
        return confidence_scores.get(valuation_confidence, 50)
    
    def assess_risk(
        self,
        purchase_price: float,
        arv: float,
        renovation_cost: float,
        market_trend: Dict,
        valuation_confidence: str,
        comps_stats: Dict
    ) -> Dict:
        """
        Comprehensive risk assessment
        """
        risk_factors = []
        risk_points = 0  # Lower is better
        
        # 1. Price vs ARV ratio
        price_to_arv = purchase_price / arv if arv > 0 else 1
        if price_to_arv > 0.85:
            risk_factors.append("Purchase price too close to ARV - limited margin")
            risk_points += 15
        elif price_to_arv > 0.75:
            risk_factors.append("Moderate margin - less room for error")
            risk_points += 8
        
        # 2. Renovation scope risk
        reno_to_arv = renovation_cost / arv if arv > 0 else 0
        if reno_to_arv > 0.30:
            risk_factors.append("High renovation cost relative to ARV")
            risk_points += 12
        elif reno_to_arv > 0.20:
            risk_factors.append("Moderate renovation cost")
            risk_points += 6
        
        # 3. Market trend risk
        trend = market_trend.get('trend', 'unknown')
        if trend == 'depreciating':
            risk_factors.append("Declining market - values may fall further")
            risk_points += 15
        elif trend == 'unknown':
            risk_factors.append("Insufficient market data")
            risk_points += 8
        
        volatility = market_trend.get('volatility', 0)
        if volatility > 15:
            risk_factors.append("High market volatility")
            risk_points += 10
        
        # 4. Valuation confidence risk
        if valuation_confidence == 'low':
            risk_factors.append("Low confidence in ARV estimate")
            risk_points += 12
        elif valuation_confidence == 'medium':
            risk_factors.append("Moderate confidence in ARV estimate")
            risk_points += 5
        
        # 5. Comp quality risk
        num_comps = comps_stats.get('count', 0)
        if num_comps < 3:
            risk_factors.append("Insufficient comparable sales")
            risk_points += 10
        
        comp_price_std = comps_stats.get('std_price', 0)
        comp_avg_price = comps_stats.get('avg_price', 0)
        if comp_avg_price > 0 and comp_price_std / comp_avg_price > 0.2:  # CV > 20%
            risk_factors.append("High variance in comparable prices")
            risk_points += 8
        
        # 6. Over-improvement risk
        if arv < purchase_price + renovation_cost:
            risk_factors.append("CRITICAL: Total investment exceeds ARV")
            risk_points += 30
        
        # Determine overall risk level
        if risk_points >= 40:
            risk_level = 'very_high'
        elif risk_points >= 25:
            risk_level = 'high'
        elif risk_points >= 15:
            risk_level = 'medium'
        else:
            risk_level = 'low'
        
        return {
            'risk_level': risk_level,
            'risk_points': risk_points,
            'risk_factors': risk_factors,
            'num_risk_factors': len(risk_factors)
        }
    
    def generate_recommendation(
        self,
        profitability_score: float,
        roi: float,
        net_profit: float,
        purchase_price: float,
        arv: float,
        risk_level: str,
        market_trend: Dict
    ) -> Dict:
        """
        Generate buy/negotiate/pass recommendation with reasoning
        """
        # Calculate maximum advisable purchase price
        # Target: 20% ROI minimum, with built-in buffer
        renovation_estimate = (arv - purchase_price) * 0.25  # Rough estimate
        holding_selling_costs = arv * 0.12  # 12% for holding + selling
        
        # Work backwards from desired ROI
        target_roi = 0.25  # 25% target
        max_total_investment = arv / (1 + target_roi)
        max_purchase_price = max_total_investment - renovation_estimate - holding_selling_costs
        
        # Ensure it's not negative or unrealistic
        max_purchase_price = max(max_purchase_price, arv * 0.50)
        
        # Generate recommendation
        if profitability_score >= self.excellent_score and roi >= 25 and net_profit >= 40000:
            recommendation = 'strong_buy'
            if purchase_price <= max_purchase_price * 0.90:
                message = f"STRONG BUY - Excellent investment opportunity. Purchase at asking price ${purchase_price:,.0f}"
            else:
                message = f"STRONG BUY - Purchase at or below ${max_purchase_price:,.0f} for optimal returns"
            
        elif profitability_score >= self.good_score and roi >= self.min_roi_buy and net_profit >= self.min_profit_buy:
            recommendation = 'buy'
            if purchase_price <= max_purchase_price:
                message = f"BUY - Good investment opportunity. Purchase at or below ${max_purchase_price:,.0f}"
            else:
                message = f"NEGOTIATE - Try to purchase at ${max_purchase_price:,.0f} or lower"
            
        elif profitability_score >= self.poor_score and roi >= 15:
            recommendation = 'negotiate'
            negotiation_price = max_purchase_price * 0.90
            message = f"NEGOTIATE - Only proceed if you can purchase at ${negotiation_price:,.0f} or below"
            
        else:
            recommendation = 'pass'
            reasons = []
            if roi < 15:
                reasons.append(f"ROI too low ({roi:.1f}%)")
            if net_profit < 20000:
                reasons.append(f"Profit too small (${net_profit:,.0f})")
            if risk_level in ['high', 'very_high']:
                reasons.append(f"Risk too high ({risk_level})")
            
            message = f"PASS - Not recommended. Issues: {', '.join(reasons)}"
        
        return {
            'recommendation': recommendation,
            'message': message,
            'max_purchase_price': max_purchase_price,
            'current_purchase_price': purchase_price,
            'price_reduction_needed': max(0, purchase_price - max_purchase_price),
            'confidence_level': self._get_confidence_level(profitability_score, risk_level)
        }
    
    def _get_confidence_level(self, score: float, risk: str) -> str:
        """Determine confidence in recommendation"""
        if score >= 80 and risk == 'low':
            return 'very_high'
        elif score >= 60 and risk in ['low', 'medium']:
            return 'high'
        elif score >= 40:
            return 'medium'
        else:
            return 'low'
    
    def generate_sensitivity_analysis(
        self,
        base_purchase_price: float,
        base_renovation_cost: float,
        arv: float,
        holding_costs: float,
        selling_costs: float
    ) -> List[Dict]:
        """
        Run sensitivity analysis on key variables
        """
        scenarios = []
        
        # Base case
        scenarios.append(self._calc_scenario(
            "Base Case",
            base_purchase_price,
            base_renovation_cost,
            arv,
            holding_costs,
            selling_costs
        ))
        
        # Best case: 10% lower costs, 5% higher ARV
        scenarios.append(self._calc_scenario(
            "Best Case",
            base_purchase_price * 0.90,
            base_renovation_cost * 0.90,
            arv * 1.05,
            holding_costs * 0.90,
            selling_costs
        ))
        
        # Worst case: 10% higher costs, 5% lower ARV
        scenarios.append(self._calc_scenario(
            "Worst Case",
            base_purchase_price * 1.10,
            base_renovation_cost * 1.10,
            arv * 0.95,
            holding_costs * 1.10,
            selling_costs
        ))
        
        # Renovation overrun: 25% over budget
        scenarios.append(self._calc_scenario(
            "Renovation Overrun",
            base_purchase_price,
            base_renovation_cost * 1.25,
            arv,
            holding_costs * 1.15,
            selling_costs
        ))
        
        # Market decline: ARV drops 10%
        scenarios.append(self._calc_scenario(
            "Market Decline",
            base_purchase_price,
            base_renovation_cost,
            arv * 0.90,
            holding_costs,
            selling_costs
        ))
        
        return scenarios
    
    def _calc_scenario(
        self, 
        name: str, 
        purchase: float, 
        reno: float, 
        arv: float, 
        holding: float, 
        selling: float
    ) -> Dict:
        """Calculate metrics for a scenario"""
        total_cost = purchase + reno + holding + selling
        profit = arv - total_cost
        roi = (profit / total_cost * 100) if total_cost > 0 else 0
        
        return {
            'scenario': name,
            'purchase_price': purchase,
            'renovation_cost': reno,
            'arv': arv,
            'total_investment': total_cost,
            'profit': profit,
            'roi': roi
        }