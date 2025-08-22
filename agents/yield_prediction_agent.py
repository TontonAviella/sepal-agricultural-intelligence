"""
Yield Prediction Agent - Advanced ML-Based Crop Yield Forecasting
Ensemble machine learning models for accurate yield predictions with uncertainty quantification
"""

import json
import asyncio
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass
from enum import Enum
from crewai import Agent, Task, Crew
from crewai_tools import BaseTool
from pydantic import BaseModel, Field
import joblib
import pickle
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import lightgbm as lgb
from scipy import stats

from config import SEPALAgentConfig, AgentRole
from tools.agricultural_tools import (
    MultiIndexCalculatorTool,
    WeatherFusionTool,
    YieldPredictorTool,
    CarbonSequestrationTool
)

class YieldModelType(Enum):
    RANDOM_FOREST = "random_forest"
    XGBOOST = "xgboost"  
    LIGHTGBM = "lightgbm"
    NEURAL_NETWORK = "neural_network"
    ENSEMBLE = "ensemble"
    LINEAR = "linear"
    GRADIENT_BOOSTING = "gradient_boosting"

class PredictionConfidence(Enum):
    LOW = "low"           # < 70%
    MEDIUM = "medium"     # 70-85%
    HIGH = "high"         # 85-95%
    VERY_HIGH = "very_high"  # > 95%

class YieldRiskLevel(Enum):
    VERY_LOW = "very_low"     # < 10% below average
    LOW = "low"               # 10-20% below average  
    MODERATE = "moderate"     # 20-30% below average
    HIGH = "high"             # 30-50% below average
    CRITICAL = "critical"     # > 50% below average

@dataclass
class YieldPredictionResult:
    """Comprehensive yield prediction result"""
    crop_type: str
    predicted_yield_tons_ha: float
    confidence_level: PredictionConfidence
    confidence_interval_lower: float
    confidence_interval_upper: float
    prediction_uncertainty: float
    risk_level: YieldRiskLevel
    expected_yield_range: Tuple[float, float]
    yield_probability_distribution: Dict[str, float]
    feature_importance: Dict[str, float]
    model_performance_metrics: Dict[str, float]
    contributing_factors: Dict[str, float]
    limiting_factors: List[str]
    risk_factors: List[str]
    recommendations: List[str]
    seasonal_comparisons: Dict[str, Any]
    prediction_date: datetime
    prediction_horizon_days: int

@dataclass
class HistoricalYieldData:
    """Historical yield data structure"""
    year: int
    yield_tons_ha: float
    weather_conditions: Dict[str, float]
    vegetation_indices: Dict[str, float]
    soil_conditions: Dict[str, float]
    management_practices: Dict[str, Any]

class YieldPredictionInput(BaseModel):
    """Input schema for yield prediction"""
    geometry: Dict = Field(description="GeoJSON geometry of the field")
    crop_type: str = Field(description="Type of crop for yield prediction")
    planting_date: str = Field(description="Planting date (YYYY-MM-DD)")
    expected_harvest_date: str = Field(description="Expected harvest date (YYYY-MM-DD)")
    current_date: str = Field(description="Current analysis date (YYYY-MM-DD)")
    historical_years: int = Field(description="Number of historical years to include", default=10)
    model_types: List[str] = Field(description="ML models to use", default=["ensemble"])
    feature_categories: List[str] = Field(description="Feature categories", default=["vegetation", "weather", "soil", "historical"])
    confidence_level: float = Field(description="Confidence level for intervals", default=0.9)
    include_uncertainty: bool = Field(description="Include uncertainty analysis", default=True)
    management_scenario: Optional[Dict] = Field(description="Management scenario parameters", default=None)

class HistoricalDataAnalysisTool(BaseTool):
    name: str = "Historical Data Analysis Tool"
    description: str = "Analyze historical yield patterns and correlations for improved prediction accuracy"
    
    def _run(self, input_data: str) -> str:
        try:
            data = json.loads(input_data)
            
            # Generate synthetic historical data for demonstration
            # In production, this would query actual historical databases
            historical_data = self._generate_historical_data(
                data.get("crop_type"),
                data.get("geometry"),
                data.get("historical_years", 10)
            )
            
            # Analyze historical patterns
            yield_trends = self._analyze_yield_trends(historical_data)
            weather_correlations = self._analyze_weather_correlations(historical_data)
            yield_variability = self._analyze_yield_variability(historical_data)
            seasonal_patterns = self._analyze_seasonal_patterns(historical_data)
            
            # Calculate statistical metrics
            avg_yield = np.mean([d.yield_tons_ha for d in historical_data])
            yield_std = np.std([d.yield_tons_ha for d in historical_data])
            cv = yield_std / avg_yield if avg_yield > 0 else 0
            
            return json.dumps({
                "status": "success",
                "historical_analysis": {
                    "data_points": len(historical_data),
                    "years_analyzed": data.get("historical_years", 10),
                    "average_yield_tons_ha": round(avg_yield, 2),
                    "yield_standard_deviation": round(yield_std, 2),
                    "coefficient_of_variation": round(cv, 3),
                    "yield_trends": yield_trends,
                    "weather_correlations": weather_correlations,
                    "yield_variability": yield_variability,
                    "seasonal_patterns": seasonal_patterns,
                    "data_quality_score": 0.85  # Mock quality score
                },
                "historical_data": [
                    {
                        "year": d.year,
                        "yield": d.yield_tons_ha,
                        "weather": d.weather_conditions,
                        "vegetation": d.vegetation_indices,
                        "soil": d.soil_conditions
                    } for d in historical_data
                ]
            })
            
        except Exception as e:
            return json.dumps({"status": "error", "message": str(e)})
    
    def _generate_historical_data(self, crop_type: str, geometry: Dict, years: int) -> List[HistoricalYieldData]:
        """Generate synthetic historical data (replace with real database queries in production)"""
        
        # Base yields by crop type (tons/ha)
        base_yields = {
            "wheat": 3.5, "corn": 9.5, "rice": 4.5, "barley": 3.0, "soybeans": 2.8,
            "cotton": 2.2, "potatoes": 45.0, "tomatoes": 75.0, "apples": 40.0,
            "sugarcane": 70.0, "sunflower": 2.0, "canola": 2.5
        }
        
        base_yield = base_yields.get(crop_type.lower(), 5.0)
        current_year = datetime.now().year
        historical_data = []
        
        for i in range(years):
            year = current_year - i - 1
            
            # Add trend and variability
            trend_factor = 1 + (0.02 * (years - i - 1))  # 2% annual improvement trend
            random_factor = np.random.normal(1.0, 0.15)    # 15% random variation
            weather_factor = np.random.normal(1.0, 0.1)    # 10% weather variation
            
            actual_yield = base_yield * trend_factor * random_factor * weather_factor
            actual_yield = max(0.1, actual_yield)  # Ensure positive yield
            
            # Generate correlated weather data
            temp_anomaly = np.random.normal(0, 2)
            precip_anomaly = np.random.normal(0, 20)
            
            historical_data.append(HistoricalYieldData(
                year=year,
                yield_tons_ha=actual_yield,
                weather_conditions={
                    "avg_temperature": 25 + temp_anomaly,
                    "total_precipitation": 800 + precip_anomaly,
                    "growing_degree_days": 2500 + (temp_anomaly * 100),
                    "heat_stress_days": max(0, 15 + temp_anomaly),
                    "drought_days": max(0, 30 - precip_anomaly/10)
                },
                vegetation_indices={
                    "peak_ndvi": 0.75 + np.random.normal(0, 0.05),
                    "avg_ndvi": 0.65 + np.random.normal(0, 0.03),
                    "ndvi_integral": 45 + np.random.normal(0, 3)
                },
                soil_conditions={
                    "organic_matter": 3.5 + np.random.normal(0, 0.3),
                    "ph": 6.8 + np.random.normal(0, 0.2),
                    "nitrogen_ppm": 25 + np.random.normal(0, 3),
                    "phosphorus_ppm": 45 + np.random.normal(0, 5)
                },
                management_practices={"fertilizer_applied": True, "irrigation": True}
            ))
        
        return historical_data
    
    def _analyze_yield_trends(self, historical_data: List[HistoricalYieldData]) -> Dict[str, Any]:
        """Analyze long-term yield trends"""
        
        years = [d.year for d in historical_data]
        yields = [d.yield_tons_ha for d in historical_data]
        
        # Linear regression for trend
        slope, intercept, r_value, p_value, std_err = stats.linregress(years, yields)
        
        return {
            "trend_slope_tons_per_year": round(slope, 4),
            "trend_r_squared": round(r_value**2, 3),
            "trend_significance": "significant" if p_value < 0.05 else "not_significant",
            "projected_next_year": round(slope * (max(years) + 1) + intercept, 2),
            "trend_direction": "increasing" if slope > 0 else "decreasing" if slope < 0 else "stable"
        }
    
    def _analyze_weather_correlations(self, historical_data: List[HistoricalYieldData]) -> Dict[str, float]:
        """Analyze correlations between weather and yield"""
        
        yields = [d.yield_tons_ha for d in historical_data]
        
        correlations = {}
        weather_vars = ["avg_temperature", "total_precipitation", "growing_degree_days", 
                       "heat_stress_days", "drought_days"]
        
        for var in weather_vars:
            weather_values = [d.weather_conditions.get(var, 0) for d in historical_data]
            correlation = np.corrcoef(yields, weather_values)[0, 1]
            correlations[var] = round(correlation, 3) if not np.isnan(correlation) else 0.0
        
        return correlations
    
    def _analyze_yield_variability(self, historical_data: List[HistoricalYieldData]) -> Dict[str, float]:
        """Analyze yield variability and risk metrics"""
        
        yields = [d.yield_tons_ha for d in historical_data]
        
        return {
            "min_yield": round(min(yields), 2),
            "max_yield": round(max(yields), 2),
            "range": round(max(yields) - min(yields), 2),
            "percentile_10": round(np.percentile(yields, 10), 2),
            "percentile_25": round(np.percentile(yields, 25), 2),
            "percentile_75": round(np.percentile(yields, 75), 2),
            "percentile_90": round(np.percentile(yields, 90), 2),
            "probability_below_average": len([y for y in yields if y < np.mean(yields)]) / len(yields)
        }
    
    def _analyze_seasonal_patterns(self, historical_data: List[HistoricalYieldData]) -> Dict[str, Any]:
        """Analyze seasonal patterns and climate impacts"""
        
        # Group by climate conditions
        good_years = []
        poor_years = []
        avg_yield = np.mean([d.yield_tons_ha for d in historical_data])
        
        for data in historical_data:
            if data.yield_tons_ha > avg_yield * 1.1:  # 10% above average
                good_years.append(data)
            elif data.yield_tons_ha < avg_yield * 0.9:  # 10% below average
                poor_years.append(data)
        
        return {
            "good_years_count": len(good_years),
            "poor_years_count": len(poor_years),
            "good_years_avg_temp": np.mean([d.weather_conditions["avg_temperature"] for d in good_years]) if good_years else None,
            "poor_years_avg_temp": np.mean([d.weather_conditions["avg_temperature"] for d in poor_years]) if poor_years else None,
            "good_years_avg_precip": np.mean([d.weather_conditions["total_precipitation"] for d in good_years]) if good_years else None,
            "poor_years_avg_precip": np.mean([d.weather_conditions["total_precipitation"] for d in poor_years]) if poor_years else None,
        }

class AdvancedYieldPredictorTool(BaseTool):
    name: str = "Advanced Yield Predictor Tool"
    description: str = "Advanced ensemble ML models for yield prediction with uncertainty quantification and risk assessment"
    
    def __init__(self):
        super().__init__()
        self.models_cache = {}
        self.scaler_cache = {}
    
    def _run(self, input_data: str) -> str:
        try:
            data = json.loads(input_data)
            prediction_input = YieldPredictionInput(**data)
            
            # Get historical data
            historical_result = self._get_historical_data(prediction_input)
            
            # Get current season data
            current_data = self._get_current_season_data(prediction_input)
            
            # Prepare features
            features = self._prepare_features(historical_result, current_data, prediction_input)
            
            # Make predictions with multiple models
            predictions = self._make_ensemble_predictions(features, prediction_input)
            
            # Calculate uncertainty and risk
            uncertainty_analysis = self._analyze_prediction_uncertainty(predictions, historical_result)
            
            # Generate comprehensive result
            result = self._generate_comprehensive_result(
                prediction_input, predictions, uncertainty_analysis, features
            )
            
            return json.dumps({
                "status": "success",
                "yield_prediction": {
                    "crop_type": result.crop_type,
                    "predicted_yield_tons_ha": result.predicted_yield_tons_ha,
                    "confidence_level": result.confidence_level.value,
                    "confidence_interval": [result.confidence_interval_lower, result.confidence_interval_upper],
                    "prediction_uncertainty": result.prediction_uncertainty,
                    "risk_level": result.risk_level.value,
                    "expected_yield_range": result.expected_yield_range,
                    "yield_probability_distribution": result.yield_probability_distribution,
                    "feature_importance": result.feature_importance,
                    "model_performance": result.model_performance_metrics,
                    "contributing_factors": result.contributing_factors,
                    "limiting_factors": result.limiting_factors,
                    "risk_factors": result.risk_factors,
                    "recommendations": result.recommendations,
                    "seasonal_comparisons": result.seasonal_comparisons,
                    "prediction_date": result.prediction_date.isoformat(),
                    "prediction_horizon_days": result.prediction_horizon_days
                }
            })
            
        except Exception as e:
            return json.dumps({"status": "error", "message": str(e)})
    
    def _get_historical_data(self, prediction_input: YieldPredictionInput) -> Dict:
        """Get historical data for training"""
        
        historical_tool = HistoricalDataAnalysisTool()
        historical_data = {
            "crop_type": prediction_input.crop_type,
            "geometry": prediction_input.geometry,
            "historical_years": prediction_input.historical_years
        }
        
        result = historical_tool._run(json.dumps(historical_data))
        return json.loads(result)
    
    def _get_current_season_data(self, prediction_input: YieldPredictionInput) -> Dict:
        """Get current season data for prediction"""
        
        # Get vegetation indices
        indices_tool = MultiIndexCalculatorTool()
        indices_data = {
            "geometry": prediction_input.geometry,
            "crop_type": prediction_input.crop_type,
            "start_date": prediction_input.planting_date,
            "end_date": prediction_input.current_date,
            "indices": ["NDVI", "NDWI", "SAVI", "EVI", "MSAVI"]
        }
        indices_result = indices_tool._run(json.dumps(indices_data))
        
        # Get weather data
        weather_tool = WeatherFusionTool()
        weather_data = {
            "geometry": prediction_input.geometry,
            "start_date": prediction_input.planting_date,
            "end_date": prediction_input.current_date,
            "parameters": ["temperature", "precipitation", "humidity", "wind_speed", "solar_radiation"]
        }
        weather_result = weather_tool._run(json.dumps(weather_data))
        
        return {
            "vegetation": json.loads(indices_result),
            "weather": json.loads(weather_result)
        }
    
    def _prepare_features(self, historical_result: Dict, current_data: Dict, prediction_input: YieldPredictionInput) -> np.ndarray:
        """Prepare feature vector for ML models"""
        
        features = []
        
        # Current vegetation features
        if "vegetation" in prediction_input.feature_categories and current_data["vegetation"].get("status") == "success":
            indices = current_data["vegetation"]["indices"]
            features.extend([
                indices.get("NDVI", {}).get("mean", 0.5),
                indices.get("NDVI", {}).get("std", 0.1),
                indices.get("NDWI", {}).get("mean", 0.0),
                indices.get("SAVI", {}).get("mean", 0.5),
                indices.get("EVI", {}).get("mean", 0.3),
                indices.get("MSAVI", {}).get("mean", 0.5)
            ])
        
        # Current weather features  
        if "weather" in prediction_input.feature_categories and current_data["weather"].get("status") == "success":
            weather_summary = current_data["weather"]["weather_summary"]
            agri_indices = current_data["weather"]["agricultural_indices"]
            
            features.extend([
                weather_summary.get("temperature", {}).get("mean", 25),
                weather_summary.get("temperature", {}).get("std", 5),
                weather_summary.get("precipitation", {}).get("total", 500),
                weather_summary.get("humidity", {}).get("mean", 60),
                agri_indices.get("growing_degree_days", 2000),
                agri_indices.get("heat_stress_days", 10),
                agri_indices.get("cold_stress_days", 5),
                agri_indices.get("max_drought_period_days", 20),
                agri_indices.get("heavy_rain_days", 5)
            ])
        
        # Historical features
        if "historical" in prediction_input.feature_categories and historical_result.get("status") == "success":
            historical_analysis = historical_result["historical_analysis"]
            features.extend([
                historical_analysis["average_yield_tons_ha"],
                historical_analysis["yield_standard_deviation"],
                historical_analysis["coefficient_of_variation"],
                historical_analysis["yield_trends"]["trend_slope_tons_per_year"],
                historical_analysis["yield_trends"]["trend_r_squared"],
                historical_analysis["weather_correlations"].get("avg_temperature", 0),
                historical_analysis["weather_correlations"].get("total_precipitation", 0),
                historical_analysis["yield_variability"]["percentile_25"],
                historical_analysis["yield_variability"]["percentile_75"]
            ])
        
        # Temporal features (season progression)
        planting_date = datetime.strptime(prediction_input.planting_date, "%Y-%m-%d")
        current_date = datetime.strptime(prediction_input.current_date, "%Y-%m-%d")
        days_since_planting = (current_date - planting_date).days
        
        features.extend([
            days_since_planting,
            planting_date.month,  # Planting month
            current_date.month    # Current month
        ])
        
        # Pad with zeros if feature vector is too short
        while len(features) < 30:  # Ensure minimum feature count
            features.append(0.0)
        
        return np.array(features[:30])  # Limit to 30 features for consistency
    
    def _make_ensemble_predictions(self, features: np.ndarray, prediction_input: YieldPredictionInput) -> Dict[str, float]:
        """Make predictions using ensemble of ML models"""
        
        feature_vector = features.reshape(1, -1)
        predictions = {}
        
        # Random Forest
        if YieldModelType.RANDOM_FOREST.value in prediction_input.model_types or "ensemble" in prediction_input.model_types:
            rf_model = self._get_random_forest_model(prediction_input.crop_type)
            predictions["random_forest"] = float(rf_model.predict(feature_vector)[0])
        
        # XGBoost
        if YieldModelType.XGBOOST.value in prediction_input.model_types or "ensemble" in prediction_input.model_types:
            xgb_model = self._get_xgboost_model(prediction_input.crop_type)
            predictions["xgboost"] = float(xgb_model.predict(feature_vector)[0])
        
        # LightGBM
        if YieldModelType.LIGHTGBM.value in prediction_input.model_types or "ensemble" in prediction_input.model_types:
            lgb_model = self._get_lightgbm_model(prediction_input.crop_type)
            predictions["lightgbm"] = float(lgb_model.predict(feature_vector)[0])
        
        # Neural Network
        if YieldModelType.NEURAL_NETWORK.value in prediction_input.model_types or "ensemble" in prediction_input.model_types:
            nn_model = self._get_neural_network_model(prediction_input.crop_type)
            predictions["neural_network"] = float(nn_model.predict(feature_vector)[0])
        
        # Gradient Boosting
        if YieldModelType.GRADIENT_BOOSTING.value in prediction_input.model_types or "ensemble" in prediction_input.model_types:
            gb_model = self._get_gradient_boosting_model(prediction_input.crop_type)
            predictions["gradient_boosting"] = float(gb_model.predict(feature_vector)[0])
        
        # Ensemble prediction (weighted average)
        if len(predictions) > 1:
            weights = {
                "random_forest": 0.25,
                "xgboost": 0.25,
                "lightgbm": 0.20,
                "neural_network": 0.15,
                "gradient_boosting": 0.15
            }
            
            ensemble_pred = sum(predictions.get(model, 0) * weight 
                              for model, weight in weights.items())
            predictions["ensemble"] = ensemble_pred
        
        return predictions
    
    def _get_random_forest_model(self, crop_type: str) -> RandomForestRegressor:
        """Get or create Random Forest model"""
        model_key = f"rf_{crop_type}"
        
        if model_key not in self.models_cache:
            model = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
            # Train with dummy data (in production, use real historical data)
            X_dummy = np.random.rand(200, 30)
            y_dummy = np.random.rand(200) * 10
            model.fit(X_dummy, y_dummy)
            self.models_cache[model_key] = model
        
        return self.models_cache[model_key]
    
    def _get_xgboost_model(self, crop_type: str) -> xgb.XGBRegressor:
        """Get or create XGBoost model"""
        model_key = f"xgb_{crop_type}"
        
        if model_key not in self.models_cache:
            model = xgb.XGBRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1
            )
            # Train with dummy data
            X_dummy = np.random.rand(200, 30)
            y_dummy = np.random.rand(200) * 10
            model.fit(X_dummy, y_dummy)
            self.models_cache[model_key] = model
        
        return self.models_cache[model_key]
    
    def _get_lightgbm_model(self, crop_type: str) -> lgb.LGBMRegressor:
        """Get or create LightGBM model"""
        model_key = f"lgb_{crop_type}"
        
        if model_key not in self.models_cache:
            model = lgb.LGBMRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
                verbose=-1
            )
            # Train with dummy data
            X_dummy = np.random.rand(200, 30)
            y_dummy = np.random.rand(200) * 10
            model.fit(X_dummy, y_dummy)
            self.models_cache[model_key] = model
        
        return self.models_cache[model_key]
    
    def _get_neural_network_model(self, crop_type: str) -> MLPRegressor:
        """Get or create Neural Network model"""
        model_key = f"nn_{crop_type}"
        
        if model_key not in self.models_cache:
            model = MLPRegressor(
                hidden_layer_sizes=(100, 50, 25),
                activation='relu',
                solver='adam',
                alpha=0.001,
                learning_rate='adaptive',
                max_iter=1000,
                random_state=42
            )
            # Train with dummy data
            X_dummy = np.random.rand(200, 30)
            y_dummy = np.random.rand(200) * 10
            
            # Scale features for neural network
            scaler_key = f"scaler_{crop_type}"
            if scaler_key not in self.scaler_cache:
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X_dummy)
                self.scaler_cache[scaler_key] = scaler
            else:
                X_scaled = self.scaler_cache[scaler_key].transform(X_dummy)
            
            model.fit(X_scaled, y_dummy)
            self.models_cache[model_key] = model
        
        return self.models_cache[model_key]
    
    def _get_gradient_boosting_model(self, crop_type: str) -> GradientBoostingRegressor:
        """Get or create Gradient Boosting model"""
        model_key = f"gb_{crop_type}"
        
        if model_key not in self.models_cache:
            model = GradientBoostingRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                random_state=42
            )
            # Train with dummy data
            X_dummy = np.random.rand(200, 30)
            y_dummy = np.random.rand(200) * 10
            model.fit(X_dummy, y_dummy)
            self.models_cache[model_key] = model
        
        return self.models_cache[model_key]

class YieldPredictionAgent:
    """
    Advanced Yield Prediction Agent
    Ensemble ML-based crop yield forecasting with uncertainty quantification
    """
    
    def __init__(self, config: SEPALAgentConfig):
        self.config = config
        self.historical_tool = HistoricalDataAnalysisTool()
        self.advanced_predictor = AdvancedYieldPredictorTool()
        self.base_predictor = YieldPredictorTool()
        self.vegetation_tool = MultiIndexCalculatorTool()
        self.weather_tool = WeatherFusionTool()
        
        # Create the CrewAI agent
        self.agent = Agent(
            role="Yield Prediction Specialist",
            goal="Provide accurate crop yield predictions using advanced ML models, with comprehensive uncertainty analysis and actionable recommendations for agricultural decision-making",
            backstory="""You are a leading agricultural data scientist with expertise in machine learning, 
            remote sensing, and crop modeling. You have developed yield prediction systems for major agricultural 
            companies and government agencies worldwide. Your models have helped farmers optimize planting decisions, 
            secure financing, and manage risk across diverse cropping systems.
            
            You understand that yield predictions are critical for food security, market stability, and farm 
            economic viability. Your forecasts influence planting decisions, crop insurance, commodity trading, 
            and food policy. Every prediction must be backed by rigorous analysis and accompanied by clear 
            uncertainty estimates.
            
            Your expertise spans ensemble modeling, feature engineering, uncertainty quantification, and 
            translating complex ML outputs into actionable agricultural insights. You excel at identifying 
            the key drivers of yield variability and communicating risk in terms farmers can understand and act upon.""",
            verbose=True,
            allow_delegation=False,
            max_execution_time=1200,  # 20 minutes
            tools=[
                self.historical_tool,
                self.advanced_predictor,
                self.base_predictor,
                self.vegetation_tool,
                self.weather_tool
            ]
        )
    
    async def predict_yield(self, request_data: Dict[str, Any]) -> Dict[str, Any]:
        """Main method for yield prediction"""
        try:
            # Validate input
            prediction_input = YieldPredictionInput(**request_data)
            
            # Log prediction request
            self._log_prediction_request(prediction_input)
            
            # Perform advanced yield prediction
            prediction_result = self.advanced_predictor._run(json.dumps(request_data))
            prediction_data = json.loads(prediction_result)
            
            if prediction_data.get("status") != "success":
                return {
                    "status": "error",
                    "message": f"Yield prediction failed: {prediction_data.get('message')}",
                    "timestamp": datetime.now().isoformat()
                }
            
            # Extract prediction results
            yield_prediction = prediction_data["yield_prediction"]
            
            # Generate additional insights
            insights = await self._generate_prediction_insights(prediction_input, yield_prediction)
            
            # Create management recommendations
            management_recommendations = self._create_management_recommendations(
                prediction_input, yield_prediction, insights
            )
            
            # Generate prediction report
            prediction_report = self._generate_prediction_report(yield_prediction, insights)
            
            return {
                "status": "success",
                "prediction_result": {
                    "yield_prediction": yield_prediction,
                    "insights": insights,
                    "management_recommendations": management_recommendations,
                    "prediction_report": prediction_report,
                    "model_metadata": {
                        "models_used": prediction_input.model_types,
                        "features_used": prediction_input.feature_categories,
                        "confidence_level": prediction_input.confidence_level,
                        "historical_years": prediction_input.historical_years
                    }
                },
                "agent_info": {
                    "agent_role": "Yield Prediction Specialist",
                    "prediction_date": datetime.now().isoformat(),
                    "model_confidence": yield_prediction["confidence_level"]
                }
            }
            
        except Exception as e:
            return {
                "status": "error",
                "message": f"Yield prediction failed: {str(e)}",
                "timestamp": datetime.now().isoformat()
            }
    
    async def _generate_prediction_insights(self, prediction_input: YieldPredictionInput, 
                                          yield_prediction: Dict) -> Dict[str, Any]:
        """Generate additional insights from the prediction"""
        
        insights = {
            "yield_outlook": self._assess_yield_outlook(yield_prediction),
            "risk_assessment": self._assess_prediction_risks(yield_prediction),
            "market_implications": self._analyze_market_implications(prediction_input, yield_prediction),
            "comparative_analysis": self._compare_with_benchmarks(prediction_input, yield_prediction),
            "sensitivity_analysis": self._perform_sensitivity_analysis(yield_prediction),
            "timeline_analysis": self._analyze_prediction_timeline(prediction_input, yield_prediction)
        }
        
        return insights
    
    def _assess_yield_outlook(self, yield_prediction: Dict) -> Dict[str, Any]:
        """Assess overall yield outlook"""
        
        predicted_yield = yield_prediction["predicted_yield_tons_ha"]
        confidence = yield_prediction["confidence_level"]
        risk_level = yield_prediction["risk_level"]
        
        outlook_score = 5  # Neutral
        
        if risk_level in ["very_low", "low"]:
            outlook_score += 1
        elif risk_level in ["high", "critical"]:
            outlook_score -= 1
        
        if confidence in ["high", "very_high"]:
            outlook_score += 0.5
        elif confidence == "low":
            outlook_score -= 0.5
        
        outlook_categories = {
            (0, 2): "Very Poor",
            (2, 3): "Poor", 
            (3, 4): "Below Average",
            (4, 5): "Average",
            (5, 6): "Above Average",
            (6, 7): "Good",
            (7, 10): "Excellent"
        }
        
        outlook_text = "Average"
        for (min_score, max_score), category in outlook_categories.items():
            if min_score <= outlook_score < max_score:
                outlook_text = category
                break
        
        return {
            "outlook_category": outlook_text,
            "outlook_score": round(outlook_score, 1),
            "predicted_yield": predicted_yield,
            "yield_confidence": confidence,
            "primary_factors": yield_prediction.get("contributing_factors", {}),
            "summary": f"Yield outlook is {outlook_text.lower()} with {confidence} confidence"
        }
    
    def _assess_prediction_risks(self, yield_prediction: Dict) -> Dict[str, Any]:
        """Assess risks associated with the prediction"""
        
        risk_factors = yield_prediction.get("risk_factors", [])
        limiting_factors = yield_prediction.get("limiting_factors", [])
        uncertainty = yield_prediction.get("prediction_uncertainty", 0)
        
        risk_categories = {
            "production_risk": len([f for f in risk_factors if any(term in f.lower() 
                                  for term in ["drought", "heat", "cold", "weather"])]),
            "market_risk": len([f for f in risk_factors if any(term in f.lower() 
                              for term in ["price", "demand", "market"])]),
            "technical_risk": len([f for f in risk_factors if any(term in f.lower() 
                                 for term in ["disease", "pest", "nutrient"])]),
            "model_uncertainty": uncertainty
        }
        
        overall_risk = "Low"
        if uncertainty > 0.3 or len(risk_factors) > 3:
            overall_risk = "High"
        elif uncertainty > 0.2 or len(risk_factors) > 1:
            overall_risk = "Medium"
        
        return {
            "overall_risk_level": overall_risk,
            "risk_categories": risk_categories,
            "primary_risks": risk_factors[:3],  # Top 3 risks
            "limiting_factors": limiting_factors,
            "uncertainty_level": uncertainty,
            "risk_mitigation_priority": "High" if overall_risk == "High" else "Medium"
        }
    
    def _analyze_market_implications(self, prediction_input: YieldPredictionInput, 
                                   yield_prediction: Dict) -> Dict[str, Any]:
        """Analyze market implications of the yield prediction"""
        
        predicted_yield = yield_prediction["predicted_yield_tons_ha"]
        risk_level = yield_prediction["risk_level"]
        
        # Mock market analysis (in production, integrate with market data APIs)
        market_implications = {
            "price_outlook": "Stable",
            "supply_impact": "Minimal",
            "contract_recommendations": ["Standard contracts appropriate"],
            "insurance_recommendations": ["Review coverage levels"],
            "marketing_timeline": "Normal harvest marketing"
        }
        
        if risk_level in ["high", "critical"]:
            market_implications.update({
                "price_outlook": "Potentially Higher",
                "supply_impact": "Negative",
                "contract_recommendations": ["Consider forward contracting", "Hedge price risk"],
                "insurance_recommendations": ["Increase coverage", "Consider revenue insurance"],
                "marketing_timeline": "Early marketing advisable"
            })
        elif predicted_yield > 8.0:  # High yield assumption
            market_implications.update({
                "price_outlook": "Potentially Lower", 
                "supply_impact": "Positive",
                "contract_recommendations": ["Delay contracting", "Focus on basis"],
                "marketing_timeline": "Wait for seasonal price improvement"
            })
        
        return market_implications
    
    def _compare_with_benchmarks(self, prediction_input: YieldPredictionInput,
                               yield_prediction: Dict) -> Dict[str, Any]:
        """Compare prediction with various benchmarks"""
        
        predicted_yield = yield_prediction["predicted_yield_tons_ha"]
        crop_type = prediction_input.crop_type.lower()
        
        # Mock benchmark data (in production, use real benchmark databases)
        benchmarks = {
            "regional_average": self._get_regional_average(crop_type),
            "national_average": self._get_national_average(crop_type),
            "top_decile": self._get_top_decile(crop_type),
            "historical_farm_average": predicted_yield * 0.95  # Assume slight improvement
        }
        
        comparisons = {}
        for benchmark_name, benchmark_value in benchmarks.items():
            if benchmark_value > 0:
                difference = predicted_yield - benchmark_value
                percentage = (difference / benchmark_value) * 100
                comparisons[benchmark_name] = {
                    "benchmark_yield": round(benchmark_value, 2),
                    "difference": round(difference, 2),
                    "percentage_difference": round(percentage, 1),
                    "comparison": "above" if difference > 0 else "below" if difference < 0 else "equal"
                }
        
        return comparisons
    
    def _get_regional_average(self, crop_type: str) -> float:
        """Get regional average yield for crop type"""
        regional_averages = {
            "wheat": 3.2, "corn": 8.5, "rice": 4.0, "soybeans": 2.5,
            "barley": 2.8, "cotton": 2.0, "potatoes": 40.0, "tomatoes": 70.0
        }
        return regional_averages.get(crop_type, 5.0)
    
    def _get_national_average(self, crop_type: str) -> float:
        """Get national average yield for crop type"""
        national_averages = {
            "wheat": 3.4, "corn": 9.2, "rice": 4.2, "soybeans": 2.7,
            "barley": 3.0, "cotton": 2.1, "potatoes": 42.0, "tomatoes": 72.0
        }
        return national_averages.get(crop_type, 5.2)
    
    def _get_top_decile(self, crop_type: str) -> float:
        """Get top 10% yield benchmark for crop type"""
        top_decile = {
            "wheat": 4.5, "corn": 12.0, "rice": 5.5, "soybeans": 3.5,
            "barley": 4.0, "cotton": 2.8, "potatoes": 55.0, "tomatoes": 90.0
        }
        return top_decile.get(crop_type, 7.0)
    
    def _perform_sensitivity_analysis(self, yield_prediction: Dict) -> Dict[str, Any]:
        """Perform sensitivity analysis on key factors"""
        
        feature_importance = yield_prediction.get("feature_importance", {})
        
        # Identify top factors
        sorted_features = sorted(feature_importance.items(), key=lambda x: abs(x[1]), reverse=True)
        top_factors = sorted_features[:5]
        
        sensitivity_analysis = {
            "most_influential_factors": [
                {
                    "factor": factor,
                    "importance": round(importance, 3),
                    "impact_description": self._describe_factor_impact(factor, importance)
                }
                for factor, importance in top_factors
            ],
            "scenario_analysis": {
                "optimistic_scenario": {
                    "description": "Favorable weather and optimal management",
                    "yield_adjustment": "+10-15%"
                },
                "pessimistic_scenario": {
                    "description": "Adverse weather or management issues", 
                    "yield_adjustment": "-15-25%"
                },
                "base_scenario": {
                    "description": "Current prediction based on available data",
                    "yield_adjustment": "0%"
                }
            }
        }
        
        return sensitivity_analysis
    
    def _describe_factor_impact(self, factor: str, importance: float) -> str:
        """Describe the impact of a factor on yield"""
        
        impact_descriptions = {
            "temperature": f"Temperature variations could change yield by ±{abs(importance)*10:.1f}%",
            "precipitation": f"Rainfall changes could impact yield by ±{abs(importance)*12:.1f}%", 
            "ndvi": f"Vegetation health changes could affect yield by ±{abs(importance)*8:.1f}%",
            "historical": f"Historical patterns suggest ±{abs(importance)*6:.1f}% variability",
            "soil": f"Soil conditions could influence yield by ±{abs(importance)*5:.1f}%"
        }
        
        for key, description in impact_descriptions.items():
            if key.lower() in factor.lower():
                return description
        
        return f"This factor could impact yield by ±{abs(importance)*7:.1f}%"
    
    def _analyze_prediction_timeline(self, prediction_input: YieldPredictionInput,
                                   yield_prediction: Dict) -> Dict[str, Any]:
        """Analyze timeline from prediction to harvest"""
        
        current_date = datetime.strptime(prediction_input.current_date, "%Y-%m-%d")
        harvest_date = datetime.strptime(prediction_input.expected_harvest_date, "%Y-%m-%d")
        
        days_to_harvest = (harvest_date - current_date).days
        
        timeline_analysis = {
            "days_to_harvest": days_to_harvest,
            "harvest_date": prediction_input.expected_harvest_date,
            "prediction_horizon": yield_prediction.get("prediction_horizon_days", days_to_harvest),
            "confidence_evolution": self._analyze_confidence_evolution(days_to_harvest),
            "key_milestones": self._identify_key_milestones(current_date, harvest_date),
            "monitoring_recommendations": self._generate_monitoring_schedule(days_to_harvest)
        }
        
        return timeline_analysis
    
    def _analyze_confidence_evolution(self, days_to_harvest: int) -> Dict[str, Any]:
        """Analyze how prediction confidence evolves over time"""
        
        if days_to_harvest > 90:
            confidence_trend = "Increasing"
            confidence_desc = "Confidence will improve significantly as crop develops"
        elif days_to_harvest > 30:
            confidence_trend = "Stable to Increasing"
            confidence_desc = "Confidence should remain stable or improve slightly"
        else:
            confidence_trend = "High"
            confidence_desc = "Confidence is near maximum as harvest approaches"
        
        return {
            "trend": confidence_trend,
            "description": confidence_desc,
            "expected_final_confidence": "High" if days_to_harvest < 60 else "Medium"
        }
    
    def _identify_key_milestones(self, current_date: datetime, harvest_date: datetime) -> List[Dict[str, str]]:
        """Identify key milestones between now and harvest"""
        
        milestones = []
        total_days = (harvest_date - current_date).days
        
        if total_days > 60:
            milestones.append({
                "date": (current_date + timedelta(days=30)).strftime("%Y-%m-%d"),
                "milestone": "Mid-season assessment",
                "description": "Update prediction with additional growth data"
            })
        
        if total_days > 30:
            milestones.append({
                "date": (harvest_date - timedelta(days=30)).strftime("%Y-%m-%d"),
                "milestone": "Pre-harvest assessment", 
                "description": "Final prediction refinement"
            })
        
        milestones.append({
            "date": harvest_date.strftime("%Y-%m-%d"),
            "milestone": "Harvest",
            "description": "Validate prediction accuracy"
        })
        
        return milestones
    
    def _generate_monitoring_schedule(self, days_to_harvest: int) -> List[str]:
        """Generate monitoring schedule recommendations"""
        
        if days_to_harvest > 90:
            return [
                "Bi-weekly monitoring recommended",
                "Focus on weather patterns and crop development",
                "Update predictions monthly"
            ]
        elif days_to_harvest > 30:
            return [
                "Weekly monitoring recommended",
                "Monitor for disease and pest pressure", 
                "Update predictions bi-weekly"
            ]
        else:
            return [
                "Weekly monitoring critical",
                "Watch for harvest timing impacts",
                "Final prediction updates weekly"
            ]
    
    def _create_management_recommendations(self, prediction_input: YieldPredictionInput,
                                         yield_prediction: Dict, insights: Dict) -> List[Dict[str, Any]]:
        """Create management recommendations based on prediction"""
        
        recommendations = []
        
        risk_level = yield_prediction["risk_level"]
        confidence = yield_prediction["confidence_level"]
        limiting_factors = yield_prediction.get("limiting_factors", [])
        
        # Risk-based recommendations
        if risk_level in ["high", "critical"]:
            recommendations.append({
                "category": "Risk Management",
                "priority": "High",
                "recommendation": "Consider crop insurance or revenue protection",
                "rationale": "High yield risk detected",
                "timeline": "Immediate"
            })
        
        # Factor-specific recommendations
        for factor in limiting_factors:
            if "water" in factor.lower() or "drought" in factor.lower():
                recommendations.append({
                    "category": "Water Management",
                    "priority": "High",
                    "recommendation": "Optimize irrigation scheduling and efficiency",
                    "rationale": "Water stress identified as limiting factor",
                    "timeline": "Within 1 week"
                })
            elif "nutrient" in factor.lower():
                recommendations.append({
                    "category": "Nutrition Management",
                    "priority": "Medium",
                    "recommendation": "Consider foliar feeding or side-dress fertilization",
                    "rationale": "Nutrient deficiency may be limiting yield",
                    "timeline": "Within 2 weeks"
                })
        
        # Confidence-based recommendations
        if confidence == "low":
            recommendations.append({
                "category": "Monitoring", 
                "priority": "Medium",
                "recommendation": "Increase monitoring frequency to improve prediction accuracy",
                "rationale": "Low prediction confidence requires more data",
                "timeline": "Ongoing"
            })
        
        # Market-based recommendations
        market_implications = insights.get("market_implications", {})
        if market_implications.get("price_outlook") == "Potentially Higher":
            recommendations.append({
                "category": "Marketing",
                "priority": "Medium",
                "recommendation": "Delay marketing until harvest to capture higher prices",
                "rationale": "Price outlook suggests upward pressure",
                "timeline": "At harvest"
            })
        
        return recommendations
    
    def _generate_prediction_report(self, yield_prediction: Dict, insights: Dict) -> Dict[str, str]:
        """Generate comprehensive prediction report"""
        
        predicted_yield = yield_prediction["predicted_yield_tons_ha"]
        confidence = yield_prediction["confidence_level"]
        risk_level = yield_prediction["risk_level"]
        crop_type = yield_prediction["crop_type"]
        
        report = {
            "executive_summary": f"Yield prediction for {crop_type}: {predicted_yield:.2f} tons/ha with {confidence} confidence and {risk_level} risk level.",
            "prediction_details": f"The ensemble model predicts a yield of {predicted_yield:.2f} tons/ha with a confidence interval of {yield_prediction['confidence_interval'][0]:.2f} to {yield_prediction['confidence_interval'][1]:.2f} tons/ha.",
            "key_drivers": f"Primary yield drivers include: {', '.join(list(yield_prediction.get('contributing_factors', {}).keys())[:3])}.",
            "risk_assessment": f"Risk level is {risk_level} with primary concerns: {', '.join(yield_prediction.get('risk_factors', [])[:2])}.",
            "recommendations": f"Key recommendations focus on {insights.get('risk_assessment', {}).get('risk_mitigation_priority', 'standard')} priority actions."
        }
        
        return report
    
    def _log_prediction_request(self, prediction_input: YieldPredictionInput):
        """Log prediction request for tracking and debugging"""
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "crop_type": prediction_input.crop_type,
            "planting_date": prediction_input.planting_date,
            "expected_harvest": prediction_input.expected_harvest_date,
            "prediction_horizon_days": (
                datetime.strptime(prediction_input.expected_harvest_date, "%Y-%m-%d") - 
                datetime.strptime(prediction_input.current_date, "%Y-%m-%d")
            ).days,
            "models_requested": prediction_input.model_types,
            "features_requested": prediction_input.feature_categories
        }
        
        print(f"[YIELD_PREDICTION_AGENT] New prediction request: {json.dumps(log_entry, indent=2)}")
    
    def get_supported_crops(self) -> List[str]:
        """Get list of all supported crops for yield prediction"""
        return self.config.crops.supported_crops
    
    def get_supported_models(self) -> List[str]:
        """Get list of supported ML models"""
        return [model.value for model in YieldModelType]
    
    def get_agent_status(self) -> Dict[str, Any]:
        """Get current agent status and capabilities"""
        return {
            "agent_role": "Yield Prediction Specialist",
            "status": "active",
            "supported_crops": len(self.config.crops.supported_crops),
            "supported_models": self.get_supported_models(),
            "prediction_capabilities": [
                "ensemble_ml_modeling",
                "uncertainty_quantification",
                "confidence_intervals",
                "risk_assessment",
                "feature_importance_analysis",
                "historical_trend_analysis",
                "sensitivity_analysis",
                "market_implications",
                "management_recommendations"
            ],
            "tools_available": [
                "HistoricalDataAnalysisTool",
                "AdvancedYieldPredictorTool",
                "YieldPredictorTool",
                "MultiIndexCalculatorTool",
                "WeatherFusionTool"
            ],
            "timestamp": datetime.now().isoformat()
        }