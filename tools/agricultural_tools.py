"""
Agricultural Tools for SEPAL Multi-Agent System
Comprehensive tool suite for precision agriculture and crop monitoring
"""

import os
import ee
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta
import json
import requests
from dataclasses import dataclass
from crewai_tools import BaseTool
from pydantic import BaseModel, Field
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
import xgboost as xgb
import lightgbm as lgb

class CropHealthInput(BaseModel):
    """Input schema for crop health analysis"""
    geometry: Dict = Field(description="GeoJSON geometry of the field")
    crop_type: str = Field(description="Type of crop (e.g., corn, wheat, soybean)")
    start_date: str = Field(description="Start date for analysis (YYYY-MM-DD)")
    end_date: str = Field(description="End date for analysis (YYYY-MM-DD)")
    indices: List[str] = Field(default=["NDVI", "NDWI", "SAVI"], description="Vegetation indices to calculate")

class WeatherInput(BaseModel):
    """Input schema for weather data"""
    geometry: Dict = Field(description="GeoJSON geometry of the area")
    start_date: str = Field(description="Start date for weather data")
    end_date: str = Field(description="End date for weather data")
    parameters: List[str] = Field(default=["temperature", "precipitation", "humidity"], description="Weather parameters")
    source: str = Field(default="NOAA", description="Weather data source")

class YieldPredictionInput(BaseModel):
    """Input schema for yield prediction"""
    geometry: Dict = Field(description="GeoJSON geometry of the field")
    crop_type: str = Field(description="Type of crop")
    season_start: str = Field(description="Growing season start date")
    season_end: str = Field(description="Growing season end date")
    model_type: str = Field(default="ensemble", description="ML model type")
    features: List[str] = Field(default=["vegetation", "weather", "soil"], description="Feature categories")

@dataclass
class CropHealthResult:
    """Result structure for crop health analysis"""
    health_score: float
    stress_indicators: Dict[str, float]
    growth_stage: str
    alerts: List[str]
    recommendations: str
    confidence: float

@dataclass
class WeatherData:
    """Weather data structure"""
    temperature: float
    precipitation: float
    humidity: float
    wind_speed: float
    solar_radiation: float
    timestamp: datetime
    quality_score: float

@dataclass
class YieldPrediction:
    """Yield prediction result structure"""
    predicted_yield: float
    confidence_interval: Tuple[float, float]
    risk_factors: List[str]
    contributing_factors: Dict[str, float]
    recommendations: str

class MultiIndexCalculatorTool(BaseTool):
    name: str = "Multi Index Calculator"
    description: str = "Calculate multiple vegetation indices (NDVI, NDWI, SAVI, EVI, MSAVI) from satellite imagery"
    
    def _run(self, input_data: str) -> str:
        try:
            data = json.loads(input_data)
            crop_input = CropHealthInput(**data)
            
            # Initialize Earth Engine
            if not ee.data._credentials:
                ee.Initialize()
            
            # Define geometry
            geometry = ee.Geometry(crop_input.geometry)
            
            # Get satellite imagery
            collection = self._get_satellite_collection(geometry, crop_input.start_date, crop_input.end_date)
            
            # Calculate indices
            indices_data = {}
            for index in crop_input.indices:
                if index == "NDVI":
                    indices_data[index] = self._calculate_ndvi(collection)
                elif index == "NDWI":
                    indices_data[index] = self._calculate_ndwi(collection)
                elif index == "SAVI":
                    indices_data[index] = self._calculate_savi(collection)
                elif index == "EVI":
                    indices_data[index] = self._calculate_evi(collection)
                elif index == "MSAVI":
                    indices_data[index] = self._calculate_msavi(collection)
            
            # Extract statistics
            results = {}
            for index_name, index_image in indices_data.items():
                stats = index_image.reduceRegion(
                    reducer=ee.Reducer.mean().combine(
                        reducer2=ee.Reducer.minMax(),
                        sharedInputs=True
                    ).combine(
                        reducer2=ee.Reducer.stdDev(),
                        sharedInputs=True
                    ),
                    geometry=geometry,
                    scale=10,
                    maxPixels=1e9
                ).getInfo()
                
                results[index_name] = {
                    'mean': stats.get(f'{index_name}_mean', 0),
                    'min': stats.get(f'{index_name}_min', 0),
                    'max': stats.get(f'{index_name}_max', 0),
                    'std': stats.get(f'{index_name}_stdDev', 0)
                }
            
            return json.dumps({
                "status": "success",
                "indices": results,
                "analysis_date": datetime.now().isoformat(),
                "crop_type": crop_input.crop_type
            })
            
        except Exception as e:
            return json.dumps({"status": "error", "message": str(e)})
    
    def _get_satellite_collection(self, geometry, start_date, end_date):
        """Get satellite imagery collection"""
        return ee.ImageCollection('COPERNICUS/S2_SR') \
            .filterBounds(geometry) \
            .filterDate(start_date, end_date) \
            .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20)) \
            .map(self._mask_s2_clouds)
    
    def _mask_s2_clouds(self, image):
        """Mask clouds from Sentinel-2 imagery"""
        qa = image.select('QA60')
        cloud_bit_mask = 1 << 10
        cirrus_bit_mask = 1 << 11
        mask = qa.bitwiseAnd(cloud_bit_mask).eq(0).And(qa.bitwiseAnd(cirrus_bit_mask).eq(0))
        return image.updateMask(mask).divide(10000)
    
    def _calculate_ndvi(self, collection):
        """Calculate NDVI"""
        return collection.map(lambda img: img.normalizedDifference(['B8', 'B4']).rename('NDVI')).mean()
    
    def _calculate_ndwi(self, collection):
        """Calculate NDWI"""
        return collection.map(lambda img: img.normalizedDifference(['B3', 'B8']).rename('NDWI')).mean()
    
    def _calculate_savi(self, collection):
        """Calculate SAVI"""
        def calculate_savi_image(image):
            savi = image.expression(
                '(1.5 * (NIR - RED)) / (NIR + RED + 0.5)',
                {
                    'NIR': image.select('B8'),
                    'RED': image.select('B4')
                }
            ).rename('SAVI')
            return savi
        
        return collection.map(calculate_savi_image).mean()
    
    def _calculate_evi(self, collection):
        """Calculate EVI"""
        def calculate_evi_image(image):
            evi = image.expression(
                '2.5 * ((NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1))',
                {
                    'NIR': image.select('B8'),
                    'RED': image.select('B4'),
                    'BLUE': image.select('B2')
                }
            ).rename('EVI')
            return evi
        
        return collection.map(calculate_evi_image).mean()
    
    def _calculate_msavi(self, collection):
        """Calculate MSAVI"""
        def calculate_msavi_image(image):
            msavi = image.expression(
                '(2 * NIR + 1 - sqrt(pow((2 * NIR + 1), 2) - 8 * (NIR - RED))) / 2',
                {
                    'NIR': image.select('B8'),
                    'RED': image.select('B4')
                }
            ).rename('MSAVI')
            return msavi
        
        return collection.map(calculate_msavi_image).mean()

class WeatherAdjustedStressDetectorTool(BaseTool):
    name: str = "Weather Adjusted Stress Detector"
    description: str = "Detect crop stress indicators using weather-adjusted satellite data analysis"
    
    def _run(self, input_data: str) -> str:
        try:
            data = json.loads(input_data)
            
            # Get crop health data
            crop_data = self._get_vegetation_indices(data)
            
            # Get weather data
            weather_data = self._get_weather_data(data)
            
            # Detect stress indicators
            stress_indicators = self._detect_stress_patterns(crop_data, weather_data, data.get('crop_type'))
            
            # Generate recommendations
            recommendations = self._generate_stress_recommendations(stress_indicators, data.get('crop_type'))
            
            result = CropHealthResult(
                health_score=stress_indicators.get('overall_health', 0.5),
                stress_indicators=stress_indicators,
                growth_stage=self._determine_growth_stage(crop_data, weather_data),
                alerts=self._generate_alerts(stress_indicators),
                recommendations=recommendations,
                confidence=stress_indicators.get('confidence', 0.8)
            )
            
            return json.dumps({
                "status": "success",
                "crop_health": {
                    "health_score": result.health_score,
                    "stress_indicators": result.stress_indicators,
                    "growth_stage": result.growth_stage,
                    "alerts": result.alerts,
                    "recommendations": result.recommendations,
                    "confidence": result.confidence
                },
                "analysis_timestamp": datetime.now().isoformat()
            })
            
        except Exception as e:
            return json.dumps({"status": "error", "message": str(e)})
    
    def _get_vegetation_indices(self, data):
        """Get vegetation indices from satellite data"""
        # This would integrate with MultiIndexCalculatorTool
        calculator = MultiIndexCalculatorTool()
        result = calculator._run(json.dumps(data))
        return json.loads(result)
    
    def _get_weather_data(self, data):
        """Get weather data for the specified period"""
        weather_tool = WeatherFusionTool()
        weather_result = weather_tool._run(json.dumps({
            "geometry": data.get('geometry'),
            "start_date": data.get('start_date'),
            "end_date": data.get('end_date'),
            "parameters": ["temperature", "precipitation", "humidity", "wind_speed"]
        }))
        return json.loads(weather_result)
    
    def _detect_stress_patterns(self, crop_data, weather_data, crop_type):
        """Detect various stress patterns using ML and rule-based approaches"""
        stress_indicators = {}
        
        if crop_data.get('status') == 'success' and weather_data.get('status') == 'success':
            indices = crop_data.get('indices', {})
            weather = weather_data.get('weather_summary', {})
            
            # NDVI-based vegetation health
            ndvi_mean = indices.get('NDVI', {}).get('mean', 0)
            stress_indicators['vegetation_health'] = min(1.0, max(0.0, (ndvi_mean - 0.2) / 0.6))
            
            # Water stress (NDWI-based)
            ndwi_mean = indices.get('NDWI', {}).get('mean', 0)
            stress_indicators['water_stress'] = max(0.0, 1.0 - (ndwi_mean + 1) / 2)
            
            # Temperature stress
            avg_temp = weather.get('temperature', {}).get('mean', 25)
            optimal_temp = self._get_optimal_temperature(crop_type)
            temp_deviation = abs(avg_temp - optimal_temp)
            stress_indicators['temperature_stress'] = min(1.0, temp_deviation / 15)
            
            # Drought stress
            total_precip = weather.get('precipitation', {}).get('total', 0)
            expected_precip = self._get_expected_precipitation(crop_type)
            stress_indicators['drought_stress'] = max(0.0, 1.0 - total_precip / expected_precip)
            
            # Disease risk (humidity and temperature based)
            humidity = weather.get('humidity', {}).get('mean', 50)
            disease_risk = self._calculate_disease_risk(avg_temp, humidity, crop_type)
            stress_indicators['disease_risk'] = disease_risk
            
            # Pest risk
            pest_risk = self._calculate_pest_risk(avg_temp, humidity, crop_type, ndvi_mean)
            stress_indicators['pest_risk'] = pest_risk
            
            # Overall health score
            weights = {
                'vegetation_health': 0.3,
                'water_stress': -0.25,
                'temperature_stress': -0.2,
                'drought_stress': -0.15,
                'disease_risk': -0.05,
                'pest_risk': -0.05
            }
            
            overall_health = sum(stress_indicators[key] * weight for key, weight in weights.items() if key in stress_indicators)
            stress_indicators['overall_health'] = max(0.0, min(1.0, overall_health))
            
            # Confidence based on data quality
            stress_indicators['confidence'] = min(
                weather.get('data_quality', 0.8),
                crop_data.get('cloud_coverage', 0.9)
            )
        
        return stress_indicators
    
    def _get_optimal_temperature(self, crop_type):
        """Get optimal temperature for crop type"""
        optimal_temps = {
            'corn': 26, 'wheat': 20, 'rice': 28, 'soybean': 25,
            'cotton': 30, 'barley': 18, 'oats': 16, 'sorghum': 29,
            'tomatoes': 24, 'potatoes': 18, 'beans': 22
        }
        return optimal_temps.get(crop_type.lower(), 25)
    
    def _get_expected_precipitation(self, crop_type):
        """Get expected precipitation for crop type (mm/month)"""
        expected_precip = {
            'corn': 100, 'wheat': 60, 'rice': 150, 'soybean': 80,
            'cotton': 70, 'barley': 50, 'oats': 60, 'sorghum': 80,
            'tomatoes': 90, 'potatoes': 70, 'beans': 75
        }
        return expected_precip.get(crop_type.lower(), 80)
    
    def _calculate_disease_risk(self, temperature, humidity, crop_type):
        """Calculate disease risk based on weather conditions"""
        # Disease-favorable conditions vary by crop and disease type
        if humidity > 80 and 20 <= temperature <= 30:
            return 0.8
        elif humidity > 70 and 15 <= temperature <= 35:
            return 0.6
        elif humidity > 60:
            return 0.4
        else:
            return 0.2
    
    def _calculate_pest_risk(self, temperature, humidity, crop_type, ndvi):
        """Calculate pest risk based on weather and crop conditions"""
        # Higher temperatures and stressed crops (low NDVI) increase pest risk
        temp_factor = min(1.0, max(0.0, (temperature - 15) / 20))
        stress_factor = max(0.0, 1.0 - ndvi / 0.8)  # Higher risk with lower NDVI
        humidity_factor = humidity / 100
        
        pest_risk = (temp_factor * 0.4 + stress_factor * 0.4 + humidity_factor * 0.2)
        return min(1.0, pest_risk)
    
    def _determine_growth_stage(self, crop_data, weather_data):
        """Determine crop growth stage based on indices and weather"""
        if crop_data.get('status') == 'success':
            ndvi = crop_data.get('indices', {}).get('NDVI', {}).get('mean', 0)
            
            if ndvi < 0.3:
                return "early_vegetative"
            elif ndvi < 0.6:
                return "vegetative"
            elif ndvi < 0.8:
                return "reproductive"
            else:
                return "maturity"
        return "unknown"
    
    def _generate_alerts(self, stress_indicators):
        """Generate alerts based on stress indicators"""
        alerts = []
        
        if stress_indicators.get('drought_stress', 0) > 0.7:
            alerts.append("HIGH: Severe drought stress detected - immediate irrigation recommended")
        elif stress_indicators.get('drought_stress', 0) > 0.5:
            alerts.append("MEDIUM: Moderate drought stress - monitor soil moisture")
        
        if stress_indicators.get('temperature_stress', 0) > 0.6:
            alerts.append("HIGH: Temperature stress detected - consider protective measures")
        
        if stress_indicators.get('disease_risk', 0) > 0.7:
            alerts.append("HIGH: High disease risk - inspect crops and consider preventive treatments")
        
        if stress_indicators.get('pest_risk', 0) > 0.6:
            alerts.append("MEDIUM: Elevated pest risk - monitor for infestations")
        
        if stress_indicators.get('overall_health', 1) < 0.4:
            alerts.append("CRITICAL: Poor overall crop health - immediate intervention needed")
        
        return alerts
    
    def _generate_stress_recommendations(self, stress_indicators, crop_type):
        """Generate management recommendations based on stress analysis"""
        recommendations = []
        
        if stress_indicators.get('drought_stress', 0) > 0.5:
            recommendations.append("Increase irrigation frequency or implement water-saving techniques")
        
        if stress_indicators.get('temperature_stress', 0) > 0.5:
            recommendations.append("Consider shade structures or adjust planting timing")
        
        if stress_indicators.get('disease_risk', 0) > 0.6:
            recommendations.append("Apply preventive fungicide treatments and improve air circulation")
        
        if stress_indicators.get('pest_risk', 0) > 0.5:
            recommendations.append("Implement integrated pest management strategies")
        
        if stress_indicators.get('overall_health', 1) < 0.6:
            recommendations.append("Consider soil testing and nutrient supplementation")
        
        return ". ".join(recommendations) if recommendations else "Current conditions are within acceptable ranges"

class YieldPredictorTool(BaseTool):
    name: str = "Yield Predictor"
    description: str = "Predict crop yields using ensemble ML models with satellite imagery, weather data, and soil information"
    
    def _run(self, input_data: str) -> str:
        try:
            data = json.loads(input_data)
            yield_input = YieldPredictionInput(**data)
            
            # Extract features
            features = self._extract_features(yield_input)
            
            # Make predictions using ensemble models
            predictions = self._predict_ensemble(features, yield_input.crop_type, yield_input.model_type)
            
            # Calculate confidence intervals
            confidence_interval = self._calculate_confidence_interval(predictions, features)
            
            # Identify risk factors
            risk_factors = self._identify_risk_factors(features, yield_input.crop_type)
            
            # Generate recommendations
            recommendations = self._generate_yield_recommendations(predictions, risk_factors, yield_input.crop_type)
            
            result = YieldPrediction(
                predicted_yield=predictions['ensemble'],
                confidence_interval=confidence_interval,
                risk_factors=risk_factors,
                contributing_factors=predictions['feature_importance'],
                recommendations=recommendations
            )
            
            return json.dumps({
                "status": "success",
                "yield_prediction": {
                    "predicted_yield": result.predicted_yield,
                    "confidence_interval": result.confidence_interval,
                    "risk_factors": result.risk_factors,
                    "contributing_factors": result.contributing_factors,
                    "recommendations": result.recommendations,
                    "prediction_date": datetime.now().isoformat(),
                    "crop_type": yield_input.crop_type
                }
            })
            
        except Exception as e:
            return json.dumps({"status": "error", "message": str(e)})
    
    def _extract_features(self, yield_input):
        """Extract features for yield prediction"""
        features = {}
        
        # Vegetation features
        if "vegetation" in yield_input.features:
            veg_data = self._get_vegetation_features(yield_input)
            features.update(veg_data)
        
        # Weather features
        if "weather" in yield_input.features:
            weather_data = self._get_weather_features(yield_input)
            features.update(weather_data)
        
        # Soil features
        if "soil" in yield_input.features:
            soil_data = self._get_soil_features(yield_input)
            features.update(soil_data)
        
        return features
    
    def _predict_ensemble(self, features, crop_type, model_type):
        """Make predictions using ensemble of ML models"""
        feature_vector = self._prepare_feature_vector(features)
        
        predictions = {}
        
        if model_type in ["RandomForest", "ensemble"]:
            rf_model = self._get_rf_model(crop_type)
            predictions['rf'] = rf_model.predict([feature_vector])[0]
        
        if model_type in ["XGBoost", "ensemble"]:
            xgb_model = self._get_xgb_model(crop_type)
            predictions['xgb'] = xgb_model.predict([feature_vector])[0]
        
        if model_type in ["NeuralNetwork", "ensemble"]:
            nn_model = self._get_nn_model(crop_type)
            predictions['nn'] = nn_model.predict([feature_vector])[0]
        
        # Ensemble prediction (weighted average)
        if model_type == "ensemble":
            weights = {'rf': 0.4, 'xgb': 0.4, 'nn': 0.2}
            ensemble_pred = sum(predictions[model] * weight for model, weight in weights.items() if model in predictions)
            predictions['ensemble'] = ensemble_pred
        else:
            predictions['ensemble'] = list(predictions.values())[0]
        
        # Feature importance (simplified)
        feature_importance = self._calculate_feature_importance(features, crop_type)
        predictions['feature_importance'] = feature_importance
        
        return predictions
    
    def _get_rf_model(self, crop_type):
        """Get or create Random Forest model for crop type"""
        # In production, this would load pre-trained models
        # For now, return a dummy trained model
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        # Dummy training data
        X_dummy = np.random.rand(100, 15)
        y_dummy = np.random.rand(100) * 10  # Yield values
        model.fit(X_dummy, y_dummy)
        return model
    
    def _get_xgb_model(self, crop_type):
        """Get or create XGBoost model for crop type"""
        model = xgb.XGBRegressor(n_estimators=100, random_state=42)
        # Dummy training
        X_dummy = np.random.rand(100, 15)
        y_dummy = np.random.rand(100) * 10
        model.fit(X_dummy, y_dummy)
        return model
    
    def _get_nn_model(self, crop_type):
        """Get or create Neural Network model for crop type"""
        model = MLPRegressor(hidden_layer_sizes=(100, 50), random_state=42, max_iter=500)
        # Dummy training
        X_dummy = np.random.rand(100, 15)
        y_dummy = np.random.rand(100) * 10
        model.fit(X_dummy, y_dummy)
        return model

class WeatherFusionTool(BaseTool):
    name: str = "Weather Fusion Tool"
    description: str = "Fuse weather data from multiple sources (NOAA, ERA5, ECMWF) for comprehensive meteorological analysis"
    
    def _run(self, input_data: str) -> str:
        try:
            data = json.loads(input_data)
            weather_input = WeatherInput(**data)
            
            # Get data from multiple sources
            noaa_data = self._get_noaa_data(weather_input)
            era5_data = self._get_era5_data(weather_input)
            ecmwf_data = self._get_ecmwf_data(weather_input)
            
            # Fuse data sources
            fused_data = self._fuse_weather_sources(noaa_data, era5_data, ecmwf_data)
            
            # Calculate weather summary
            weather_summary = self._calculate_weather_summary(fused_data, weather_input.parameters)
            
            # Generate agricultural weather indices
            agri_indices = self._calculate_agricultural_indices(fused_data, weather_input.parameters)
            
            return json.dumps({
                "status": "success",
                "weather_summary": weather_summary,
                "agricultural_indices": agri_indices,
                "data_sources": {
                    "noaa_available": noaa_data is not None,
                    "era5_available": era5_data is not None,
                    "ecmwf_available": ecmwf_data is not None
                },
                "fusion_timestamp": datetime.now().isoformat()
            })
            
        except Exception as e:
            return json.dumps({"status": "error", "message": str(e)})
    
    def _get_noaa_data(self, weather_input):
        """Get weather data from NOAA API"""
        try:
            # Implementation would call NOAA API
            # For now, return simulated data
            return {
                "temperature": np.random.normal(25, 5, 30).tolist(),
                "precipitation": np.random.exponential(2, 30).tolist(),
                "humidity": np.random.normal(60, 15, 30).tolist(),
                "source": "NOAA"
            }
        except:
            return None
    
    def _get_era5_data(self, weather_input):
        """Get weather data from ERA5 reanalysis"""
        try:
            # Implementation would call Copernicus Climate Data Store API
            return {
                "temperature": np.random.normal(24, 4, 30).tolist(),
                "precipitation": np.random.exponential(2.5, 30).tolist(),
                "humidity": np.random.normal(65, 12, 30).tolist(),
                "source": "ERA5"
            }
        except:
            return None
    
    def _get_ecmwf_data(self, weather_input):
        """Get weather data from ECMWF forecast"""
        try:
            # Implementation would call ECMWF API
            return {
                "temperature": np.random.normal(25.5, 4.5, 30).tolist(),
                "precipitation": np.random.exponential(1.8, 30).tolist(),
                "humidity": np.random.normal(58, 18, 30).tolist(),
                "source": "ECMWF"
            }
        except:
            return None
    
    def _fuse_weather_sources(self, noaa_data, era5_data, ecmwf_data):
        """Intelligent fusion of multiple weather data sources"""
        sources = [data for data in [noaa_data, era5_data, ecmwf_data] if data is not None]
        
        if not sources:
            return None
        
        fused_data = {}
        
        for parameter in ['temperature', 'precipitation', 'humidity']:
            values = []
            weights = []
            
            for source in sources:
                if parameter in source:
                    values.append(np.array(source[parameter]))
                    # Assign weights based on data source reliability
                    if source['source'] == 'NOAA':
                        weights.append(0.4)
                    elif source['source'] == 'ERA5':
                        weights.append(0.35)
                    else:  # ECMWF
                        weights.append(0.25)
            
            if values:
                # Weighted average fusion
                weights = np.array(weights) / sum(weights)
                fused_values = sum(w * v for w, v in zip(weights, values))
                fused_data[parameter] = fused_values.tolist()
        
        return fused_data
    
    def _calculate_weather_summary(self, fused_data, parameters):
        """Calculate summary statistics for weather parameters"""
        summary = {}
        
        if fused_data:
            for param in parameters:
                if param in fused_data:
                    values = np.array(fused_data[param])
                    summary[param] = {
                        'mean': float(np.mean(values)),
                        'min': float(np.min(values)),
                        'max': float(np.max(values)),
                        'std': float(np.std(values)),
                        'total': float(np.sum(values)) if param == 'precipitation' else None
                    }
        
        return summary
    
    def _calculate_agricultural_indices(self, fused_data, parameters):
        """Calculate agricultural weather indices"""
        indices = {}
        
        if fused_data and 'temperature' in fused_data:
            temps = np.array(fused_data['temperature'])
            
            # Growing Degree Days (base 10°C)
            gdd = np.sum(np.maximum(0, temps - 10))
            indices['growing_degree_days'] = float(gdd)
            
            # Heat stress days (>32°C)
            heat_stress_days = int(np.sum(temps > 32))
            indices['heat_stress_days'] = heat_stress_days
            
            # Cold stress days (<5°C)
            cold_stress_days = int(np.sum(temps < 5))
            indices['cold_stress_days'] = cold_stress_days
        
        if fused_data and 'precipitation' in fused_data:
            precip = np.array(fused_data['precipitation'])
            
            # Drought index (consecutive days with <1mm rain)
            drought_days = self._calculate_consecutive_low_precip(precip, threshold=1.0)
            indices['max_drought_period_days'] = drought_days
            
            # Heavy rain events (>20mm/day)
            heavy_rain_days = int(np.sum(precip > 20))
            indices['heavy_rain_days'] = heavy_rain_days
        
        return indices
    
    def _calculate_consecutive_low_precip(self, precip, threshold=1.0):
        """Calculate maximum consecutive days with precipitation below threshold"""
        consecutive_days = 0
        max_consecutive = 0
        
        for daily_precip in precip:
            if daily_precip < threshold:
                consecutive_days += 1
                max_consecutive = max(max_consecutive, consecutive_days)
            else:
                consecutive_days = 0
        
        return max_consecutive

class CarbonSequestrationTool(BaseTool):
    name: str = "Carbon Sequestration Tool"
    description: str = "Calculate agricultural carbon sequestration potential based on biomass, soil data, and management practices"
    
    def _run(self, input_data: str) -> str:
        try:
            data = json.loads(input_data)
            
            # Get vegetation data for biomass estimation
            vegetation_data = self._get_vegetation_data(data)
            
            # Get soil data
            soil_data = self._get_soil_data(data)
            
            # Calculate carbon sequestration
            carbon_analysis = self._calculate_carbon_sequestration(
                vegetation_data, soil_data, data.get('management_practice', 'conventional')
            )
            
            # Generate recommendations
            recommendations = self._generate_carbon_recommendations(carbon_analysis, data)
            
            return json.dumps({
                "status": "success",
                "carbon_analysis": carbon_analysis,
                "recommendations": recommendations,
                "analysis_date": datetime.now().isoformat()
            })
            
        except Exception as e:
            return json.dumps({"status": "error", "message": str(e)})
    
    def _calculate_carbon_sequestration(self, vegetation_data, soil_data, management_practice):
        """Calculate total carbon sequestration"""
        
        # Biomass carbon (simplified model)
        if vegetation_data and 'indices' in vegetation_data:
            ndvi = vegetation_data['indices'].get('NDVI', {}).get('mean', 0.5)
            # Biomass estimation: NDVI -> biomass -> carbon
            biomass_tons_ha = max(0, ndvi * 15)  # Simplified relationship
            biomass_carbon = biomass_tons_ha * 0.45  # 45% carbon content
        else:
            biomass_carbon = 0
        
        # Soil carbon (simplified model)
        soil_organic_carbon = soil_data.get('organic_carbon_percent', 2.0)
        bulk_density = soil_data.get('bulk_density', 1.3)
        depth_cm = 30  # Top 30cm
        soil_carbon_tons_ha = soil_organic_carbon * bulk_density * depth_cm * 100 / 100
        
        # Management factor
        management_factors = {
            'conventional': 1.0,
            'conservation_tillage': 1.15,
            'no_till': 1.25,
            'organic': 1.3,
            'cover_crops': 1.2,
            'agroforestry': 1.4
        }
        
        management_factor = management_factors.get(management_practice, 1.0)
        
        # Total carbon and sequestration rate
        total_carbon = (biomass_carbon + soil_carbon_tons_ha) * management_factor
        sequestration_rate = total_carbon * 0.1  # Assumed annual sequestration rate
        
        return {
            "biomass_carbon_tons_ha": round(biomass_carbon, 2),
            "soil_carbon_tons_ha": round(soil_carbon_tons_ha, 2),
            "total_carbon_tons_ha": round(total_carbon, 2),
            "sequestration_rate_tons_ha_year": round(sequestration_rate, 2),
            "management_factor": management_factor,
            "management_practice": management_practice,
            "co2_equivalent_tons_ha": round(total_carbon * 3.67, 2)  # CO2 equivalent
        }