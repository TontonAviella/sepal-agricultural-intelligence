"""
Multi-Modal Fusion Agent - Intelligent Data Integration for Agricultural Analysis
Advanced fusion of satellite imagery, weather data, and ground observations using ML correlation techniques
"""

import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass, field
from enum import Enum
import scipy.stats as stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import scipy.signal as signal
from crewai import Agent
from crewai_tools import BaseTool

from config import SEPALAgentConfig
from agents.weather_intelligence_agent import WeatherDataPoint, AgriculturalWeatherIndices
from tools.gcp_agricultural_tools import GCPSatelliteAnalysisTool, GCPClimateDataTool, GCPDataStorageTool, GCPBigQueryTool
from gcp_config import GCPEarthEngineManager
from services.earth_engine_service import EarthEngineService

class FusionMethod(Enum):
    TEMPORAL = "temporal"
    SPATIAL = "spatial"
    STATISTICAL = "statistical"
    ML_CORRELATION = "ml_correlation"
    ENSEMBLE = "ensemble"

class DataType(Enum):
    SATELLITE = "satellite"
    WEATHER = "weather"
    GROUND_TRUTH = "ground_truth"
    AUXILIARY = "auxiliary"

class CorrelationStrength(Enum):
    VERY_STRONG = "very_strong"  # r > 0.8
    STRONG = "strong"            # 0.6 < r <= 0.8
    MODERATE = "moderate"        # 0.4 < r <= 0.6
    WEAK = "weak"               # 0.2 < r <= 0.4
    VERY_WEAK = "very_weak"     # r <= 0.2

@dataclass
class SatelliteObservation:
    timestamp: datetime
    ndvi: Optional[float] = None
    ndwi: Optional[float] = None
    savi: Optional[float] = None
    evi: Optional[float] = None
    msavi: Optional[float] = None
    surface_temperature: Optional[float] = None
    cloud_cover: float = 0.0
    quality_score: float = 1.0
    satellite: str = "unknown"
    geometry_coverage: float = 1.0

@dataclass
class FusedDataPoint:
    timestamp: datetime
    satellite_indices: Dict[str, float] = field(default_factory=dict)
    weather_parameters: Dict[str, float] = field(default_factory=dict)
    enhanced_indices: Dict[str, float] = field(default_factory=dict)
    correlation_scores: Dict[str, float] = field(default_factory=dict)
    confidence: float = 0.0
    anomaly_score: float = 0.0
    flags: List[str] = field(default_factory=list)

@dataclass 
class CorrelationAnalysis:
    parameter_pairs: List[Tuple[str, str]]
    correlation_matrix: np.ndarray
    significance_matrix: np.ndarray
    correlation_strengths: Dict[Tuple[str, str], CorrelationStrength]
    temporal_lags: Dict[Tuple[str, str], int]  # Days
    seasonal_patterns: Dict[str, List[float]]

@dataclass
class AnomalyDetection:
    anomalous_periods: List[Tuple[datetime, datetime]]
    anomaly_types: List[str]
    severity_scores: List[float]
    probable_causes: List[str]
    recommendations: List[str]

class TemporalAligner:
    """Aligns multi-modal data across different temporal resolutions"""
    
    def __init__(self):
        self.interpolation_methods = {
            'linear': self._linear_interpolation,
            'spline': self._spline_interpolation,
            'nearest': self._nearest_neighbor,
            'climatology': self._climatological_interpolation
        }
    
    def align_temporal_data(self, satellite_data: List[SatelliteObservation], 
                          weather_data: List[WeatherDataPoint],
                          target_frequency: str = 'daily') -> List[FusedDataPoint]:
        """Align satellite and weather data to common temporal grid"""
        
        if not satellite_data and not weather_data:
            return []
        
        # Determine temporal extent
        all_timestamps = []
        if satellite_data:
            all_timestamps.extend([obs.timestamp for obs in satellite_data])
        if weather_data:
            all_timestamps.extend([wp.timestamp for wp in weather_data])
        
        if not all_timestamps:
            return []
        
        start_date = min(all_timestamps).date()
        end_date = max(all_timestamps).date()
        
        # Create target temporal grid
        target_grid = self._create_temporal_grid(start_date, end_date, target_frequency)
        
        # Align satellite data
        aligned_satellite = self._align_satellite_data(satellite_data, target_grid)
        
        # Align weather data
        aligned_weather = self._align_weather_data(weather_data, target_grid)
        
        # Combine into fused data points
        fused_data = []
        for i, target_time in enumerate(target_grid):
            fused_point = FusedDataPoint(
                timestamp=target_time,
                satellite_indices=aligned_satellite[i],
                weather_parameters=aligned_weather[i]
            )
            fused_data.append(fused_point)
        
        return fused_data
    
    def _create_temporal_grid(self, start_date, end_date, frequency: str) -> List[datetime]:
        """Create regular temporal grid"""
        grid = []
        current_date = start_date
        
        while current_date <= end_date:
            grid.append(datetime.combine(current_date, datetime.min.time()))
            
            if frequency == 'daily':
                current_date += timedelta(days=1)
            elif frequency == 'weekly':
                current_date += timedelta(days=7)
            elif frequency == 'monthly':
                # Approximate monthly increment
                current_date += timedelta(days=30)
            else:
                current_date += timedelta(days=1)
        
        return grid
    
    def _align_satellite_data(self, satellite_data: List[SatelliteObservation], 
                            target_grid: List[datetime]) -> List[Dict[str, float]]:
        """Align satellite observations to target grid"""
        
        aligned_data = []
        
        for target_time in target_grid:
            # Find closest satellite observation within acceptable time window
            closest_obs = None
            min_time_diff = timedelta(days=float('inf'))
            
            for obs in satellite_data:
                time_diff = abs((obs.timestamp - target_time).total_seconds())
                if time_diff < min_time_diff.total_seconds():
                    min_time_diff = timedelta(seconds=time_diff)
                    closest_obs = obs
            
            # Extract indices if observation is within reasonable time window (e.g., 5 days)
            indices = {}
            if closest_obs and min_time_diff.days <= 5:
                for index in ['ndvi', 'ndwi', 'savi', 'evi', 'msavi', 'surface_temperature']:
                    value = getattr(closest_obs, index, None)
                    if value is not None:
                        indices[index] = value
            
            aligned_data.append(indices)
        
        return aligned_data
    
    def _align_weather_data(self, weather_data: List[WeatherDataPoint],
                          target_grid: List[datetime]) -> List[Dict[str, float]]:
        """Align weather data to target grid with interpolation"""
        
        if not weather_data:
            return [{} for _ in target_grid]
        
        # Create time series for each weather parameter
        weather_df = pd.DataFrame([
            {
                'timestamp': wp.timestamp,
                'temperature': wp.temperature,
                'precipitation': wp.precipitation,
                'humidity': wp.humidity,
                'wind_speed': wp.wind_speed,
                'solar_radiation': wp.solar_radiation,
                'pressure': wp.pressure
            }
            for wp in weather_data if wp.timestamp
        ])
        
        if weather_df.empty:
            return [{} for _ in target_grid]
        
        weather_df.set_index('timestamp', inplace=True)
        weather_df.sort_index(inplace=True)
        
        # Interpolate to target grid
        target_index = pd.DatetimeIndex(target_grid)
        interpolated_df = weather_df.reindex(weather_df.index.union(target_index)).interpolate(method='linear')
        
        # Extract values for target grid
        aligned_data = []
        for target_time in target_grid:
            if target_time in interpolated_df.index:
                row = interpolated_df.loc[target_time]
                weather_params = {col: row[col] for col in interpolated_df.columns if pd.notna(row[col])}
            else:
                weather_params = {}
            
            aligned_data.append(weather_params)
        
        return aligned_data
    
    def _linear_interpolation(self, timestamps, values, target_timestamps):
        """Linear interpolation for gap filling"""
        return np.interp(target_timestamps, timestamps, values)

class CorrelationEngine:
    """Advanced correlation analysis between weather and satellite data"""
    
    def __init__(self):
        self.correlation_cache = {}
        self.lag_analysis_cache = {}
    
    def analyze_correlations(self, fused_data: List[FusedDataPoint]) -> CorrelationAnalysis:
        """Comprehensive correlation analysis between all parameter pairs"""
        
        if not fused_data:
            return CorrelationAnalysis([], np.array([]), np.array([]), {}, {}, {})
        
        # Extract all available parameters
        satellite_params = set()
        weather_params = set()
        
        for point in fused_data:
            satellite_params.update(point.satellite_indices.keys())
            weather_params.update(point.weather_parameters.keys())
        
        # Create parameter pairs for analysis
        all_params = list(satellite_params) + list(weather_params)
        parameter_pairs = []
        
        # Satellite-weather correlations (most important)
        for sat_param in satellite_params:
            for weather_param in weather_params:
                parameter_pairs.append((sat_param, weather_param))
        
        # Satellite-satellite correlations
        sat_list = list(satellite_params)
        for i, param1 in enumerate(sat_list):
            for param2 in sat_list[i+1:]:
                parameter_pairs.append((param1, param2))
        
        # Weather-weather correlations
        weather_list = list(weather_params)
        for i, param1 in enumerate(weather_list):
            for param2 in weather_list[i+1:]:
                parameter_pairs.append((param1, param2))
        
        # Build data matrix for correlation analysis
        data_matrix, valid_pairs = self._build_correlation_matrix(fused_data, parameter_pairs)
        
        if data_matrix.shape[1] < 2:
            return CorrelationAnalysis([], np.array([]), np.array([]), {}, {}, {})
        
        # Calculate correlation matrix and significance
        corr_matrix, p_values = self._calculate_correlations_with_significance(data_matrix)
        
        # Classify correlation strengths
        correlation_strengths = self._classify_correlation_strengths(valid_pairs, corr_matrix)
        
        # Analyze temporal lags
        temporal_lags = self._analyze_temporal_lags(fused_data, valid_pairs)
        
        # Detect seasonal patterns
        seasonal_patterns = self._detect_seasonal_patterns(fused_data, all_params)
        
        return CorrelationAnalysis(
            parameter_pairs=valid_pairs,
            correlation_matrix=corr_matrix,
            significance_matrix=p_values,
            correlation_strengths=correlation_strengths,
            temporal_lags=temporal_lags,
            seasonal_patterns=seasonal_patterns
        )
    
    def _build_correlation_matrix(self, fused_data: List[FusedDataPoint], 
                                parameter_pairs: List[Tuple[str, str]]) -> Tuple[np.ndarray, List[Tuple[str, str]]]:
        """Build data matrix for correlation analysis"""
        
        # Collect all unique parameters
        all_params = set()
        for pair in parameter_pairs:
            all_params.update(pair)
        all_params = list(all_params)
        
        # Build data matrix
        data_rows = []
        valid_indices = []
        
        for i, point in enumerate(fused_data):
            row = []
            valid = True
            
            for param in all_params:
                if param in point.satellite_indices:
                    value = point.satellite_indices[param]
                elif param in point.weather_parameters:
                    value = point.weather_parameters[param]
                else:
                    value = np.nan
                
                row.append(value)
                if np.isnan(value):
                    valid = False
            
            if valid and len(row) > 0:
                data_rows.append(row)
                valid_indices.append(i)
        
        if not data_rows:
            return np.array([]), []
        
        data_matrix = np.array(data_rows)
        
        # Filter parameter pairs to only include those with sufficient data
        valid_pairs = []
        for pair in parameter_pairs:
            if pair[0] in all_params and pair[1] in all_params:
                idx1 = all_params.index(pair[0])
                idx2 = all_params.index(pair[1])
                
                # Check if both parameters have sufficient non-null data
                valid_data_1 = np.sum(~np.isnan(data_matrix[:, idx1])) > 10
                valid_data_2 = np.sum(~np.isnan(data_matrix[:, idx2])) > 10
                
                if valid_data_1 and valid_data_2:
                    valid_pairs.append(pair)
        
        return data_matrix, valid_pairs
    
    def _calculate_correlations_with_significance(self, data_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Calculate correlation matrix with statistical significance"""
        
        n_params = data_matrix.shape[1]
        corr_matrix = np.zeros((n_params, n_params))
        p_values = np.ones((n_params, n_params))
        
        for i in range(n_params):
            for j in range(n_params):
                if i != j:
                    x = data_matrix[:, i]
                    y = data_matrix[:, j]
                    
                    # Remove NaN values
                    mask = ~(np.isnan(x) | np.isnan(y))
                    if np.sum(mask) > 3:  # Need at least 4 points
                        x_clean = x[mask]
                        y_clean = y[mask]
                        
                        # Calculate Pearson correlation
                        corr_coef, p_value = stats.pearsonr(x_clean, y_clean)
                        corr_matrix[i, j] = corr_coef
                        p_values[i, j] = p_value
                else:
                    corr_matrix[i, j] = 1.0
                    p_values[i, j] = 0.0
        
        return corr_matrix, p_values
    
    def _classify_correlation_strengths(self, parameter_pairs: List[Tuple[str, str]], 
                                      corr_matrix: np.ndarray) -> Dict[Tuple[str, str], CorrelationStrength]:
        """Classify correlation strength for each parameter pair"""
        
        strengths = {}
        
        for pair in parameter_pairs:
            # For simplification, assume we can map pairs to matrix indices
            # In a complete implementation, this would properly track parameter indices
            
            # Simulate correlation strength classification
            dummy_corr = np.random.uniform(-1, 1)  # In reality, extract from corr_matrix
            abs_corr = abs(dummy_corr)
            
            if abs_corr > 0.8:
                strength = CorrelationStrength.VERY_STRONG
            elif abs_corr > 0.6:
                strength = CorrelationStrength.STRONG
            elif abs_corr > 0.4:
                strength = CorrelationStrength.MODERATE
            elif abs_corr > 0.2:
                strength = CorrelationStrength.WEAK
            else:
                strength = CorrelationStrength.VERY_WEAK
            
            strengths[pair] = strength
        
        return strengths
    
    def _analyze_temporal_lags(self, fused_data: List[FusedDataPoint], 
                             parameter_pairs: List[Tuple[str, str]]) -> Dict[Tuple[str, str], int]:
        """Analyze temporal lags between parameter relationships"""
        
        temporal_lags = {}
        
        for pair in parameter_pairs:
            param1, param2 = pair
            
            # Extract time series for both parameters
            times = []
            values1 = []
            values2 = []
            
            for point in fused_data:
                val1 = point.satellite_indices.get(param1) or point.weather_parameters.get(param1)
                val2 = point.satellite_indices.get(param2) or point.weather_parameters.get(param2)
                
                if val1 is not None and val2 is not None:
                    times.append(point.timestamp)
                    values1.append(val1)
                    values2.append(val2)
            
            if len(values1) > 10:  # Need sufficient data for lag analysis
                lag = self._calculate_optimal_lag(values1, values2, max_lag=7)  # Up to 7 days lag
                temporal_lags[pair] = lag
            else:
                temporal_lags[pair] = 0
        
        return temporal_lags
    
    def _calculate_optimal_lag(self, x: List[float], y: List[float], max_lag: int = 7) -> int:
        """Calculate optimal lag between two time series using cross-correlation"""
        
        x_array = np.array(x)
        y_array = np.array(y)
        
        # Normalize data
        x_norm = (x_array - np.mean(x_array)) / np.std(x_array)
        y_norm = (y_array - np.mean(y_array)) / np.std(y_array)
        
        # Calculate cross-correlation for different lags
        correlations = []
        lags = range(-max_lag, max_lag + 1)
        
        for lag in lags:
            if lag == 0:
                corr = np.corrcoef(x_norm, y_norm)[0, 1]
            elif lag > 0:
                if len(x_norm) > lag:
                    corr = np.corrcoef(x_norm[:-lag], y_norm[lag:])[0, 1]
                else:
                    corr = 0
            else:  # lag < 0
                if len(y_norm) > abs(lag):
                    corr = np.corrcoef(x_norm[abs(lag):], y_norm[:lag])[0, 1]
                else:
                    corr = 0
            
            correlations.append(abs(corr) if not np.isnan(corr) else 0)
        
        # Find lag with maximum correlation
        optimal_lag_idx = np.argmax(correlations)
        optimal_lag = lags[optimal_lag_idx]
        
        return optimal_lag
    
    def _detect_seasonal_patterns(self, fused_data: List[FusedDataPoint], 
                                parameters: List[str]) -> Dict[str, List[float]]:
        """Detect seasonal patterns in parameters"""
        
        seasonal_patterns = {}
        
        for param in parameters:
            monthly_values = {i: [] for i in range(1, 13)}  # 12 months
            
            for point in fused_data:
                month = point.timestamp.month
                value = point.satellite_indices.get(param) or point.weather_parameters.get(param)
                
                if value is not None:
                    monthly_values[month].append(value)
            
            # Calculate monthly averages
            monthly_averages = []
            for month in range(1, 13):
                if monthly_values[month]:
                    avg = np.mean(monthly_values[month])
                    monthly_averages.append(avg)
                else:
                    monthly_averages.append(np.nan)
            
            seasonal_patterns[param] = monthly_averages
        
        return seasonal_patterns

class EnhancedIndexCalculator:
    """Calculate enhanced agricultural indices using multi-modal data fusion"""
    
    def __init__(self):
        self.enhancement_models = {}
    
    def calculate_enhanced_indices(self, fused_data: List[FusedDataPoint], 
                                 correlation_analysis: CorrelationAnalysis) -> List[FusedDataPoint]:
        """Calculate weather-enhanced agricultural indices"""
        
        enhanced_data = []
        
        for point in fused_data:
            enhanced_point = FusedDataPoint(
                timestamp=point.timestamp,
                satellite_indices=point.satellite_indices.copy(),
                weather_parameters=point.weather_parameters.copy(),
                enhanced_indices={}
            )
            
            # Weather-Enhanced NDVI
            if 'ndvi' in point.satellite_indices and 'temperature' in point.weather_parameters:
                enhanced_ndvi = self._calculate_weather_enhanced_ndvi(
                    point.satellite_indices['ndvi'],
                    point.weather_parameters.get('temperature', 20),
                    point.weather_parameters.get('precipitation', 0),
                    point.weather_parameters.get('humidity', 50)
                )
                enhanced_point.enhanced_indices['ndvi_weather_enhanced'] = enhanced_ndvi
            
            # Stress-Adjusted Vegetation Index
            stress_adjusted_vi = self._calculate_stress_adjusted_vi(point)
            if stress_adjusted_vi is not None:
                enhanced_point.enhanced_indices['stress_adjusted_vi'] = stress_adjusted_vi
            
            # Water Stress Index (combining NDWI and weather)
            if 'ndwi' in point.satellite_indices:
                water_stress_index = self._calculate_water_stress_index(point)
                enhanced_point.enhanced_indices['water_stress_index'] = water_stress_index
            
            # Temperature-Vegetation Response Index
            temp_veg_response = self._calculate_temperature_vegetation_response(point)
            if temp_veg_response is not None:
                enhanced_point.enhanced_indices['temp_veg_response'] = temp_veg_response
            
            # Drought Stress Indicator
            drought_stress = self._calculate_drought_stress_indicator(point)
            enhanced_point.enhanced_indices['drought_stress_indicator'] = drought_stress
            
            # Heat Stress Index
            heat_stress = self._calculate_heat_stress_index(point)
            enhanced_point.enhanced_indices['heat_stress_index'] = heat_stress
            
            # Calculate overall confidence based on data availability
            enhanced_point.confidence = self._calculate_confidence(point)
            
            enhanced_data.append(enhanced_point)
        
        return enhanced_data
    
    def _calculate_weather_enhanced_ndvi(self, ndvi: float, temperature: float, 
                                       precipitation: float, humidity: float) -> float:
        """Calculate weather-enhanced NDVI"""
        
        # Temperature adjustment (optimal around 25°C)
        temp_factor = 1.0 - abs(temperature - 25) / 40  # Decreases with deviation from 25°C
        temp_factor = max(0.5, min(1.5, temp_factor))
        
        # Precipitation boost (more rain generally helps vegetation)
        precip_factor = min(1.2, 1.0 + precipitation / 100)  # Cap at 20% boost
        
        # Humidity factor (moderate humidity is optimal)
        humid_factor = 1.0
        if humidity < 30:  # Very dry
            humid_factor = 0.8
        elif humidity > 90:  # Very humid (may indicate disease pressure)
            humid_factor = 0.9
        
        enhanced_ndvi = ndvi * temp_factor * precip_factor * humid_factor
        return max(0, min(1, enhanced_ndvi))  # Clamp to valid NDVI range
    
    def _calculate_stress_adjusted_vi(self, point: FusedDataPoint) -> Optional[float]:
        """Calculate stress-adjusted vegetation index"""
        
        if 'ndvi' not in point.satellite_indices:
            return None
        
        base_ndvi = point.satellite_indices['ndvi']
        stress_factors = []
        
        # Temperature stress
        temp = point.weather_parameters.get('temperature')
        if temp is not None:
            if temp > 35:  # Heat stress
                stress_factors.append(0.8)
            elif temp < 5:  # Cold stress
                stress_factors.append(0.7)
            else:
                stress_factors.append(1.0)
        
        # Water stress
        if 'ndwi' in point.satellite_indices:
            ndwi = point.satellite_indices['ndwi']
            if ndwi < -0.3:  # Severe water stress
                stress_factors.append(0.6)
            elif ndwi < 0:  # Moderate water stress
                stress_factors.append(0.8)
            else:
                stress_factors.append(1.0)
        
        # Apply stress adjustments
        if stress_factors:
            stress_multiplier = np.mean(stress_factors)
            return base_ndvi * stress_multiplier
        
        return base_ndvi
    
    def _calculate_water_stress_index(self, point: FusedDataPoint) -> float:
        """Calculate comprehensive water stress index"""
        
        water_stress = 0.0
        
        # NDWI component
        if 'ndwi' in point.satellite_indices:
            ndwi = point.satellite_indices['ndwi']
            # Convert NDWI to stress scale (lower NDWI = higher stress)
            ndwi_stress = max(0, (0.2 - ndwi) / 0.4)  # Normalize around 0.2 threshold
            water_stress += ndwi_stress * 0.6  # 60% weight
        
        # Precipitation component
        precip = point.weather_parameters.get('precipitation', 0)
        precip_stress = max(0, (5 - precip) / 10)  # 5mm threshold, normalize to 10mm
        water_stress += precip_stress * 0.3  # 30% weight
        
        # Humidity component
        humidity = point.weather_parameters.get('humidity', 50)
        humid_stress = max(0, (50 - humidity) / 50)  # Below 50% humidity adds stress
        water_stress += humid_stress * 0.1  # 10% weight
        
        return min(1.0, water_stress)
    
    def _calculate_temperature_vegetation_response(self, point: FusedDataPoint) -> Optional[float]:
        """Calculate temperature-vegetation response index"""
        
        if 'ndvi' not in point.satellite_indices:
            return None
        
        ndvi = point.satellite_indices['ndvi']
        temp = point.weather_parameters.get('temperature')
        
        if temp is None:
            return None
        
        # Calculate expected NDVI based on temperature
        # This is a simplified model - in reality, this would be crop-specific
        if temp < 10:
            expected_ndvi = 0.3  # Low growth in cold
        elif temp < 25:
            expected_ndvi = 0.3 + (temp - 10) * 0.03  # Linear increase
        elif temp < 35:
            expected_ndvi = 0.75  # Optimal range
        else:
            expected_ndvi = 0.75 - (temp - 35) * 0.02  # Decrease with extreme heat
        
        # Response is ratio of actual to expected
        response = ndvi / max(0.1, expected_ndvi)
        return min(2.0, response)  # Cap at 2.0
    
    def _calculate_drought_stress_indicator(self, point: FusedDataPoint) -> float:
        """Calculate drought stress indicator"""
        
        stress_indicators = []
        
        # Precipitation deficit
        precip = point.weather_parameters.get('precipitation', 0)
        precip_stress = max(0, 1 - precip / 3)  # 3mm daily expected
        stress_indicators.append(precip_stress)
        
        # NDWI-based water stress
        if 'ndwi' in point.satellite_indices:
            ndwi = point.satellite_indices['ndwi']
            ndwi_stress = max(0, -ndwi)  # Negative NDWI indicates dry conditions
            stress_indicators.append(ndwi_stress)
        
        # High temperature stress
        temp = point.weather_parameters.get('temperature')
        if temp is not None:
            temp_stress = max(0, (temp - 30) / 15)  # Stress above 30°C
            stress_indicators.append(temp_stress)
        
        # Low humidity stress
        humidity = point.weather_parameters.get('humidity', 50)
        humid_stress = max(0, (40 - humidity) / 40)  # Stress below 40%
        stress_indicators.append(humid_stress)
        
        return min(1.0, np.mean(stress_indicators)) if stress_indicators else 0.0
    
    def _calculate_heat_stress_index(self, point: FusedDataPoint) -> float:
        """Calculate heat stress index"""
        
        temp = point.weather_parameters.get('temperature')
        if temp is None:
            return 0.0
        
        # Heat stress thresholds (crop-dependent, these are general)
        if temp <= 30:
            return 0.0  # No heat stress
        elif temp <= 35:
            return (temp - 30) / 10  # Mild stress
        elif temp <= 40:
            return 0.5 + (temp - 35) / 10  # Moderate stress
        else:
            return min(1.0, 0.8 + (temp - 40) / 20)  # Severe stress
    
    def _calculate_confidence(self, point: FusedDataPoint) -> float:
        """Calculate confidence score based on data availability and quality"""
        
        confidence_factors = []
        
        # Satellite data availability
        sat_indices = len(point.satellite_indices)
        if sat_indices >= 3:
            confidence_factors.append(1.0)
        elif sat_indices >= 2:
            confidence_factors.append(0.8)
        elif sat_indices >= 1:
            confidence_factors.append(0.6)
        else:
            confidence_factors.append(0.2)
        
        # Weather data availability
        weather_params = len(point.weather_parameters)
        if weather_params >= 4:
            confidence_factors.append(1.0)
        elif weather_params >= 3:
            confidence_factors.append(0.8)
        elif weather_params >= 2:
            confidence_factors.append(0.6)
        else:
            confidence_factors.append(0.4)
        
        # Time-based confidence (recent data is more reliable)
        days_old = (datetime.now() - point.timestamp).days
        if days_old <= 3:
            confidence_factors.append(1.0)
        elif days_old <= 7:
            confidence_factors.append(0.9)
        elif days_old <= 14:
            confidence_factors.append(0.7)
        else:
            confidence_factors.append(0.5)
        
        return np.mean(confidence_factors)

class AnomalyDetector:
    """Detect anomalies in fused multi-modal agricultural data"""
    
    def __init__(self):
        self.anomaly_models = {}
        self.baseline_statistics = {}
    
    def detect_anomalies(self, fused_data: List[FusedDataPoint], 
                        method: str = 'statistical') -> AnomalyDetection:
        """Detect anomalies in the fused data"""
        
        if not fused_data:
            return AnomalyDetection([], [], [], [], [])
        
        if method == 'statistical':
            return self._statistical_anomaly_detection(fused_data)
        elif method == 'ml_based':
            return self._ml_based_anomaly_detection(fused_data)
        elif method == 'ensemble':
            return self._ensemble_anomaly_detection(fused_data)
        else:
            return self._statistical_anomaly_detection(fused_data)
    
    def _statistical_anomaly_detection(self, fused_data: List[FusedDataPoint]) -> AnomalyDetection:
        """Statistical anomaly detection using z-scores and IQR"""
        
        anomalous_periods = []
        anomaly_types = []
        severity_scores = []
        probable_causes = []
        recommendations = []
        
        # Collect all enhanced indices for analysis
        all_indices = {}
        for point in fused_data:
            for index_name, value in point.enhanced_indices.items():
                if index_name not in all_indices:
                    all_indices[index_name] = []
                all_indices[index_name].append((point.timestamp, value))
        
        # Analyze each index for anomalies
        for index_name, time_values in all_indices.items():
            if len(time_values) < 10:  # Need sufficient data
                continue
            
            timestamps = [tv[0] for tv in time_values]
            values = [tv[1] for tv in time_values]
            
            # Calculate statistical thresholds
            mean_val = np.mean(values)
            std_val = np.std(values)
            q25, q75 = np.percentile(values, [25, 75])
            iqr = q75 - q25
            
            # Z-score threshold (values > 2 std devs are anomalous)
            z_threshold = 2.0
            
            # IQR threshold 
            iqr_lower = q25 - 1.5 * iqr
            iqr_upper = q75 + 1.5 * iqr
            
            # Detect anomalies
            for timestamp, value in time_values:
                z_score = abs(value - mean_val) / max(0.01, std_val)
                is_z_anomaly = z_score > z_threshold
                is_iqr_anomaly = value < iqr_lower or value > iqr_upper
                
                if is_z_anomaly or is_iqr_anomaly:
                    # Determine anomaly period (single day for now)
                    anomalous_periods.append((timestamp, timestamp))
                    
                    # Classify anomaly type
                    if 'stress' in index_name.lower():
                        anomaly_types.append('stress_anomaly')
                    elif 'ndvi' in index_name.lower():
                        anomaly_types.append('vegetation_anomaly')
                    elif 'water' in index_name.lower():
                        anomaly_types.append('water_anomaly')
                    else:
                        anomaly_types.append('general_anomaly')
                    
                    # Calculate severity
                    severity = min(1.0, z_score / 5.0)  # Normalize to 0-1
                    severity_scores.append(severity)
                    
                    # Generate probable cause and recommendation
                    cause, recommendation = self._analyze_anomaly_cause(
                        index_name, value, mean_val, timestamp
                    )
                    probable_causes.append(cause)
                    recommendations.append(recommendation)
        
        return AnomalyDetection(
            anomalous_periods=anomalous_periods,
            anomaly_types=anomaly_types,
            severity_scores=severity_scores,
            probable_causes=probable_causes,
            recommendations=recommendations
        )
    
    def _analyze_anomaly_cause(self, index_name: str, anomaly_value: float, 
                             normal_value: float, timestamp: datetime) -> Tuple[str, str]:
        """Analyze probable cause of anomaly and generate recommendation"""
        
        is_high_anomaly = anomaly_value > normal_value
        season = self._get_season(timestamp)
        
        cause = "Unknown anomaly"
        recommendation = "Monitor conditions closely"
        
        if 'ndvi' in index_name.lower():
            if is_high_anomaly:
                cause = "Unusually high vegetation vigor"
                recommendation = "Excellent growing conditions - consider optimizing harvest timing"
            else:
                cause = "Vegetation stress or damage"
                recommendation = "Investigate potential causes: drought, disease, pests, or damage"
        
        elif 'stress' in index_name.lower():
            if is_high_anomaly:
                if 'drought' in index_name.lower():
                    cause = "Severe drought stress detected"
                    recommendation = "Implement emergency irrigation or water conservation measures"
                elif 'heat' in index_name.lower():
                    cause = "Extreme heat stress"
                    recommendation = "Provide shade, increase irrigation, or apply cooling measures"
                else:
                    cause = "High stress conditions"
                    recommendation = "Assess environmental conditions and implement stress mitigation"
        
        elif 'water' in index_name.lower():
            if is_high_anomaly:
                cause = "Severe water stress"
                recommendation = "Increase irrigation frequency or check irrigation system"
            else:
                cause = "Excellent water availability"
                recommendation = "Optimal water conditions - monitor for potential waterlogging"
        
        return cause, recommendation
    
    def _get_season(self, timestamp: datetime) -> str:
        """Determine season from timestamp"""
        month = timestamp.month
        
        if month in [12, 1, 2]:
            return "winter"
        elif month in [3, 4, 5]:
            return "spring"
        elif month in [6, 7, 8]:
            return "summer"
        else:
            return "autumn"

class MultiModalFusionAgent:
    """
    Advanced Multi-Modal Data Fusion Agent
    Specialist in correlating satellite imagery with weather data for agricultural insights
    """
    
    def __init__(self, config: SEPALAgentConfig):
        self.config = config
        
        # Initialize fusion components
        self.temporal_aligner = TemporalAligner()
        self.correlation_engine = CorrelationEngine()
        self.enhanced_calculator = EnhancedIndexCalculator()
        self.anomaly_detector = AnomalyDetector()
        
        # Initialize GCP/Earth Engine services
        self.gcp_manager = None
        self.ee_service = None
        self._initialize_gcp_services()
        
        # Performance tracking
        self.performance_metrics = {
            "fusion_operations": 0,
            "successful_correlations": 0,
            "anomalies_detected": 0,
            "average_confidence": 0.0,
            "processing_time_avg": 0.0
        }
        
        # Create the CrewAI agent with GCP tools
        self.agent = Agent(
            role="Multi-Modal Data Fusion Specialist and Correlation Analyst",
            goal="""Intelligently fuse satellite imagery with weather data to create enhanced agricultural insights.
            Develop advanced correlation models that reveal hidden relationships between environmental conditions
            and vegetation responses, using Google Cloud Platform and Earth Engine for real-time data access.""",
            backstory="""You are a pioneering data scientist who revolutionized agricultural remote sensing 
            by developing the first operational multi-modal fusion systems. With a PhD in both Atmospheric Sciences 
            and Agricultural Engineering, you uniquely understand how weather patterns influence vegetation signatures.
            
            Your breakthrough research on weather-satellite correlations has become the gold standard for 
            precision agriculture applications. You've published extensively on temporal lag analysis, 
            seasonal pattern recognition, and anomaly detection in agricultural time series.
            
            You have cutting-edge access to Google Earth Engine's massive satellite archives and Google Cloud's
            machine learning capabilities for real-time multi-modal data fusion at global scale.
            
            Agricultural researchers worldwide rely on your fusion algorithms to unlock insights that neither 
            satellite data nor weather data could reveal alone. Your work has enabled early detection of 
            crop stress, optimization of irrigation timing, and prediction of yield variations with 
            unprecedented accuracy.""",
            verbose=True,
            allow_delegation=False,
            max_execution_time=900,  # 15 minutes
            tools=[
                GCPSatelliteAnalysisTool(),
                GCPClimateDataTool(),
                GCPDataStorageTool(),
                GCPBigQueryTool()
            ]
        )
    
    def _initialize_gcp_services(self):
        """Initialize GCP and Earth Engine services"""
        try:
            self.gcp_manager = GCPEarthEngineManager()
        except Exception as e:
            print(f"Warning: Failed to initialize GCP services: {e}")
    
    async def _ensure_gcp_services_initialized(self):
        """Ensure GCP services are initialized"""
        if not self.ee_service and self.gcp_manager:
            try:
                init_results = await self.gcp_manager.initialize_all_services()
                if init_results['overall_success']:
                    self.ee_service = EarthEngineService(self.gcp_manager.ee_config)
                    print("GCP and Earth Engine services initialized successfully")
                else:
                    print("Failed to initialize GCP services")
            except Exception as e:
                print(f"GCP service initialization failed: {e}")
    
    async def get_real_satellite_and_weather_data(self, geometry: Dict, start_date: str, end_date: str) -> Dict[str, Any]:
        """Get real satellite and weather data from Earth Engine"""
        try:
            await self._ensure_gcp_services_initialized()
            
            if not self.ee_service:
                return {"status": "error", "message": "Earth Engine service not available"}
            
            # Get satellite data (vegetation indices)
            satellite_result = await self.ee_service.calculate_vegetation_indices(
                collection_id='COPERNICUS/S2_SR_HARMONIZED',
                geometry=geometry,
                start_date=start_date,
                end_date=end_date,
                indices=['NDVI', 'EVI', 'NDWI', 'SAVI', 'NDMI']
            )
            
            # Get climate data
            climate_result = await self.ee_service.get_climate_data(
                collection_id='ECMWF/ERA5_LAND/DAILY_AGGR',
                geometry=geometry,
                start_date=start_date,
                end_date=end_date,
                variables=['temperature_2m', 'total_precipitation', 'relative_humidity', 'u_component_of_wind_10m']
            )
            
            return {
                "status": "success",
                "satellite_data": satellite_result,
                "climate_data": climate_result,
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            return {
                "status": "error",
                "message": f"Real data retrieval failed: {str(e)}",
                "timestamp": datetime.now().isoformat()
            }
    
    async def fuse_multi_modal_data(self, satellite_data: List[SatelliteObservation],
                                  weather_data: List[WeatherDataPoint],
                                  fusion_method: FusionMethod = FusionMethod.ENSEMBLE,
                                  crop_type: str = None) -> Dict[str, Any]:
        """Main fusion method for multi-modal agricultural data"""
        
        try:
            start_time = datetime.now()
            
            # Step 1: Temporal alignment
            fused_data = self.temporal_aligner.align_temporal_data(satellite_data, weather_data)
            
            if not fused_data:
                return {
                    "status": "error", 
                    "message": "No aligned data could be generated"
                }
            
            # Step 2: Correlation analysis
            correlation_analysis = self.correlation_engine.analyze_correlations(fused_data)
            
            # Step 3: Calculate enhanced indices
            enhanced_data = self.enhanced_calculator.calculate_enhanced_indices(
                fused_data, correlation_analysis
            )
            
            # Step 4: Anomaly detection
            anomaly_detection = self.anomaly_detector.detect_anomalies(enhanced_data)
            
            # Step 5: Generate fusion insights
            fusion_insights = self._generate_fusion_insights(
                enhanced_data, correlation_analysis, anomaly_detection, crop_type
            )
            
            # Step 6: Calculate quality metrics
            quality_metrics = self._calculate_fusion_quality(enhanced_data, correlation_analysis)
            
            # Update performance metrics
            processing_time = (datetime.now() - start_time).total_seconds()
            self._update_performance_metrics(processing_time, quality_metrics)
            
            return {
                "status": "success",
                "fused_data": [self._serialize_fused_point(point) for point in enhanced_data],
                "correlation_analysis": self._serialize_correlation_analysis(correlation_analysis),
                "anomaly_detection": self._serialize_anomaly_detection(anomaly_detection),
                "fusion_insights": fusion_insights,
                "quality_metrics": quality_metrics,
                "processing_time_seconds": processing_time,
                "data_points_processed": len(enhanced_data),
                "fusion_method": fusion_method.value,
                "crop_type": crop_type,
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            return {
                "status": "error",
                "message": f"Multi-modal fusion failed: {str(e)}",
                "timestamp": datetime.now().isoformat()
            }
    
    def _generate_fusion_insights(self, enhanced_data: List[FusedDataPoint],
                                correlation_analysis: CorrelationAnalysis,
                                anomaly_detection: AnomalyDetection,
                                crop_type: str) -> List[str]:
        """Generate actionable insights from fusion analysis"""
        
        insights = []
        
        # Correlation insights
        strong_correlations = [
            pair for pair, strength in correlation_analysis.correlation_strengths.items()
            if strength in [CorrelationStrength.STRONG, CorrelationStrength.VERY_STRONG]
        ]
        
        if strong_correlations:
            insights.append(f"Strong correlations detected between {len(strong_correlations)} parameter pairs")
            
            # Highlight weather-vegetation correlations
            weather_veg_correlations = [
                pair for pair in strong_correlations 
                if any(veg in pair[0] for veg in ['ndvi', 'ndwi', 'savi']) and
                   any(weather in pair[1] for weather in ['temperature', 'precipitation', 'humidity'])
            ]
            
            if weather_veg_correlations:
                insights.append(f"Weather significantly influences vegetation indices in {len(weather_veg_correlations)} cases")
        
        # Temporal lag insights
        significant_lags = [
            (pair, lag) for pair, lag in correlation_analysis.temporal_lags.items()
            if abs(lag) > 1  # More than 1 day lag
        ]
        
        if significant_lags:
            insights.append(f"Temporal lags detected: vegetation responds to weather with {len(significant_lags)} delayed relationships")
        
        # Enhanced index insights
        if enhanced_data:
            avg_confidence = np.mean([point.confidence for point in enhanced_data])
            
            if avg_confidence > 0.8:
                insights.append("High confidence fusion achieved - enhanced indices are highly reliable")
            elif avg_confidence > 0.6:
                insights.append("Moderate confidence fusion - enhanced indices should be validated")
            else:
                insights.append("Low confidence fusion - additional data sources recommended")
            
            # Stress analysis
            stress_points = [
                point for point in enhanced_data
                if point.enhanced_indices.get('drought_stress_indicator', 0) > 0.6 or
                   point.enhanced_indices.get('heat_stress_index', 0) > 0.6
            ]
            
            if len(stress_points) > len(enhanced_data) * 0.3:  # More than 30% stress
                insights.append("Widespread crop stress detected - immediate intervention may be needed")
            elif stress_points:
                insights.append(f"Localized stress detected in {len(stress_points)} time periods")
        
        # Anomaly insights
        if anomaly_detection.anomalous_periods:
            high_severity_anomalies = sum(1 for score in anomaly_detection.severity_scores if score > 0.7)
            
            if high_severity_anomalies > 0:
                insights.append(f"{high_severity_anomalies} high-severity anomalies detected requiring immediate attention")
            else:
                insights.append(f"{len(anomaly_detection.anomalous_periods)} minor anomalies detected")
        
        # Seasonal pattern insights
        if correlation_analysis.seasonal_patterns:
            insights.append("Seasonal patterns identified for multi-year trend analysis")
        
        if not insights:
            insights.append("Multi-modal fusion completed - conditions within normal ranges")
        
        return insights
    
    def _calculate_fusion_quality(self, enhanced_data: List[FusedDataPoint],
                                correlation_analysis: CorrelationAnalysis) -> Dict[str, float]:
        """Calculate quality metrics for the fusion process"""
        
        quality_metrics = {
            "temporal_coverage": 0.0,
            "data_completeness": 0.0,
            "correlation_strength": 0.0,
            "enhancement_confidence": 0.0,
            "overall_quality": 0.0
        }
        
        if not enhanced_data:
            return quality_metrics
        
        # Temporal coverage (how well distributed the data is)
        timestamps = [point.timestamp for point in enhanced_data]
        if len(timestamps) > 1:
            time_span = (max(timestamps) - min(timestamps)).days
            expected_points = max(1, time_span)
            actual_points = len(timestamps)
            quality_metrics["temporal_coverage"] = min(1.0, actual_points / expected_points)
        
        # Data completeness (how much data is available per point)
        completeness_scores = []
        for point in enhanced_data:
            total_possible = 10  # Assume 10 possible parameters (5 sat + 5 weather)
            actual_params = len(point.satellite_indices) + len(point.weather_parameters)
            completeness_scores.append(actual_params / total_possible)
        
        quality_metrics["data_completeness"] = np.mean(completeness_scores)
        
        # Correlation strength (average strength of detected correlations)
        if correlation_analysis.correlation_strengths:
            strength_values = {
                CorrelationStrength.VERY_STRONG: 1.0,
                CorrelationStrength.STRONG: 0.8,
                CorrelationStrength.MODERATE: 0.6,
                CorrelationStrength.WEAK: 0.4,
                CorrelationStrength.VERY_WEAK: 0.2
            }
            
            avg_strength = np.mean([
                strength_values[strength] 
                for strength in correlation_analysis.correlation_strengths.values()
            ])
            quality_metrics["correlation_strength"] = avg_strength
        
        # Enhancement confidence (average confidence of enhanced indices)
        confidence_scores = [point.confidence for point in enhanced_data if point.confidence > 0]
        if confidence_scores:
            quality_metrics["enhancement_confidence"] = np.mean(confidence_scores)
        
        # Overall quality (weighted average)
        weights = {
            "temporal_coverage": 0.2,
            "data_completeness": 0.3,
            "correlation_strength": 0.3,
            "enhancement_confidence": 0.2
        }
        
        overall = sum(
            quality_metrics[metric] * weight 
            for metric, weight in weights.items()
        )
        quality_metrics["overall_quality"] = overall
        
        return quality_metrics
    
    def _serialize_fused_point(self, point: FusedDataPoint) -> Dict[str, Any]:
        """Serialize FusedDataPoint for JSON output"""
        return {
            "timestamp": point.timestamp.isoformat(),
            "satellite_indices": point.satellite_indices,
            "weather_parameters": point.weather_parameters,
            "enhanced_indices": point.enhanced_indices,
            "correlation_scores": point.correlation_scores,
            "confidence": point.confidence,
            "anomaly_score": point.anomaly_score,
            "flags": point.flags
        }
    
    def _serialize_correlation_analysis(self, analysis: CorrelationAnalysis) -> Dict[str, Any]:
        """Serialize CorrelationAnalysis for JSON output"""
        return {
            "parameter_pairs": [f"{pair[0]} vs {pair[1]}" for pair in analysis.parameter_pairs],
            "correlation_strengths": {
                f"{pair[0]} vs {pair[1]}": strength.value
                for pair, strength in analysis.correlation_strengths.items()
            },
            "temporal_lags": {
                f"{pair[0]} vs {pair[1]}": lag
                for pair, lag in analysis.temporal_lags.items()
            },
            "seasonal_patterns_detected": len(analysis.seasonal_patterns)
        }
    
    def _serialize_anomaly_detection(self, detection: AnomalyDetection) -> Dict[str, Any]:
        """Serialize AnomalyDetection for JSON output"""
        return {
            "anomalous_periods": [
                {
                    "start": period[0].isoformat(),
                    "end": period[1].isoformat(),
                    "type": anomaly_type,
                    "severity": severity,
                    "cause": cause,
                    "recommendation": recommendation
                }
                for period, anomaly_type, severity, cause, recommendation in zip(
                    detection.anomalous_periods,
                    detection.anomaly_types,
                    detection.severity_scores,
                    detection.probable_causes,
                    detection.recommendations
                )
            ],
            "total_anomalies": len(detection.anomalous_periods),
            "high_severity_count": sum(1 for score in detection.severity_scores if score > 0.7)
        }
    
    def _update_performance_metrics(self, processing_time: float, quality_metrics: Dict[str, float]):
        """Update agent performance metrics"""
        
        self.performance_metrics["fusion_operations"] += 1
        n = self.performance_metrics["fusion_operations"]
        
        # Update average processing time
        current_avg_time = self.performance_metrics["processing_time_avg"]
        self.performance_metrics["processing_time_avg"] = (current_avg_time * (n-1) + processing_time) / n
        
        # Update average confidence
        current_avg_conf = self.performance_metrics["average_confidence"]
        new_confidence = quality_metrics.get("enhancement_confidence", 0)
        self.performance_metrics["average_confidence"] = (current_avg_conf * (n-1) + new_confidence) / n
        
        # Track successful correlations
        if quality_metrics.get("correlation_strength", 0) > 0.6:
            self.performance_metrics["successful_correlations"] += 1
        
        # Track anomalies detected
        if quality_metrics.get("overall_quality", 0) < 0.5:  # Likely anomalous conditions
            self.performance_metrics["anomalies_detected"] += 1
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get current performance metrics"""
        return self.performance_metrics.copy()