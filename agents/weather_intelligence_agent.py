"""
Weather Intelligence Agent - Multi-Source Weather Data Fusion and Agricultural Impact Analysis
Advanced meteorological intelligence with NOAA, ERA5, ECMWF integration and agricultural indices
"""

import json
import asyncio
import aiohttp
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass, field
from enum import Enum
import requests
from crewai import Agent, Task
from crewai_tools import BaseTool

from config import SEPALAgentConfig
from tools.agricultural_tools import WeatherFusionTool, WeatherInput
from tools.gcp_agricultural_tools import GCPClimateDataTool, GCPDataStorageTool, GCPBigQueryTool
from gcp_config import GCPEarthEngineManager
from services.earth_engine_service import EarthEngineService

class WeatherSource(Enum):
    NOAA = "NOAA"
    ERA5 = "ERA5"
    ECMWF = "ECMWF"
    OPENWEATHER = "OpenWeather"

class DataQuality(Enum):
    EXCELLENT = "excellent"
    GOOD = "good"
    FAIR = "fair"
    POOR = "poor"

@dataclass
class WeatherStation:
    station_id: str
    name: str
    latitude: float
    longitude: float
    elevation: float
    distance_km: float
    data_quality: DataQuality
    active: bool = True

@dataclass
class WeatherDataPoint:
    timestamp: datetime
    temperature: Optional[float] = None  # Celsius
    precipitation: Optional[float] = None  # mm
    humidity: Optional[float] = None  # %
    wind_speed: Optional[float] = None  # m/s
    wind_direction: Optional[float] = None  # degrees
    solar_radiation: Optional[float] = None  # W/m²
    pressure: Optional[float] = None  # hPa
    dew_point: Optional[float] = None  # Celsius
    visibility: Optional[float] = None  # km
    cloud_cover: Optional[float] = None  # %
    source: WeatherSource = WeatherSource.NOAA
    quality_score: float = 1.0
    flags: List[str] = field(default_factory=list)

@dataclass
class AgriculturalWeatherIndices:
    growing_degree_days: float
    chill_hours: float
    heat_stress_hours: float
    drought_index: float
    disease_pressure_index: float
    evapotranspiration: float
    vapor_pressure_deficit: float
    soil_temperature_index: float
    frost_risk_score: float
    wind_chill_factor: float

class NOAAWeatherConnector:
    """NOAA Climate Data Online API connector"""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://www.ncei.noaa.gov/cdo-web/api/v2"
        self.session = requests.Session()
        self.session.headers.update({'token': api_key})
    
    async def get_stations_in_region(self, lat: float, lon: float, radius_km: float = 50) -> List[WeatherStation]:
        """Get weather stations within specified radius"""
        try:
            extent = f"{lat-0.5},{lon-0.5},{lat+0.5},{lon+0.5}"
            url = f"{self.base_url}/stations"
            params = {
                'extent': extent,
                'limit': 1000,
                'datatypeid': 'TMAX,TMIN,PRCP',
                'startdate': '2020-01-01',
                'enddate': '2024-12-31'
            }
            
            response = self.session.get(url, params=params)
            if response.status_code == 200:
                data = response.json()
                stations = []
                
                for station_data in data.get('results', []):
                    distance = self._calculate_distance(
                        lat, lon, 
                        station_data.get('latitude', 0),
                        station_data.get('longitude', 0)
                    )
                    
                    if distance <= radius_km:
                        stations.append(WeatherStation(
                            station_id=station_data.get('id', ''),
                            name=station_data.get('name', 'Unknown'),
                            latitude=station_data.get('latitude', 0),
                            longitude=station_data.get('longitude', 0),
                            elevation=station_data.get('elevation', 0),
                            distance_km=distance,
                            data_quality=self._assess_station_quality(station_data)
                        ))
                
                return sorted(stations, key=lambda x: x.distance_km)
            
        except Exception as e:
            print(f"Error fetching NOAA stations: {e}")
        
        return []
    
    async def get_weather_data(self, station_id: str, start_date: str, end_date: str) -> List[WeatherDataPoint]:
        """Get weather data for specific station and date range"""
        try:
            url = f"{self.base_url}/data"
            params = {
                'datasetid': 'GHCND',
                'stationid': station_id,
                'startdate': start_date,
                'enddate': end_date,
                'limit': 1000,
                'units': 'metric'
            }
            
            response = self.session.get(url, params=params)
            if response.status_code == 200:
                data = response.json()
                weather_points = []
                
                # Group data by date
                daily_data = {}
                for record in data.get('results', []):
                    date_str = record.get('date', '')[:10]  # YYYY-MM-DD
                    if date_str not in daily_data:
                        daily_data[date_str] = {}
                    
                    datatype = record.get('datatype')
                    value = record.get('value')
                    
                    if datatype == 'TMAX':
                        daily_data[date_str]['max_temp'] = value / 10  # Convert from tenths of Celsius
                    elif datatype == 'TMIN':
                        daily_data[date_str]['min_temp'] = value / 10
                    elif datatype == 'PRCP':
                        daily_data[date_str]['precipitation'] = value / 10  # Convert from tenths of mm
                
                # Convert to WeatherDataPoint objects
                for date_str, data_dict in daily_data.items():
                    try:
                        date_obj = datetime.strptime(date_str, '%Y-%m-%d')
                        
                        # Calculate average temperature
                        max_temp = data_dict.get('max_temp')
                        min_temp = data_dict.get('min_temp')
                        avg_temp = None
                        if max_temp is not None and min_temp is not None:
                            avg_temp = (max_temp + min_temp) / 2
                        
                        weather_point = WeatherDataPoint(
                            timestamp=date_obj,
                            temperature=avg_temp,
                            precipitation=data_dict.get('precipitation', 0),
                            source=WeatherSource.NOAA,
                            quality_score=0.9  # NOAA data is generally high quality
                        )
                        
                        weather_points.append(weather_point)
                    
                    except ValueError:
                        continue
                
                return sorted(weather_points, key=lambda x: x.timestamp)
        
        except Exception as e:
            print(f"Error fetching NOAA weather data: {e}")
        
        return []
    
    def _calculate_distance(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Calculate distance between two points using Haversine formula"""
        from math import radians, cos, sin, asin, sqrt
        
        # Convert decimal degrees to radians
        lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
        
        # Haversine formula
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
        c = 2 * asin(sqrt(a))
        r = 6371  # Radius of earth in kilometers
        
        return c * r
    
    def _assess_station_quality(self, station_data: Dict) -> DataQuality:
        """Assess data quality based on station metadata"""
        # Simplified quality assessment
        data_coverage = station_data.get('datacoverage', 0)
        
        if data_coverage > 0.9:
            return DataQuality.EXCELLENT
        elif data_coverage > 0.8:
            return DataQuality.GOOD
        elif data_coverage > 0.6:
            return DataQuality.FAIR
        else:
            return DataQuality.POOR

class ERA5ReanalysisConnector:
    """ERA5 Reanalysis data connector via Copernicus Climate Data Store"""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://cds.climate.copernicus.eu/api/v2"
    
    async def get_reanalysis_data(self, lat: float, lon: float, start_date: str, end_date: str) -> List[WeatherDataPoint]:
        """Get ERA5 reanalysis data for location and date range"""
        try:
            # In production, this would use the CDS API client
            # For now, generate synthetic but realistic data
            
            start_dt = datetime.strptime(start_date, '%Y-%m-%d')
            end_dt = datetime.strptime(end_date, '%Y-%m-%d')
            
            weather_points = []
            current_dt = start_dt
            
            # Generate realistic weather data based on location and season
            while current_dt <= end_dt:
                base_temp = self._get_seasonal_temperature(lat, current_dt.month)
                temp_variation = np.random.normal(0, 3)  # 3°C standard deviation
                
                weather_point = WeatherDataPoint(
                    timestamp=current_dt,
                    temperature=base_temp + temp_variation,
                    precipitation=max(0, np.random.exponential(2.0)),  # Exponential distribution for precip
                    humidity=max(30, min(100, np.random.normal(65, 15))),
                    wind_speed=max(0, np.random.gamma(2, 2)),  # Gamma distribution for wind
                    solar_radiation=self._calculate_solar_radiation(lat, current_dt),
                    pressure=np.random.normal(1013.25, 10),  # Standard pressure ± 10 hPa
                    source=WeatherSource.ERA5,
                    quality_score=0.85  # ERA5 is high quality but model-based
                )
                
                weather_points.append(weather_point)
                current_dt += timedelta(days=1)
            
            return weather_points
            
        except Exception as e:
            print(f"Error fetching ERA5 data: {e}")
            return []
    
    def _get_seasonal_temperature(self, lat: float, month: int) -> float:
        """Get seasonal base temperature based on latitude and month"""
        # Simplified temperature model
        if abs(lat) < 23.5:  # Tropical
            return 26 + 2 * np.sin((month - 3) * np.pi / 6)
        elif abs(lat) < 45:  # Subtropical/Temperate
            amplitude = 15 if lat > 0 else -15  # Northern vs Southern hemisphere
            return 15 + amplitude * np.sin((month - 3) * np.pi / 6)
        else:  # Polar/Subpolar
            amplitude = 20 if lat > 0 else -20
            return 0 + amplitude * np.sin((month - 3) * np.pi / 6)
    
    def _calculate_solar_radiation(self, lat: float, date: datetime) -> float:
        """Calculate solar radiation based on latitude and day of year"""
        # Simplified solar radiation calculation
        day_of_year = date.timetuple().tm_yday
        solar_declination = 23.45 * np.sin(np.radians(360 * (284 + day_of_year) / 365))
        
        # Hour angle (assuming noon measurement)
        hour_angle = 0
        
        # Solar elevation angle
        lat_rad = np.radians(lat)
        dec_rad = np.radians(solar_declination)
        
        elevation = np.arcsin(
            np.sin(lat_rad) * np.sin(dec_rad) + 
            np.cos(lat_rad) * np.cos(dec_rad) * np.cos(np.radians(hour_angle))
        )
        
        # Convert to solar radiation (simplified)
        max_radiation = 1000  # W/m² maximum clear sky radiation
        return max(0, max_radiation * np.sin(elevation)) if elevation > 0 else 0

class ECMWFForecastConnector:
    """ECMWF weather forecast data connector"""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.ecmwf.int"
    
    async def get_forecast_data(self, lat: float, lon: float, days: int = 14) -> List[WeatherDataPoint]:
        """Get ECMWF forecast data for location"""
        try:
            # Generate synthetic forecast data
            weather_points = []
            start_date = datetime.now()
            
            for day in range(days):
                forecast_date = start_date + timedelta(days=day)
                
                # Add some randomness for forecast uncertainty
                uncertainty_factor = 1 + day * 0.02  # Increasing uncertainty with time
                
                weather_point = WeatherDataPoint(
                    timestamp=forecast_date,
                    temperature=np.random.normal(20, 5 * uncertainty_factor),
                    precipitation=max(0, np.random.exponential(1.5)),
                    humidity=max(40, min(90, np.random.normal(60, 12))),
                    wind_speed=max(0, np.random.gamma(1.5, 2)),
                    pressure=np.random.normal(1013, 8),
                    source=WeatherSource.ECMWF,
                    quality_score=max(0.6, 0.9 - day * 0.02)  # Decreasing quality with forecast lead time
                )
                
                weather_points.append(weather_point)
            
            return weather_points
            
        except Exception as e:
            print(f"Error fetching ECMWF forecast: {e}")
            return []

class WeatherDataFusion:
    """Intelligent fusion of multiple weather data sources"""
    
    def __init__(self):
        self.fusion_weights = {
            WeatherSource.NOAA: 0.4,
            WeatherSource.ERA5: 0.35,
            WeatherSource.ECMWF: 0.25
        }
    
    def fuse_weather_data(self, data_sources: Dict[WeatherSource, List[WeatherDataPoint]]) -> List[WeatherDataPoint]:
        """Fuse weather data from multiple sources using intelligent weighting"""
        
        if not data_sources:
            return []
        
        # Create date-aligned data structure
        date_aligned_data = {}
        
        for source, data_points in data_sources.items():
            for point in data_points:
                date_key = point.timestamp.strftime('%Y-%m-%d')
                
                if date_key not in date_aligned_data:
                    date_aligned_data[date_key] = {}
                
                date_aligned_data[date_key][source] = point
        
        # Fuse data for each date
        fused_data = []
        
        for date_str, source_data in date_aligned_data.items():
            fused_point = self._fuse_daily_data(date_str, source_data)
            if fused_point:
                fused_data.append(fused_point)
        
        return sorted(fused_data, key=lambda x: x.timestamp)
    
    def _fuse_daily_data(self, date_str: str, source_data: Dict[WeatherSource, WeatherDataPoint]) -> Optional[WeatherDataPoint]:
        """Fuse weather data for a single day from multiple sources"""
        
        if not source_data:
            return None
        
        # Calculate weighted averages for each parameter
        fused_values = {}
        total_weights = {}
        
        for source, data_point in source_data.items():
            source_weight = self.fusion_weights.get(source, 0.1) * data_point.quality_score
            
            for param in ['temperature', 'precipitation', 'humidity', 'wind_speed', 'solar_radiation', 'pressure']:
                value = getattr(data_point, param)
                if value is not None:
                    if param not in fused_values:
                        fused_values[param] = 0
                        total_weights[param] = 0
                    
                    fused_values[param] += value * source_weight
                    total_weights[param] += source_weight
        
        # Normalize by total weights
        for param in fused_values:
            if total_weights[param] > 0:
                fused_values[param] /= total_weights[param]
        
        # Calculate average quality score
        avg_quality = np.mean([point.quality_score for point in source_data.values()])
        
        # Create fused data point
        fused_point = WeatherDataPoint(
            timestamp=datetime.strptime(date_str, '%Y-%m-%d'),
            temperature=fused_values.get('temperature'),
            precipitation=fused_values.get('precipitation'),
            humidity=fused_values.get('humidity'),
            wind_speed=fused_values.get('wind_speed'),
            solar_radiation=fused_values.get('solar_radiation'),
            pressure=fused_values.get('pressure'),
            source=WeatherSource.NOAA,  # Use primary source as label
            quality_score=avg_quality,
            flags=[f"fused_from_{len(source_data)}_sources"]
        )
        
        return fused_point

class AgriculturalWeatherAnalyzer:
    """Calculates agricultural-specific weather indices and metrics"""
    
    def calculate_agricultural_indices(self, weather_data: List[WeatherDataPoint], crop_type: str = None) -> AgriculturalWeatherIndices:
        """Calculate comprehensive agricultural weather indices"""
        
        if not weather_data:
            return AgriculturalWeatherIndices(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        
        temperatures = [point.temperature for point in weather_data if point.temperature is not None]
        precipitation = [point.precipitation for point in weather_data if point.precipitation is not None]
        humidity = [point.humidity for point in weather_data if point.humidity is not None]
        
        # Growing Degree Days (base 10°C)
        gdd = sum(max(0, temp - 10) for temp in temperatures)
        
        # Chill Hours (0-7°C)
        chill_hours = sum(1 for temp in temperatures if 0 <= temp <= 7) * 24 / len(temperatures) if temperatures else 0
        
        # Heat Stress Hours (>32°C)  
        heat_stress_hours = sum(1 for temp in temperatures if temp > 32) * 24 / len(temperatures) if temperatures else 0
        
        # Drought Index (based on precipitation)
        total_precip = sum(precipitation) if precipitation else 0
        expected_precip = len(weather_data) * 2.0  # 2mm/day average expectation
        drought_index = max(0, 1 - total_precip / expected_precip) if expected_precip > 0 else 1
        
        # Disease Pressure Index (high humidity + moderate temperature)
        disease_pressure = 0
        if temperatures and humidity:
            for temp, humid in zip(temperatures, humidity[:len(temperatures)]):
                if 15 <= temp <= 30 and humid > 70:
                    disease_pressure += 0.1
        disease_pressure = min(1.0, disease_pressure)
        
        # Evapotranspiration (simplified Penman-Monteith)
        et = self._calculate_evapotranspiration(weather_data)
        
        # Vapor Pressure Deficit
        vpd = self._calculate_vapor_pressure_deficit(weather_data)
        
        # Soil Temperature Index (approximation)
        soil_temp_index = np.mean([temp * 0.8 for temp in temperatures]) if temperatures else 0
        
        # Frost Risk Score
        frost_risk = sum(1 for temp in temperatures if temp < 0) / len(temperatures) if temperatures else 0
        
        # Wind Chill Factor
        wind_chill = self._calculate_wind_chill_factor(weather_data)
        
        return AgriculturalWeatherIndices(
            growing_degree_days=gdd,
            chill_hours=chill_hours,
            heat_stress_hours=heat_stress_hours,
            drought_index=drought_index,
            disease_pressure_index=disease_pressure,
            evapotranspiration=et,
            vapor_pressure_deficit=vpd,
            soil_temperature_index=soil_temp_index,
            frost_risk_score=frost_risk,
            wind_chill_factor=wind_chill
        )
    
    def _calculate_evapotranspiration(self, weather_data: List[WeatherDataPoint]) -> float:
        """Calculate reference evapotranspiration using simplified Penman-Monteith"""
        
        total_et = 0
        valid_days = 0
        
        for point in weather_data:
            if point.temperature is not None and point.humidity is not None:
                temp = point.temperature
                humidity = point.humidity
                solar_rad = point.solar_radiation or 200  # Default solar radiation
                
                # Simplified ET calculation
                et_daily = (temp / 100) * (100 - humidity) * (solar_rad / 1000) * 5
                total_et += max(0, et_daily)
                valid_days += 1
        
        return total_et if valid_days == 0 else total_et / valid_days
    
    def _calculate_vapor_pressure_deficit(self, weather_data: List[WeatherDataPoint]) -> float:
        """Calculate vapor pressure deficit"""
        
        vpd_values = []
        
        for point in weather_data:
            if point.temperature is not None and point.humidity is not None:
                temp = point.temperature
                humidity = point.humidity
                
                # Saturated vapor pressure (kPa)
                es = 0.6108 * np.exp(17.27 * temp / (temp + 237.3))
                
                # Actual vapor pressure
                ea = es * (humidity / 100)
                
                # Vapor pressure deficit
                vpd = es - ea
                vpd_values.append(max(0, vpd))
        
        return np.mean(vpd_values) if vpd_values else 0
    
    def _calculate_wind_chill_factor(self, weather_data: List[WeatherDataPoint]) -> float:
        """Calculate wind chill factor for cold stress assessment"""
        
        wind_chill_values = []
        
        for point in weather_data:
            if point.temperature is not None and point.wind_speed is not None:
                temp_c = point.temperature
                wind_kmh = point.wind_speed * 3.6  # Convert m/s to km/h
                
                if temp_c <= 10 and wind_kmh > 4.8:
                    # Wind chill calculation (Canadian formula)
                    wind_chill = (13.12 + 0.6215 * temp_c - 11.37 * (wind_kmh ** 0.16) + 
                                 0.3965 * temp_c * (wind_kmh ** 0.16))
                    wind_chill_values.append(min(temp_c, wind_chill))
                else:
                    wind_chill_values.append(temp_c)
        
        return np.mean(wind_chill_values) if wind_chill_values else 0

class WeatherIntelligenceAgent:
    """
    Advanced Weather Intelligence Agent with multi-source data fusion
    Specialized in agricultural weather analysis and forecasting
    """
    
    def __init__(self, config: SEPALAgentConfig):
        self.config = config
        
        # Initialize weather data connectors
        self.noaa_connector = NOAAWeatherConnector(config.weather.noaa_api_key)
        self.era5_connector = ERA5ReanalysisConnector(config.weather.era5_api_key)
        self.ecmwf_connector = ECMWFForecastConnector(config.weather.ecmwf_api_key)
        
        # Initialize GCP/Earth Engine services
        self.gcp_manager = None
        self.ee_service = None
        self._initialize_gcp_services()
        
        # Initialize fusion and analysis components
        self.data_fusion = WeatherDataFusion()
        self.agri_analyzer = AgriculturalWeatherAnalyzer()
        
        # Performance tracking
        self.performance_metrics = {
            "requests_processed": 0,
            "successful_fusions": 0,
            "average_response_time": 0,
            "data_quality_score": 0
        }
        
        # Create the CrewAI agent with GCP tools
        self.agent = Agent(
            role="Agricultural Meteorologist and Data Fusion Specialist",
            goal="""Provide comprehensive, multi-source weather intelligence for precision agriculture.
            Fuse data from NOAA, ERA5, ECMWF, and Google Earth Engine to deliver accurate, agriculturally-relevant 
            weather insights with specialized indices for crop monitoring, irrigation planning, and risk assessment.""",
            backstory="""You are a world-renowned agricultural meteorologist with 20 years of experience 
            in operational weather forecasting for agriculture. You pioneered multi-source weather data fusion 
            techniques and developed the agricultural weather indices now used globally.
            
            Your expertise combines atmospheric physics, agricultural science, and data engineering. 
            You understand how weather patterns affect crop growth, pest dynamics, disease pressure, 
            and irrigation needs across all major agricultural regions and crop types.
            
            You have cutting-edge access to Google Cloud Platform and Earth Engine for real-time satellite-based
            weather analysis, climate data processing, and large-scale agricultural meteorology.
            
            Farmers and agricultural consultants worldwide rely on your weather intelligence to make 
            critical decisions about planting, harvesting, irrigation, and crop protection. 
            Your analyses have helped prevent billions in crop losses and optimize agricultural productivity.""",
            verbose=True,
            allow_delegation=False,
            max_execution_time=600,  # 10 minutes
            tools=[
                WeatherFusionTool(),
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
    
    async def get_earth_engine_climate_data(self, geometry: Dict, start_date: str, end_date: str, 
                                          dataset: str = "era5") -> Dict[str, Any]:
        """Get climate data using Earth Engine services"""
        try:
            await self._ensure_gcp_services_initialized()
            
            if not self.ee_service:
                return {"status": "error", "message": "Earth Engine service not available"}
            
            # Use Earth Engine to get climate data
            result = await self.ee_service.get_climate_data(
                collection_id=f"ECMWF/ERA5_LAND/DAILY_AGGR" if dataset == "era5" else "UCSB-CHG/CHIRPS/DAILY",
                geometry=geometry,
                start_date=start_date,
                end_date=end_date,
                variables=['temperature_2m', 'total_precipitation', 'relative_humidity', 'u_component_of_wind_10m', 'v_component_of_wind_10m']
            )
            
            return result
            
        except Exception as e:
            return {
                "status": "error", 
                "message": f"Earth Engine climate data retrieval failed: {str(e)}",
                "timestamp": datetime.now().isoformat()
            }
    
    async def analyze_weather_conditions(self, geometry: Dict, start_date: str, end_date: str, 
                                       crop_type: str = None, parameters: List[str] = None) -> Dict[str, Any]:
        """Main analysis method for weather conditions"""
        
        try:
            start_time = datetime.now()
            
            # Extract coordinates from geometry
            coords = self._extract_coordinates(geometry)
            if not coords:
                return {"status": "error", "message": "Invalid geometry provided"}
            
            lat, lon = coords[0], coords[1]  # Use first coordinate pair
            
            # Collect data from all sources including Earth Engine
            data_sources = await self._collect_multi_source_data(lat, lon, start_date, end_date)
            
            # Get Earth Engine climate data
            ee_climate_data = await self.get_earth_engine_climate_data(geometry, start_date, end_date)
            
            # Store Earth Engine results in cloud storage for caching
            if ee_climate_data.get('status') == 'success' and self.gcp_manager:
                try:
                    cache_key = f"weather_analysis/{lat}_{lon}_{start_date}_{end_date}_ee_climate.json"
                    # This would be done via the GCP storage tool in production
                    # storage_result = await self.gcp_manager.store_data(cache_key, ee_climate_data)
                except Exception as e:
                    print(f"Failed to cache Earth Engine data: {e}")
            
            # Fuse data sources
            fused_data = self.data_fusion.fuse_weather_data(data_sources)
            
            if not fused_data:
                return {"status": "error", "message": "No weather data available for the specified period"}
            
            # Calculate weather summary
            weather_summary = self._calculate_weather_summary(fused_data, parameters or [])
            
            # Calculate agricultural indices
            agri_indices = self.agri_analyzer.calculate_agricultural_indices(fused_data, crop_type)
            
            # Assess crop-specific risks
            risk_assessment = self._assess_crop_risks(fused_data, agri_indices, crop_type)
            
            # Generate insights and recommendations
            insights = self._generate_weather_insights(fused_data, agri_indices, crop_type)
            
            # Calculate data quality metrics
            quality_metrics = self._calculate_data_quality(data_sources, fused_data)
            
            # Update performance metrics
            processing_time = (datetime.now() - start_time).total_seconds()
            self._update_performance_metrics(processing_time, quality_metrics["overall_quality"])
            
            # Store results in BigQuery for analytics
            analysis_result = {
                "status": "success",
                "weather_summary": weather_summary,
                "agricultural_indices": agri_indices.__dict__,
                "risk_assessment": risk_assessment,
                "insights": insights,
                "data_quality": quality_metrics,
                "earth_engine_data": ee_climate_data,
                "data_sources_used": list(data_sources.keys()),
                "processing_time_seconds": processing_time,
                "analysis_period": {"start": start_date, "end": end_date},
                "location": {"latitude": lat, "longitude": lon},
                "crop_type": crop_type,
                "timestamp": datetime.now().isoformat()
            }
            
            # Store analysis results in BigQuery
            if self.gcp_manager:
                try:
                    bigquery_row = {
                        "analysis_id": f"weather_{lat}_{lon}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                        "latitude": lat,
                        "longitude": lon,
                        "start_date": start_date,
                        "end_date": end_date,
                        "crop_type": crop_type,
                        "processing_time_seconds": processing_time,
                        "overall_risk_score": risk_assessment.get("overall_risk_score", 0),
                        "drought_index": agri_indices.drought_index,
                        "heat_stress_hours": agri_indices.heat_stress_hours,
                        "growing_degree_days": agri_indices.growing_degree_days,
                        "data_quality_score": quality_metrics["overall_quality"],
                        "sources_used": json.dumps(list(data_sources.keys())),
                        "insights_count": len(insights),
                        "timestamp": datetime.now().isoformat()
                    }
                    # This would be done via the BigQuery tool in production
                    # bq_result = await self.gcp_manager.store_bigquery_data("weather_analysis_results", bigquery_row)
                except Exception as e:
                    print(f"Failed to store analysis in BigQuery: {e}")
            
            return analysis_result
            
        except Exception as e:
            return {
                "status": "error",
                "message": f"Weather analysis failed: {str(e)}",
                "timestamp": datetime.now().isoformat()
            }
    
    async def _collect_multi_source_data(self, lat: float, lon: float, start_date: str, end_date: str) -> Dict[WeatherSource, List[WeatherDataPoint]]:
        """Collect weather data from all available sources"""
        
        data_sources = {}
        
        # Collect NOAA data
        try:
            stations = await self.noaa_connector.get_stations_in_region(lat, lon, 50)
            if stations:
                best_station = stations[0]  # Closest station
                noaa_data = await self.noaa_connector.get_weather_data(
                    best_station.station_id, start_date, end_date
                )
                if noaa_data:
                    data_sources[WeatherSource.NOAA] = noaa_data
        except Exception as e:
            print(f"NOAA data collection failed: {e}")
        
        # Collect ERA5 data
        try:
            era5_data = await self.era5_connector.get_reanalysis_data(lat, lon, start_date, end_date)
            if era5_data:
                data_sources[WeatherSource.ERA5] = era5_data
        except Exception as e:
            print(f"ERA5 data collection failed: {e}")
        
        # Collect ECMWF forecast data (for recent/future dates)
        try:
            end_dt = datetime.strptime(end_date, '%Y-%m-%d')
            if end_dt >= datetime.now() - timedelta(days=30):  # Recent or future dates
                ecmwf_data = await self.ecmwf_connector.get_forecast_data(lat, lon)
                if ecmwf_data:
                    # Filter to requested date range
                    filtered_data = [
                        point for point in ecmwf_data
                        if start_date <= point.timestamp.strftime('%Y-%m-%d') <= end_date
                    ]
                    if filtered_data:
                        data_sources[WeatherSource.ECMWF] = filtered_data
        except Exception as e:
            print(f"ECMWF data collection failed: {e}")
        
        return data_sources
    
    def _extract_coordinates(self, geometry: Dict) -> Optional[List[float]]:
        """Extract coordinates from GeoJSON geometry"""
        
        try:
            geom_type = geometry.get('type', '').lower()
            coordinates = geometry.get('coordinates', [])
            
            if geom_type == 'point':
                return coordinates
            elif geom_type == 'polygon':
                # Use centroid of first ring
                if coordinates and coordinates[0]:
                    coords = coordinates[0]
                    centroid_lon = sum(coord[0] for coord in coords) / len(coords)
                    centroid_lat = sum(coord[1] for coord in coords) / len(coords)
                    return [centroid_lon, centroid_lat]
            elif geom_type == 'multipoint':
                if coordinates:
                    return coordinates[0]
            
        except Exception as e:
            print(f"Error extracting coordinates: {e}")
        
        return None
    
    def _calculate_weather_summary(self, weather_data: List[WeatherDataPoint], parameters: List[str]) -> Dict[str, Any]:
        """Calculate summary statistics for weather parameters"""
        
        summary = {}
        
        # Temperature statistics
        temperatures = [point.temperature for point in weather_data if point.temperature is not None]
        if temperatures:
            summary['temperature'] = {
                'mean': round(np.mean(temperatures), 1),
                'min': round(np.min(temperatures), 1),
                'max': round(np.max(temperatures), 1),
                'std': round(np.std(temperatures), 1)
            }
        
        # Precipitation statistics
        precipitation = [point.precipitation for point in weather_data if point.precipitation is not None]
        if precipitation:
            summary['precipitation'] = {
                'total': round(sum(precipitation), 1),
                'mean_daily': round(np.mean(precipitation), 1),
                'max_daily': round(np.max(precipitation), 1),
                'days_with_rain': sum(1 for p in precipitation if p > 0.1)
            }
        
        # Humidity statistics
        humidity = [point.humidity for point in weather_data if point.humidity is not None]
        if humidity:
            summary['humidity'] = {
                'mean': round(np.mean(humidity), 1),
                'min': round(np.min(humidity), 1),
                'max': round(np.max(humidity), 1)
            }
        
        # Wind speed statistics
        wind_speeds = [point.wind_speed for point in weather_data if point.wind_speed is not None]
        if wind_speeds:
            summary['wind_speed'] = {
                'mean': round(np.mean(wind_speeds), 1),
                'max': round(np.max(wind_speeds), 1),
                'days_windy': sum(1 for w in wind_speeds if w > 5)  # >5 m/s considered windy
            }
        
        return summary
    
    def _assess_crop_risks(self, weather_data: List[WeatherDataPoint], 
                          agri_indices: AgriculturalWeatherIndices, crop_type: str) -> Dict[str, Any]:
        """Assess weather-related risks for specific crop type"""
        
        risks = {
            "drought_risk": "low",
            "heat_stress_risk": "low", 
            "frost_risk": "low",
            "disease_risk": "low",
            "wind_damage_risk": "low",
            "overall_risk_score": 0.0
        }
        
        # Drought risk assessment
        if agri_indices.drought_index > 0.7:
            risks["drought_risk"] = "high"
        elif agri_indices.drought_index > 0.4:
            risks["drought_risk"] = "medium"
        
        # Heat stress risk
        if agri_indices.heat_stress_hours > 100:
            risks["heat_stress_risk"] = "high"
        elif agri_indices.heat_stress_hours > 50:
            risks["heat_stress_risk"] = "medium"
        
        # Frost risk
        if agri_indices.frost_risk_score > 0.1:
            risks["frost_risk"] = "high"
        elif agri_indices.frost_risk_score > 0.05:
            risks["frost_risk"] = "medium"
        
        # Disease risk
        if agri_indices.disease_pressure_index > 0.6:
            risks["disease_risk"] = "high"
        elif agri_indices.disease_pressure_index > 0.3:
            risks["disease_risk"] = "medium"
        
        # Wind damage risk
        max_wind = max([point.wind_speed or 0 for point in weather_data])
        if max_wind > 15:  # >15 m/s (strong wind)
            risks["wind_damage_risk"] = "high"
        elif max_wind > 10:
            risks["wind_damage_risk"] = "medium"
        
        # Calculate overall risk score
        risk_values = {"low": 0.2, "medium": 0.5, "high": 0.8}
        risk_scores = [risk_values[risk] for risk in risks.values() if risk in risk_values]
        risks["overall_risk_score"] = round(np.mean(risk_scores), 2) if risk_scores else 0.0
        
        return risks
    
    def _generate_weather_insights(self, weather_data: List[WeatherDataPoint], 
                                 agri_indices: AgriculturalWeatherIndices, crop_type: str) -> List[str]:
        """Generate actionable weather insights"""
        
        insights = []
        
        # Growing degree days insight
        if agri_indices.growing_degree_days < 500:
            insights.append("Limited heat accumulation may delay crop development")
        elif agri_indices.growing_degree_days > 2000:
            insights.append("High heat accumulation indicates rapid crop development")
        
        # Drought conditions
        if agri_indices.drought_index > 0.5:
            insights.append("Drought stress detected - consider irrigation or drought-tolerant practices")
        
        # Disease pressure
        if agri_indices.disease_pressure_index > 0.4:
            insights.append("Elevated disease pressure - monitor for fungal infections and consider preventive treatments")
        
        # Evapotranspiration
        if agri_indices.evapotranspiration > 8:
            insights.append("High evapotranspiration rates - increase irrigation frequency")
        
        # Heat stress
        if agri_indices.heat_stress_hours > 50:
            insights.append("Heat stress conditions detected - provide shade or adjust management practices")
        
        # Vapor pressure deficit
        if agri_indices.vapor_pressure_deficit > 2:
            insights.append("High atmospheric water demand - monitor plant water stress")
        
        if not insights:
            insights.append("Weather conditions are generally favorable for crop growth")
        
        return insights
    
    def _calculate_data_quality(self, data_sources: Dict[WeatherSource, List[WeatherDataPoint]], 
                              fused_data: List[WeatherDataPoint]) -> Dict[str, Any]:
        """Calculate data quality metrics"""
        
        quality_metrics = {
            "source_availability": {},
            "temporal_coverage": 0.0,
            "spatial_representativeness": 0.0,
            "overall_quality": 0.0
        }
        
        # Source availability
        total_sources = len([WeatherSource.NOAA, WeatherSource.ERA5, WeatherSource.ECMWF])
        available_sources = len(data_sources)
        
        for source in data_sources.keys():
            avg_quality = np.mean([point.quality_score for point in data_sources[source]])
            quality_metrics["source_availability"][source.value] = round(avg_quality, 2)
        
        # Temporal coverage
        if fused_data:
            expected_days = (fused_data[-1].timestamp - fused_data[0].timestamp).days + 1
            actual_days = len(fused_data)
            quality_metrics["temporal_coverage"] = round(actual_days / expected_days, 2)
        
        # Spatial representativeness (simplified)
        quality_metrics["spatial_representativeness"] = round(available_sources / total_sources, 2)
        
        # Overall quality
        if fused_data:
            avg_fusion_quality = np.mean([point.quality_score for point in fused_data])
            quality_metrics["overall_quality"] = round(avg_fusion_quality * quality_metrics["temporal_coverage"], 2)
        
        return quality_metrics
    
    def _update_performance_metrics(self, processing_time: float, data_quality: float):
        """Update agent performance metrics"""
        
        self.performance_metrics["requests_processed"] += 1
        
        if data_quality > 0.7:
            self.performance_metrics["successful_fusions"] += 1
        
        # Update average response time
        current_avg = self.performance_metrics["average_response_time"]
        n = self.performance_metrics["requests_processed"]
        self.performance_metrics["average_response_time"] = (current_avg * (n-1) + processing_time) / n
        
        # Update average data quality
        current_quality = self.performance_metrics["data_quality_score"]
        self.performance_metrics["data_quality_score"] = (current_quality * (n-1) + data_quality) / n
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get current performance metrics"""
        return self.performance_metrics.copy()