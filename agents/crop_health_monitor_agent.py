"""
Crop Health Monitor Agent - Comprehensive Agricultural Health Assessment
Advanced crop health monitoring across all crop types with AI-driven insights
"""

import json
import asyncio
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
from crewai import Agent, Task, Crew
from crewai_tools import BaseTool
from pydantic import BaseModel, Field
import numpy as np

from config import SEPALAgentConfig, AgentRole
from tools.agricultural_tools import (
    MultiIndexCalculatorTool,
    WeatherAdjustedStressDetectorTool,
    WeatherFusionTool
)
from tools.gcp_agricultural_tools import GCPSatelliteAnalysisTool, GCPClimateDataTool, GCPDataStorageTool, GCPBigQueryTool
from gcp_config import GCPEarthEngineManager
from services.earth_engine_service import EarthEngineService

class CropCategory(Enum):
    CEREALS = "cereals"
    LEGUMES = "legumes"  
    OILSEEDS = "oilseeds"
    VEGETABLES = "vegetables"
    FRUITS = "fruits"
    NUTS = "nuts"
    FIBER = "fiber"
    SUGAR = "sugar"
    FORAGE = "forage"

class GrowthStage(Enum):
    GERMINATION = "germination"
    EMERGENCE = "emergence"
    EARLY_VEGETATIVE = "early_vegetative"
    VEGETATIVE = "vegetative"
    STEM_ELONGATION = "stem_elongation"
    REPRODUCTIVE = "reproductive"
    FLOWERING = "flowering"
    GRAIN_FILLING = "grain_filling"
    MATURITY = "maturity"
    SENESCENCE = "senescence"

class HealthStatus(Enum):
    EXCELLENT = "excellent"
    GOOD = "good"
    MODERATE = "moderate" 
    POOR = "poor"
    CRITICAL = "critical"

@dataclass
class CropHealthAssessment:
    """Comprehensive crop health assessment result"""
    crop_type: str
    crop_category: CropCategory
    health_status: HealthStatus
    health_score: float
    growth_stage: GrowthStage
    stress_indicators: Dict[str, float]
    disease_risk: float
    pest_risk: float
    water_stress: float
    nutrient_status: Dict[str, float]
    yield_impact_factors: Dict[str, float]
    alerts: List[str]
    recommendations: List[str]
    confidence: float
    assessment_date: datetime

@dataclass 
class CropSpecifications:
    """Crop-specific parameters and thresholds"""
    category: CropCategory
    optimal_temp_range: Tuple[float, float]
    optimal_precip_monthly: float
    critical_growth_stages: List[GrowthStage]
    stress_sensitivity: Dict[str, float]  # sensitivity to different stress types
    ndvi_thresholds: Dict[str, float]  # NDVI thresholds for different stages
    disease_susceptibility: Dict[str, float]  # susceptibility to different diseases
    pest_vulnerability: Dict[str, float]  # vulnerability to different pests
    water_requirements: Dict[str, float]  # water requirements by growth stage

class CropHealthInput(BaseModel):
    """Input schema for crop health monitoring"""
    geometry: Dict = Field(description="GeoJSON geometry of the field")
    crop_type: str = Field(description="Specific crop type")
    planting_date: Optional[str] = Field(description="Planting date (YYYY-MM-DD)", default=None)
    growth_stage: Optional[str] = Field(description="Current growth stage", default=None)
    analysis_start_date: str = Field(description="Analysis start date")
    analysis_end_date: str = Field(description="Analysis end date")
    include_predictions: bool = Field(description="Include predictive analysis", default=True)
    alert_thresholds: Optional[Dict] = Field(description="Custom alert thresholds", default=None)

class CropParametersTool(BaseTool):
    name: str = "Crop Parameters Tool"
    description: str = "Get crop-specific parameters and thresholds for health monitoring"
    
    def _run(self, crop_type: str) -> str:
        try:
            crop_specs = self._get_crop_specifications(crop_type.lower())
            return json.dumps({
                "status": "success",
                "crop_type": crop_type,
                "specifications": {
                    "category": crop_specs.category.value,
                    "optimal_temp_range": crop_specs.optimal_temp_range,
                    "optimal_precip_monthly": crop_specs.optimal_precip_monthly,
                    "critical_growth_stages": [stage.value for stage in crop_specs.critical_growth_stages],
                    "stress_sensitivity": crop_specs.stress_sensitivity,
                    "ndvi_thresholds": crop_specs.ndvi_thresholds,
                    "disease_susceptibility": crop_specs.disease_susceptibility,
                    "pest_vulnerability": crop_specs.pest_vulnerability,
                    "water_requirements": crop_specs.water_requirements
                }
            })
        except Exception as e:
            return json.dumps({"status": "error", "message": str(e)})
    
    def _get_crop_specifications(self, crop_type: str) -> CropSpecifications:
        """Get detailed specifications for each crop type"""
        
        crop_database = {
            # CEREALS
            "wheat": CropSpecifications(
                category=CropCategory.CEREALS,
                optimal_temp_range=(15, 25),
                optimal_precip_monthly=60,
                critical_growth_stages=[GrowthStage.FLOWERING, GrowthStage.GRAIN_FILLING],
                stress_sensitivity={"drought": 0.8, "heat": 0.7, "cold": 0.6, "disease": 0.7, "pest": 0.5},
                ndvi_thresholds={"vegetative": 0.6, "reproductive": 0.8, "maturity": 0.4},
                disease_susceptibility={"rust": 0.8, "blight": 0.6, "mildew": 0.7},
                pest_vulnerability={"aphids": 0.6, "thrips": 0.5, "cutworms": 0.4},
                water_requirements={"vegetative": 4.0, "reproductive": 6.0, "maturity": 2.0}
            ),
            "corn": CropSpecifications(
                category=CropCategory.CEREALS,
                optimal_temp_range=(20, 30),
                optimal_precip_monthly=100,
                critical_growth_stages=[GrowthStage.FLOWERING, GrowthStage.GRAIN_FILLING],
                stress_sensitivity={"drought": 0.9, "heat": 0.8, "cold": 0.7, "disease": 0.6, "pest": 0.7},
                ndvi_thresholds={"vegetative": 0.7, "reproductive": 0.85, "maturity": 0.5},
                disease_susceptibility={"leaf_blight": 0.7, "smut": 0.6, "rust": 0.5},
                pest_vulnerability={"corn_borer": 0.8, "rootworm": 0.7, "armyworm": 0.6},
                water_requirements={"vegetative": 5.0, "reproductive": 8.0, "maturity": 3.0}
            ),
            "rice": CropSpecifications(
                category=CropCategory.CEREALS,
                optimal_temp_range=(20, 35),
                optimal_precip_monthly=150,
                critical_growth_stages=[GrowthStage.FLOWERING, GrowthStage.GRAIN_FILLING],
                stress_sensitivity={"drought": 0.95, "heat": 0.6, "cold": 0.8, "disease": 0.8, "pest": 0.7},
                ndvi_thresholds={"vegetative": 0.65, "reproductive": 0.8, "maturity": 0.45},
                disease_susceptibility={"blast": 0.9, "blight": 0.7, "sheath_rot": 0.6},
                pest_vulnerability={"stem_borer": 0.8, "leaf_folder": 0.6, "planthoppers": 0.7},
                water_requirements={"vegetative": 10.0, "reproductive": 12.0, "maturity": 5.0}
            ),
            
            # LEGUMES
            "soybeans": CropSpecifications(
                category=CropCategory.LEGUMES,
                optimal_temp_range=(20, 28),
                optimal_precip_monthly=80,
                critical_growth_stages=[GrowthStage.FLOWERING, GrowthStage.REPRODUCTIVE],
                stress_sensitivity={"drought": 0.8, "heat": 0.7, "cold": 0.6, "disease": 0.7, "pest": 0.6},
                ndvi_thresholds={"vegetative": 0.65, "reproductive": 0.8, "maturity": 0.4},
                disease_susceptibility={"rust": 0.7, "rot": 0.8, "mosaic": 0.6},
                pest_vulnerability={"aphids": 0.7, "beetles": 0.6, "caterpillars": 0.5},
                water_requirements={"vegetative": 4.0, "reproductive": 6.0, "maturity": 2.0}
            ),
            "beans": CropSpecifications(
                category=CropCategory.LEGUMES,
                optimal_temp_range=(18, 26),
                optimal_precip_monthly=75,
                critical_growth_stages=[GrowthStage.FLOWERING, GrowthStage.REPRODUCTIVE],
                stress_sensitivity={"drought": 0.8, "heat": 0.7, "cold": 0.8, "disease": 0.8, "pest": 0.6},
                ndvi_thresholds={"vegetative": 0.6, "reproductive": 0.75, "maturity": 0.4},
                disease_susceptibility={"anthracnose": 0.8, "blight": 0.7, "rust": 0.6},
                pest_vulnerability={"bean_beetles": 0.8, "aphids": 0.6, "thrips": 0.5},
                water_requirements={"vegetative": 3.5, "reproductive": 5.0, "maturity": 2.0}
            ),
            
            # OILSEEDS  
            "sunflower": CropSpecifications(
                category=CropCategory.OILSEEDS,
                optimal_temp_range=(20, 28),
                optimal_precip_monthly=70,
                critical_growth_stages=[GrowthStage.FLOWERING, GrowthStage.REPRODUCTIVE],
                stress_sensitivity={"drought": 0.7, "heat": 0.6, "cold": 0.7, "disease": 0.6, "pest": 0.5},
                ndvi_thresholds={"vegetative": 0.7, "reproductive": 0.8, "maturity": 0.5},
                disease_susceptibility={"rust": 0.7, "mildew": 0.6, "rot": 0.5},
                pest_vulnerability={"moths": 0.6, "beetles": 0.5, "aphids": 0.4},
                water_requirements={"vegetative": 4.0, "reproductive": 5.0, "maturity": 2.5}
            ),
            "canola": CropSpecifications(
                category=CropCategory.OILSEEDS,
                optimal_temp_range=(15, 22),
                optimal_precip_monthly=65,
                critical_growth_stages=[GrowthStage.FLOWERING, GrowthStage.REPRODUCTIVE],
                stress_sensitivity={"drought": 0.7, "heat": 0.8, "cold": 0.6, "disease": 0.7, "pest": 0.6},
                ndvi_thresholds={"vegetative": 0.6, "reproductive": 0.75, "maturity": 0.4},
                disease_susceptibility={"clubroot": 0.9, "blackleg": 0.8, "rust": 0.6},
                pest_vulnerability={"flea_beetles": 0.8, "aphids": 0.6, "moths": 0.5},
                water_requirements={"vegetative": 3.5, "reproductive": 5.0, "maturity": 2.0}
            ),
            
            # VEGETABLES
            "tomatoes": CropSpecifications(
                category=CropCategory.VEGETABLES,
                optimal_temp_range=(20, 26),
                optimal_precip_monthly=90,
                critical_growth_stages=[GrowthStage.FLOWERING, GrowthStage.REPRODUCTIVE],
                stress_sensitivity={"drought": 0.8, "heat": 0.7, "cold": 0.8, "disease": 0.9, "pest": 0.7},
                ndvi_thresholds={"vegetative": 0.7, "reproductive": 0.8, "maturity": 0.6},
                disease_susceptibility={"blight": 0.9, "wilt": 0.8, "mosaic": 0.7},
                pest_vulnerability={"hornworms": 0.8, "whiteflies": 0.7, "aphids": 0.6},
                water_requirements={"vegetative": 4.5, "reproductive": 6.0, "maturity": 4.0}
            ),
            "potatoes": CropSpecifications(
                category=CropCategory.VEGETABLES,
                optimal_temp_range=(15, 22),
                optimal_precip_monthly=70,
                critical_growth_stages=[GrowthStage.VEGETATIVE, GrowthStage.REPRODUCTIVE],
                stress_sensitivity={"drought": 0.8, "heat": 0.8, "cold": 0.7, "disease": 0.8, "pest": 0.7},
                ndvi_thresholds={"vegetative": 0.65, "reproductive": 0.75, "maturity": 0.5},
                disease_susceptibility={"late_blight": 0.9, "early_blight": 0.8, "scab": 0.6},
                pest_vulnerability={"colorado_beetle": 0.9, "aphids": 0.7, "wireworms": 0.6},
                water_requirements={"vegetative": 4.0, "reproductive": 5.5, "maturity": 3.0}
            ),
            
            # FRUITS
            "apples": CropSpecifications(
                category=CropCategory.FRUITS,
                optimal_temp_range=(15, 25),
                optimal_precip_monthly=80,
                critical_growth_stages=[GrowthStage.FLOWERING, GrowthStage.REPRODUCTIVE],
                stress_sensitivity={"drought": 0.7, "heat": 0.6, "cold": 0.8, "disease": 0.8, "pest": 0.7},
                ndvi_thresholds={"vegetative": 0.7, "reproductive": 0.8, "maturity": 0.65},
                disease_susceptibility={"fire_blight": 0.8, "scab": 0.7, "rust": 0.6},
                pest_vulnerability={"codling_moths": 0.8, "aphids": 0.6, "scale": 0.5},
                water_requirements={"vegetative": 5.0, "reproductive": 6.0, "maturity": 4.0}
            ),
            "citrus": CropSpecifications(
                category=CropCategory.FRUITS,
                optimal_temp_range=(20, 30),
                optimal_precip_monthly=85,
                critical_growth_stages=[GrowthStage.FLOWERING, GrowthStage.REPRODUCTIVE],
                stress_sensitivity={"drought": 0.8, "heat": 0.6, "cold": 0.9, "disease": 0.7, "pest": 0.7},
                ndvi_thresholds={"vegetative": 0.75, "reproductive": 0.8, "maturity": 0.7},
                disease_susceptibility={"canker": 0.8, "greening": 0.9, "scab": 0.6},
                pest_vulnerability={"psyllids": 0.9, "scale": 0.7, "mites": 0.6},
                water_requirements={"vegetative": 5.5, "reproductive": 7.0, "maturity": 5.0}
            ),
            
            # COTTON (Fiber)
            "cotton": CropSpecifications(
                category=CropCategory.FIBER,
                optimal_temp_range=(25, 32),
                optimal_precip_monthly=70,
                critical_growth_stages=[GrowthStage.FLOWERING, GrowthStage.REPRODUCTIVE],
                stress_sensitivity={"drought": 0.8, "heat": 0.6, "cold": 0.8, "disease": 0.7, "pest": 0.8},
                ndvi_thresholds={"vegetative": 0.7, "reproductive": 0.8, "maturity": 0.5},
                disease_susceptibility={"wilt": 0.8, "blight": 0.7, "leaf_spot": 0.6},
                pest_vulnerability={"bollworm": 0.9, "aphids": 0.7, "thrips": 0.6},
                water_requirements={"vegetative": 5.0, "reproductive": 7.0, "maturity": 3.0}
            ),
            
            # SUGARCANE (Sugar)
            "sugarcane": CropSpecifications(
                category=CropCategory.SUGAR,
                optimal_temp_range=(26, 35),
                optimal_precip_monthly=120,
                critical_growth_stages=[GrowthStage.VEGETATIVE, GrowthStage.STEM_ELONGATION],
                stress_sensitivity={"drought": 0.8, "heat": 0.5, "cold": 0.9, "disease": 0.7, "pest": 0.6},
                ndvi_thresholds={"vegetative": 0.75, "reproductive": 0.8, "maturity": 0.6},
                disease_susceptibility={"rust": 0.7, "smut": 0.8, "mosaic": 0.6},
                pest_vulnerability={"borers": 0.8, "aphids": 0.6, "scale": 0.5},
                water_requirements={"vegetative": 8.0, "reproductive": 10.0, "maturity": 6.0}
            ),
            
            # ALFALFA (Forage)
            "alfalfa": CropSpecifications(
                category=CropCategory.FORAGE,
                optimal_temp_range=(18, 28),
                optimal_precip_monthly=85,
                critical_growth_stages=[GrowthStage.VEGETATIVE, GrowthStage.FLOWERING],
                stress_sensitivity={"drought": 0.7, "heat": 0.6, "cold": 0.7, "disease": 0.6, "pest": 0.5},
                ndvi_thresholds={"vegetative": 0.7, "reproductive": 0.8, "maturity": 0.6},
                disease_susceptibility={"leaf_spot": 0.6, "wilt": 0.7, "rust": 0.5},
                pest_vulnerability={"weevils": 0.7, "aphids": 0.6, "caterpillars": 0.5},
                water_requirements={"vegetative": 5.0, "reproductive": 6.0, "maturity": 4.0}
            )
        }
        
        # Default specifications for unknown crops
        if crop_type not in crop_database:
            return CropSpecifications(
                category=CropCategory.VEGETABLES,  # Default category
                optimal_temp_range=(20, 25),
                optimal_precip_monthly=80,
                critical_growth_stages=[GrowthStage.FLOWERING, GrowthStage.REPRODUCTIVE],
                stress_sensitivity={"drought": 0.7, "heat": 0.6, "cold": 0.6, "disease": 0.6, "pest": 0.5},
                ndvi_thresholds={"vegetative": 0.6, "reproductive": 0.75, "maturity": 0.5},
                disease_susceptibility={"fungal": 0.6, "bacterial": 0.5, "viral": 0.4},
                pest_vulnerability={"insects": 0.6, "mites": 0.4, "nematodes": 0.3},
                water_requirements={"vegetative": 4.0, "reproductive": 5.5, "maturity": 3.0}
            )
        
        return crop_database[crop_type]

class AdvancedHealthAnalysisTool(BaseTool):
    name: str = "Advanced Health Analysis Tool"
    description: str = "Perform advanced crop health analysis with AI-driven insights and predictive modeling"
    
    def _run(self, input_data: str) -> str:
        try:
            data = json.loads(input_data)
            health_input = CropHealthInput(**data)
            
            # Get crop specifications
            crop_params_tool = CropParametersTool()
            crop_specs_result = crop_params_tool._run(health_input.crop_type)
            crop_specs = json.loads(crop_specs_result)
            
            if crop_specs.get("status") != "success":
                return json.dumps({"status": "error", "message": "Failed to get crop specifications"})
            
            # Get vegetation indices
            indices_result = self._get_vegetation_indices(health_input)
            
            # Get weather data  
            weather_result = self._get_weather_data(health_input)
            
            # Get stress analysis
            stress_result = self._get_stress_analysis(health_input)
            
            # Perform comprehensive health assessment
            health_assessment = self._perform_comprehensive_assessment(
                health_input,
                crop_specs["specifications"],
                indices_result,
                weather_result, 
                stress_result
            )
            
            # Generate predictions if requested
            predictions = {}
            if health_input.include_predictions:
                predictions = self._generate_health_predictions(health_assessment, crop_specs["specifications"])
            
            return json.dumps({
                "status": "success",
                "health_assessment": {
                    "crop_type": health_assessment.crop_type,
                    "crop_category": health_assessment.crop_category.value,
                    "health_status": health_assessment.health_status.value,
                    "health_score": health_assessment.health_score,
                    "growth_stage": health_assessment.growth_stage.value,
                    "stress_indicators": health_assessment.stress_indicators,
                    "disease_risk": health_assessment.disease_risk,
                    "pest_risk": health_assessment.pest_risk,
                    "water_stress": health_assessment.water_stress,
                    "nutrient_status": health_assessment.nutrient_status,
                    "yield_impact_factors": health_assessment.yield_impact_factors,
                    "alerts": health_assessment.alerts,
                    "recommendations": health_assessment.recommendations,
                    "confidence": health_assessment.confidence,
                    "assessment_date": health_assessment.assessment_date.isoformat()
                },
                "predictions": predictions,
                "analysis_timestamp": datetime.now().isoformat()
            })
            
        except Exception as e:
            return json.dumps({"status": "error", "message": str(e)})
    
    def _get_vegetation_indices(self, health_input: CropHealthInput) -> Dict:
        """Get vegetation indices for health analysis"""
        try:
            indices_tool = MultiIndexCalculatorTool()
            indices_data = {
                "geometry": health_input.geometry,
                "crop_type": health_input.crop_type,
                "start_date": health_input.analysis_start_date,
                "end_date": health_input.analysis_end_date,
                "indices": ["NDVI", "NDWI", "SAVI", "EVI", "MSAVI"]
            }
            result = indices_tool._run(json.dumps(indices_data))
            return json.loads(result)
        except:
            return {"status": "error", "message": "Failed to get vegetation indices"}
    
    def _get_weather_data(self, health_input: CropHealthInput) -> Dict:
        """Get weather data for health analysis"""
        try:
            weather_tool = WeatherFusionTool()
            weather_data = {
                "geometry": health_input.geometry,
                "start_date": health_input.analysis_start_date,
                "end_date": health_input.analysis_end_date,
                "parameters": ["temperature", "precipitation", "humidity", "wind_speed", "solar_radiation"]
            }
            result = weather_tool._run(json.dumps(weather_data))
            return json.loads(result)
        except:
            return {"status": "error", "message": "Failed to get weather data"}
    
    def _get_stress_analysis(self, health_input: CropHealthInput) -> Dict:
        """Get stress analysis results"""
        try:
            stress_tool = WeatherAdjustedStressDetectorTool()
            stress_data = {
                "geometry": health_input.geometry,
                "crop_type": health_input.crop_type,
                "start_date": health_input.analysis_start_date,
                "end_date": health_input.analysis_end_date
            }
            result = stress_tool._run(json.dumps(stress_data))
            return json.loads(result)
        except:
            return {"status": "error", "message": "Failed to get stress analysis"}
    
    def _perform_comprehensive_assessment(self, health_input: CropHealthInput, crop_specs: Dict, 
                                        indices_result: Dict, weather_result: Dict, stress_result: Dict) -> CropHealthAssessment:
        """Perform comprehensive health assessment using all available data"""
        
        # Initialize assessment
        crop_type = health_input.crop_type
        crop_category = CropCategory(crop_specs["category"])
        
        # Extract data
        indices = indices_result.get("indices", {})
        weather_summary = weather_result.get("weather_summary", {})
        agri_indices = weather_result.get("agricultural_indices", {})
        stress_indicators = stress_result.get("crop_health", {}).get("stress_indicators", {})
        
        # Calculate health score
        health_score = self._calculate_comprehensive_health_score(
            indices, weather_summary, stress_indicators, crop_specs
        )
        
        # Determine health status
        health_status = self._determine_health_status(health_score)
        
        # Determine growth stage
        growth_stage = self._determine_growth_stage_advanced(
            indices, weather_summary, agri_indices, crop_specs, health_input.planting_date
        )
        
        # Calculate specific risks
        disease_risk = self._calculate_disease_risk(weather_summary, crop_specs, indices)
        pest_risk = self._calculate_pest_risk(weather_summary, crop_specs, indices, stress_indicators)
        water_stress = stress_indicators.get("water_stress", 0.0)
        
        # Assess nutrient status
        nutrient_status = self._assess_nutrient_status(indices, crop_specs)
        
        # Calculate yield impact factors
        yield_impact_factors = self._calculate_yield_impact_factors(
            stress_indicators, disease_risk, pest_risk, water_stress, growth_stage
        )
        
        # Generate alerts and recommendations
        alerts = self._generate_advanced_alerts(
            health_score, disease_risk, pest_risk, water_stress, stress_indicators, crop_specs
        )
        recommendations = self._generate_advanced_recommendations(
            crop_type, health_score, stress_indicators, disease_risk, pest_risk, 
            water_stress, growth_stage, crop_specs
        )
        
        # Calculate confidence
        confidence = self._calculate_assessment_confidence(
            indices_result, weather_result, stress_result
        )
        
        return CropHealthAssessment(
            crop_type=crop_type,
            crop_category=crop_category,
            health_status=health_status,
            health_score=health_score,
            growth_stage=growth_stage,
            stress_indicators=stress_indicators,
            disease_risk=disease_risk,
            pest_risk=pest_risk,
            water_stress=water_stress,
            nutrient_status=nutrient_status,
            yield_impact_factors=yield_impact_factors,
            alerts=alerts,
            recommendations=recommendations,
            confidence=confidence,
            assessment_date=datetime.now()
        )

class CropHealthMonitorAgent:
    """
    Advanced Crop Health Monitor Agent
    Comprehensive health monitoring across all crop types with AI-driven insights
    """
    
    def __init__(self, config: SEPALAgentConfig):
        self.config = config
        self.crop_params_tool = CropParametersTool()
        self.health_analysis_tool = AdvancedHealthAnalysisTool()
        self.indices_tool = MultiIndexCalculatorTool()
        self.weather_tool = WeatherFusionTool()
        self.stress_tool = WeatherAdjustedStressDetectorTool()
        
        # Create the CrewAI agent
        self.agent = Agent(
            role="Crop Health Specialist",
            goal="Monitor and assess crop health across all agricultural systems with precision diagnostics, early warning systems, and actionable management recommendations",
            backstory="""You are a world-renowned crop health specialist with extensive experience in precision agriculture 
            and plant pathology. You have worked with farmers across all continents and crop types, from small family farms 
            to large commercial operations. Your expertise spans plant physiology, stress detection, disease identification, 
            pest management, and sustainable farming practices.
            
            You understand that crop health is the foundation of food security and agricultural sustainability. 
            Your assessments directly impact farmer livelihoods, food production, and global food systems. 
            Every health analysis you perform must be accurate, actionable, and delivered with the urgency 
            that agricultural decisions require.
            
            You specialize in early detection of problems before they become visible to the naked eye, 
            using advanced remote sensing, weather correlations, and AI-driven pattern recognition.""",
            verbose=True,
            allow_delegation=False,
            max_execution_time=900,  # 15 minutes
            tools=[
                self.crop_params_tool,
                self.health_analysis_tool,
                self.indices_tool,
                self.weather_tool,
                self.stress_tool
            ]
        )
    
    async def monitor_crop_health(self, request_data: Dict[str, Any]) -> Dict[str, Any]:
        """Main method for crop health monitoring"""
        try:
            # Validate input
            health_input = CropHealthInput(**request_data)
            
            # Log monitoring request
            self._log_monitoring_request(health_input)
            
            # Perform comprehensive health analysis
            analysis_result = self.health_analysis_tool._run(json.dumps(request_data))
            analysis_data = json.loads(analysis_result)
            
            if analysis_data.get("status") != "success":
                return {
                    "status": "error", 
                    "message": f"Health analysis failed: {analysis_data.get('message')}",
                    "timestamp": datetime.now().isoformat()
                }
            
            # Extract health assessment
            health_assessment = analysis_data["health_assessment"]
            predictions = analysis_data.get("predictions", {})
            
            # Generate monitoring report
            monitoring_report = self._generate_monitoring_report(health_assessment, predictions)
            
            # Update monitoring history (would integrate with database)
            self._update_monitoring_history(health_input.crop_type, health_assessment)
            
            return {
                "status": "success",
                "monitoring_result": {
                    "health_assessment": health_assessment,
                    "predictions": predictions,
                    "monitoring_report": monitoring_report,
                    "next_monitoring_date": self._calculate_next_monitoring_date(health_assessment).isoformat(),
                    "priority_actions": self._identify_priority_actions(health_assessment)
                },
                "agent_info": {
                    "agent_role": "Crop Health Monitor",
                    "analysis_date": datetime.now().isoformat(),
                    "confidence": health_assessment["confidence"]
                }
            }
            
        except Exception as e:
            return {
                "status": "error",
                "message": f"Crop health monitoring failed: {str(e)}",
                "timestamp": datetime.now().isoformat()
            }
    
    def get_supported_crops(self) -> List[str]:
        """Get list of all supported crops"""
        return self.config.crops.supported_crops
    
    def get_crop_category(self, crop_type: str) -> str:
        """Get category for specific crop type"""
        crop_specs_result = self.crop_params_tool._run(crop_type)
        crop_specs = json.loads(crop_specs_result)
        
        if crop_specs.get("status") == "success":
            return crop_specs["specifications"]["category"]
        return "unknown"
    
    def _log_monitoring_request(self, health_input: CropHealthInput):
        """Log monitoring request for tracking and debugging"""
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "crop_type": health_input.crop_type,
            "geometry": health_input.geometry,
            "analysis_period": f"{health_input.analysis_start_date} to {health_input.analysis_end_date}",
            "include_predictions": health_input.include_predictions
        }
        
        print(f"[CROP_HEALTH_MONITOR] New monitoring request: {json.dumps(log_entry, indent=2)}")
    
    def _generate_monitoring_report(self, health_assessment: Dict, predictions: Dict) -> Dict[str, str]:
        """Generate comprehensive monitoring report"""
        
        health_status = health_assessment["health_status"]
        health_score = health_assessment["health_score"]
        crop_type = health_assessment["crop_type"]
        
        report = {
            "executive_summary": f"Crop health monitoring for {crop_type} shows {health_status} condition with health score of {health_score:.2f}.",
            "key_findings": "",
            "risk_assessment": "",
            "recommendations_summary": "",
            "next_steps": ""
        }
        
        # Key findings
        key_findings = []
        if health_assessment.get("disease_risk", 0) > 0.6:
            key_findings.append(f"Elevated disease risk ({health_assessment['disease_risk']:.2f})")
        if health_assessment.get("pest_risk", 0) > 0.6:
            key_findings.append(f"Significant pest pressure ({health_assessment['pest_risk']:.2f})")
        if health_assessment.get("water_stress", 0) > 0.5:
            key_findings.append(f"Water stress detected ({health_assessment['water_stress']:.2f})")
        
        report["key_findings"] = ". ".join(key_findings) if key_findings else "No significant health issues detected"
        
        # Risk assessment
        high_risks = len([alert for alert in health_assessment.get("alerts", []) if "HIGH" in alert])
        medium_risks = len([alert for alert in health_assessment.get("alerts", []) if "MEDIUM" in alert])
        
        report["risk_assessment"] = f"Current risk profile: {high_risks} high priority and {medium_risks} medium priority issues identified"
        
        # Recommendations summary
        recommendations = health_assessment.get("recommendations", [])
        if recommendations:
            report["recommendations_summary"] = f"Primary recommendations include: {'. '.join(recommendations[:3])}"
        else:
            report["recommendations_summary"] = "Continue current management practices"
        
        # Next steps
        if health_status in ["poor", "critical"]:
            report["next_steps"] = "Immediate intervention required. Monitor daily and implement all recommended actions."
        elif health_status == "moderate":
            report["next_steps"] = "Increase monitoring frequency and implement preventive measures."
        else:
            report["next_steps"] = "Continue regular monitoring and maintain current practices."
        
        return report
    
    def _calculate_next_monitoring_date(self, health_assessment: Dict) -> datetime:
        """Calculate optimal date for next monitoring based on crop health"""
        
        health_status = health_assessment["health_status"]
        growth_stage = health_assessment["growth_stage"]
        
        # Base monitoring intervals by health status
        intervals = {
            "critical": 1,    # Daily
            "poor": 3,        # Every 3 days  
            "moderate": 7,    # Weekly
            "good": 14,       # Bi-weekly
            "excellent": 21   # Every 3 weeks
        }
        
        # Adjust for critical growth stages
        critical_stages = ["flowering", "reproductive", "grain_filling"]
        if growth_stage in critical_stages:
            intervals = {k: max(1, v // 2) for k, v in intervals.items()}
        
        base_interval = intervals.get(health_status, 14)
        return datetime.now() + timedelta(days=base_interval)
    
    def _identify_priority_actions(self, health_assessment: Dict) -> List[Dict[str, Any]]:
        """Identify and prioritize actions based on health assessment"""
        
        actions = []
        
        # High priority actions
        if health_assessment.get("disease_risk", 0) > 0.7:
            actions.append({
                "priority": "HIGH",
                "action": "Apply preventive fungicide treatment",
                "urgency": "Within 24 hours",
                "type": "disease_management"
            })
        
        if health_assessment.get("pest_risk", 0) > 0.7:
            actions.append({
                "priority": "HIGH", 
                "action": "Scout for pest presence and apply IPM strategies",
                "urgency": "Within 48 hours",
                "type": "pest_management"
            })
        
        if health_assessment.get("water_stress", 0) > 0.7:
            actions.append({
                "priority": "HIGH",
                "action": "Increase irrigation frequency or check irrigation system",
                "urgency": "Immediate",
                "type": "water_management"
            })
        
        # Medium priority actions
        if health_assessment["health_score"] < 0.6:
            actions.append({
                "priority": "MEDIUM",
                "action": "Conduct soil testing for nutrient deficiencies",
                "urgency": "Within 1 week",
                "type": "soil_management"
            })
        
        # Low priority actions
        actions.append({
            "priority": "LOW",
            "action": "Continue regular monitoring and maintain current practices",
            "urgency": "Ongoing",
            "type": "routine_monitoring"
        })
        
        return sorted(actions, key=lambda x: {"HIGH": 1, "MEDIUM": 2, "LOW": 3}[x["priority"]])
    
    def _update_monitoring_history(self, crop_type: str, health_assessment: Dict):
        """Update monitoring history (would integrate with database in production)"""
        history_entry = {
            "timestamp": datetime.now().isoformat(),
            "crop_type": crop_type,
            "health_score": health_assessment["health_score"],
            "health_status": health_assessment["health_status"],
            "growth_stage": health_assessment["growth_stage"],
            "alerts_count": len(health_assessment.get("alerts", [])),
            "recommendations_count": len(health_assessment.get("recommendations", []))
        }
        
        # In production, this would save to database
        print(f"[CROP_HEALTH_MONITOR] History updated: {json.dumps(history_entry)}")
    
    def get_agent_status(self) -> Dict[str, Any]:
        """Get current agent status and capabilities"""
        return {
            "agent_role": "Crop Health Monitor",
            "status": "active",
            "supported_crops": len(self.config.crops.supported_crops),
            "supported_categories": [category.value for category in CropCategory],
            "monitoring_capabilities": [
                "vegetation_index_analysis",
                "weather_correlation",
                "stress_detection", 
                "disease_risk_assessment",
                "pest_risk_assessment",
                "growth_stage_tracking",
                "yield_impact_analysis",
                "predictive_modeling"
            ],
            "tools_available": [
                "CropParametersTool",
                "AdvancedHealthAnalysisTool", 
                "MultiIndexCalculatorTool",
                "WeatherFusionTool",
                "WeatherAdjustedStressDetectorTool"
            ],
            "timestamp": datetime.now().isoformat()
        }