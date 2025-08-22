"""
SEPAL Multi-Agent System Configuration
Advanced Configuration Management for Precision Agriculture & Forest Monitoring
"""

import os
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
import json
import yaml
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class ModelProvider(Enum):
    GEMINI = "gemini"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    VERTEX_AI = "vertex_ai"

class AgentRole(Enum):
    ORCHESTRATOR = "orchestrator"
    WEATHER_INTELLIGENCE = "weather_intelligence"
    CROP_HEALTH_MONITOR = "crop_health_monitor"
    YIELD_PREDICTION = "yield_prediction"
    SOIL_CARBON_INTELLIGENCE = "soil_carbon_intelligence"
    SATELLITE_ANALYST = "satellite_analyst"
    MULTI_MODAL_FUSION = "multi_modal_fusion"
    QUALITY_ASSURANCE = "quality_assurance"
    DATA_ANALYST = "data_analyst"
    VISUALIZATION = "visualization"
    REPORT_WRITER = "report_writer"

@dataclass
class ModelConfig:
    provider: ModelProvider
    model_name: str
    api_key: str
    temperature: float = 0.1
    max_tokens: int = 4000
    top_p: float = 0.9

@dataclass
class WeatherConfig:
    noaa_api_key: str
    era5_api_key: str
    ecmwf_api_key: str
    openweather_api_key: str
    fusion_enabled: bool = True
    cache_ttl_hours: int = 24
    sources_priority: List[str] = field(default_factory=lambda: ["NOAA", "ERA5", "ECMWF"])

@dataclass
class DatabaseConfig:
    redis_url: str
    postgres_url: str
    mongodb_url: str
    neo4j_url: str
    neo4j_user: str
    neo4j_password: str
    
@dataclass
class VectorDBConfig:
    pinecone_api_key: str
    pinecone_environment: str
    weaviate_url: str
    embedding_dimension: int = 1536

@dataclass
class CropConfig:
    supported_crops: List[str] = field(default_factory=lambda: [
        # Cereals
        "wheat", "corn", "rice", "barley", "oats", "sorghum", "millet", "rye",
        # Legumes
        "soybeans", "beans", "peas", "lentils", "chickpeas", "peanuts",
        # Oilseeds
        "sunflower", "canola", "safflower", "sesame",
        # Vegetables
        "tomatoes", "potatoes", "onions", "carrots", "lettuce", "peppers",
        # Fruits
        "apples", "citrus", "grapes", "berries", "stone_fruits", "tropical_fruits",
        # Nuts
        "almonds", "walnuts", "pistachios", "pecans", "cashews",
        # Fiber
        "cotton", "hemp", "flax",
        # Sugar
        "sugarcane", "sugar_beets",
        # Forage
        "alfalfa", "clover", "grass_varieties"
    ])
    
    growth_models: Dict[str, str] = field(default_factory=lambda: {
        "cereals": "WOFOST",
        "legumes": "DSSAT", 
        "vegetables": "APSIM",
        "fruits": "CropSyst"
    })
    
    stress_indicators: List[str] = field(default_factory=lambda: [
        "drought", "heat", "cold", "disease", "pest", "nutrient_deficiency", "waterlogging"
    ])

@dataclass
class MLConfig:
    models_enabled: List[str] = field(default_factory=lambda: [
        "RandomForest", "XGBoost", "LightGBM", "NeuralNetwork", "Ensemble"
    ])
    confidence_threshold: float = 0.85
    cross_validation_folds: int = 5
    hyperparameter_tuning: bool = True
    auto_retrain: bool = True
    model_registry_url: str = "http://localhost:5000"

@dataclass
class WorkflowConfig:
    templates: Dict[str, Dict] = field(default_factory=lambda: {
        "crop_monitoring": {
            "agents": ["crop_health_monitor", "weather_intelligence", "multi_modal_fusion"],
            "steps": ["data_collection", "health_assessment", "growth_stage_tracking", "early_warning"],
            "outputs": ["dashboard", "alerts", "recommendations"],
            "duration_minutes": 15
        },
        "yield_prediction": {
            "agents": ["yield_prediction", "weather_intelligence", "data_analyst"],
            "steps": ["data_fusion", "feature_engineering", "ml_prediction", "confidence_calculation"],
            "outputs": ["forecast", "confidence_intervals", "risk_assessment"],
            "duration_minutes": 30
        },
        "carbon_sequestration": {
            "agents": ["soil_carbon_intelligence", "crop_health_monitor", "satellite_analyst"],
            "steps": ["biomass_estimation", "soil_carbon_analysis", "sequestration_calculation"],
            "outputs": ["carbon_report", "management_recommendations", "credit_potential"],
            "duration_minutes": 45
        }
    })

@dataclass
class QualityConfig:
    validation_threshold: float = 0.9
    accuracy_requirements: Dict[str, float] = field(default_factory=lambda: {
        "crop_health": 0.95,
        "yield_prediction": 0.85,
        "carbon_estimation": 0.90,
        "weather_correlation": 0.92
    })
    fallback_mechanisms: bool = True
    human_validation_required: List[str] = field(default_factory=lambda: [
        "high_risk_alerts", "large_scale_changes", "unusual_patterns"
    ])

class SEPALAgentConfig:
    def __init__(self):
        # Model Configuration
        self.model = ModelConfig(
            provider=ModelProvider(os.getenv("MODEL_PROVIDER", "gemini")),
            model_name=os.getenv("MODEL_NAME", "gemini-pro"),
            api_key=os.getenv("GEMINI_API_KEY", ""),
            temperature=float(os.getenv("MODEL_TEMPERATURE", "0.1")),
            max_tokens=int(os.getenv("MAX_TOKENS", "4000"))
        )
        
        # Weather Configuration
        self.weather = WeatherConfig(
            noaa_api_key=os.getenv("NOAA_API_KEY", ""),
            era5_api_key=os.getenv("ERA5_API_KEY", ""),
            ecmwf_api_key=os.getenv("ECMWF_API_KEY", ""),
            openweather_api_key=os.getenv("OPENWEATHER_API_KEY", ""),
            fusion_enabled=os.getenv("WEATHER_FUSION_ENABLED", "true").lower() == "true",
            cache_ttl_hours=int(os.getenv("WEATHER_CACHE_TTL_HOURS", "24"))
        )
        
        # Database Configuration
        self.database = DatabaseConfig(
            redis_url=os.getenv("REDIS_URL", "redis://localhost:6379"),
            postgres_url=os.getenv("POSTGRES_URL", "postgresql://localhost/sepal_agents"),
            mongodb_url=os.getenv("MONGODB_URL", "mongodb://localhost:27017/sepal_memory"),
            neo4j_url=os.getenv("NEO4J_URL", "bolt://localhost:7687"),
            neo4j_user=os.getenv("NEO4J_USER", "neo4j"),
            neo4j_password=os.getenv("NEO4J_PASSWORD", "password")
        )
        
        # Vector Database Configuration
        self.vector_db = VectorDBConfig(
            pinecone_api_key=os.getenv("PINECONE_API_KEY", ""),
            pinecone_environment=os.getenv("PINECONE_ENVIRONMENT", ""),
            weaviate_url=os.getenv("WEAVIATE_URL", "http://localhost:8080")
        )
        
        # Agricultural Configuration
        self.crops = CropConfig()
        
        # ML Configuration
        self.ml = MLConfig(
            confidence_threshold=float(os.getenv("CONFIDENCE_THRESHOLD", "0.85"))
        )
        
        # Workflow Configuration
        self.workflows = WorkflowConfig()
        
        # Quality Configuration
        self.quality = QualityConfig()
        
        # Performance Settings
        self.max_concurrent_agents = int(os.getenv("MAX_CONCURRENT_AGENTS", "10"))
        self.agent_timeout_seconds = int(os.getenv("AGENT_TIMEOUT_SECONDS", "300"))
        self.memory_retention_days = int(os.getenv("MEMORY_RETENTION_DAYS", "90"))
        self.enable_parallel_processing = os.getenv("ENABLE_PARALLEL_PROCESSING", "true").lower() == "true"
        self.max_retries = int(os.getenv("MAX_RETRIES", "3"))
        self.log_level = os.getenv("LOG_LEVEL", "INFO")
        
        # Integration Settings
        self.sepal_api_url = os.getenv("SEPAL_API_URL", "http://localhost:8001/api")
        self.sepal_api_key = os.getenv("SEPAL_API_KEY", "")
        self.farmvibes_api_url = os.getenv("FARMVIBES_API_URL", "")
        self.farmvibes_api_key = os.getenv("FARMVIBES_API_KEY", "")
        
        # Google Cloud Settings
        self.google_cloud_project = os.getenv("GOOGLE_CLOUD_PROJECT", "")
        self.google_application_credentials = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "")
        self.gee_service_account_key = os.getenv("GEE_SERVICE_ACCOUNT_KEY", "")
        
        # Feature Flags
        self.gee_enabled = os.getenv("GEE_ENABLED", "true").lower() == "true"
        self.farmvibes_enabled = os.getenv("FARMVIBES_ENABLED", "true").lower() == "true"
        self.weather_fusion_enabled = os.getenv("WEATHER_FUSION_ENABLED", "true").lower() == "true"
    
    def get_agent_config(self, role: AgentRole) -> Dict[str, Any]:
        """Get configuration for specific agent role"""
        base_config = {
            "model": self.model,
            "max_retries": self.max_retries,
            "timeout": self.agent_timeout_seconds,
            "memory_enabled": True,
            "verbose": self.log_level == "DEBUG"
        }
        
        # Role-specific configurations
        role_configs = {
            AgentRole.ORCHESTRATOR: {
                "max_execution_time": 1800,  # 30 minutes
                "delegation_enabled": True,
                "priority_queue": True
            },
            AgentRole.WEATHER_INTELLIGENCE: {
                "weather_sources": self.weather.sources_priority,
                "fusion_enabled": self.weather.fusion_enabled,
                "cache_ttl": self.weather.cache_ttl_hours
            },
            AgentRole.CROP_HEALTH_MONITOR: {
                "supported_crops": self.crops.supported_crops,
                "stress_indicators": self.crops.stress_indicators,
                "growth_models": self.crops.growth_models
            },
            AgentRole.YIELD_PREDICTION: {
                "models": self.ml.models_enabled,
                "confidence_threshold": self.ml.confidence_threshold,
                "cross_validation": self.ml.cross_validation_folds
            }
        }
        
        return {**base_config, **role_configs.get(role, {})}
    
    def get_workflow_config(self, workflow_name: str) -> Dict[str, Any]:
        """Get configuration for specific workflow"""
        return self.workflows.templates.get(workflow_name, {})
    
    def save_config(self, filepath: str = "agent_config.yaml"):
        """Save current configuration to file"""
        config_dict = {
            "model": self.model.__dict__,
            "weather": self.weather.__dict__,
            "database": self.database.__dict__,
            "crops": self.crops.__dict__,
            "ml": self.ml.__dict__,
            "workflows": self.workflows.__dict__,
            "quality": self.quality.__dict__
        }
        
        with open(filepath, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False)
    
    @classmethod
    def load_config(cls, filepath: str = "agent_config.yaml"):
        """Load configuration from file"""
        if not os.path.exists(filepath):
            return cls()
        
        with open(filepath, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        # Create instance and update from loaded config
        instance = cls()
        # Implementation would update instance attributes from config_dict
        return instance

# Global configuration instance
config = SEPALAgentConfig()

# Utility functions
def get_tool_config(tool_name: str) -> Dict[str, Any]:
    """Get configuration for specific tool"""
    tool_configs = {
        "google_earth_engine": {
            "service_account_key": config.gee_service_account_key,
            "project": config.google_cloud_project,
            "enabled": config.gee_enabled
        },
        "weather_api": {
            "sources": config.weather.sources_priority,
            "api_keys": {
                "noaa": config.weather.noaa_api_key,
                "era5": config.weather.era5_api_key,
                "ecmwf": config.weather.ecmwf_api_key
            }
        },
        "farmvibes": {
            "api_url": config.farmvibes_api_url,
            "api_key": config.farmvibes_api_key,
            "enabled": config.farmvibes_enabled
        }
    }
    
    return tool_configs.get(tool_name, {})

def validate_config() -> List[str]:
    """Validate configuration and return list of issues"""
    issues = []
    
    if not config.model.api_key:
        issues.append("Model API key not configured")
    
    if not config.weather.noaa_api_key and config.weather.fusion_enabled:
        issues.append("Weather fusion enabled but no weather API keys configured")
    
    if config.gee_enabled and not config.gee_service_account_key:
        issues.append("Google Earth Engine enabled but service account key not configured")
    
    return issues