"""
SEPAL Multi-Agent System - Main Entry Point
Agricultural Intelligence Platform with CrewAI Framework
"""

import asyncio
import logging
import json
import sys
import os
from datetime import datetime
from typing import Dict, List, Any, Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import SEPALAgentConfig, AgentRole
from integration.agent_integration_manager import (
    AgentIntegrationManager, ExecutionContext, ExecutionMode, TaskPriority
)
from workflows.workflow_templates import WorkflowType

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# FastAPI app
app = FastAPI(
    title="SEPAL Multi-Agent Agricultural Intelligence System",
    description="Comprehensive agricultural analysis using CrewAI multi-agent framework",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global integration manager
integration_manager: Optional[AgentIntegrationManager] = None

# Pydantic models for API requests
class AnalysisRequest(BaseModel):
    """Base analysis request model"""
    geometry: Dict[str, Any] = Field(description="GeoJSON geometry of the area")
    start_date: str = Field(description="Analysis start date (YYYY-MM-DD)")
    end_date: str = Field(description="Analysis end date (YYYY-MM-DD)")
    user_id: str = Field(description="User identifier", default="anonymous")
    priority: str = Field(description="Task priority", default="medium")
    quality_requirements: Optional[Dict[str, Any]] = Field(description="Quality requirements", default=None)

class CropMonitoringRequest(AnalysisRequest):
    """Crop monitoring specific request"""
    crop_type: str = Field(description="Type of crop to monitor")
    planting_date: Optional[str] = Field(description="Planting date (YYYY-MM-DD)", default=None)
    alert_thresholds: Optional[Dict[str, float]] = Field(description="Custom alert thresholds", default=None)

class YieldPredictionRequest(AnalysisRequest):
    """Yield prediction specific request"""
    crop_type: str = Field(description="Type of crop for yield prediction")
    planting_date: str = Field(description="Planting date (YYYY-MM-DD)")
    expected_harvest_date: str = Field(description="Expected harvest date (YYYY-MM-DD)")
    model_types: List[str] = Field(description="ML models to use", default=["ensemble"])
    historical_years: int = Field(description="Years of historical data", default=10)

class CarbonAnalysisRequest(AnalysisRequest):
    """Carbon sequestration analysis request"""
    land_use_type: str = Field(description="Current land use type", default="cropland")
    management_practice: str = Field(description="Current management practice", default="conventional")
    include_biomass: bool = Field(description="Include biomass analysis", default=True)
    credit_standards: List[str] = Field(description="Carbon credit standards", default=["verra_vcs"])

class WorkflowExecutionRequest(BaseModel):
    """Generic workflow execution request"""
    template_id: str = Field(description="Workflow template ID")
    context: Dict[str, Any] = Field(description="Execution context")
    execution_mode: str = Field(description="Execution mode", default="hybrid")
    priority: str = Field(description="Task priority", default="medium")

# Startup and shutdown events
@app.on_event("startup")
async def startup_event():
    """Initialize the multi-agent system on startup"""
    global integration_manager
    
    try:
        logger.info("Starting SEPAL Multi-Agent System...")
        
        # Load configuration
        config = SEPALAgentConfig()
        
        # Create integration manager
        integration_manager = AgentIntegrationManager(config)
        
        # Initialize system
        init_result = await integration_manager.initialize_system()
        
        if init_result["status"] == "success":
            logger.info("SEPAL Multi-Agent System started successfully")
        else:
            logger.error(f"System initialization failed: {init_result['message']}")
            raise Exception(init_result["message"])
            
    except Exception as e:
        logger.error(f"Startup failed: {str(e)}")
        raise

@app.on_event("shutdown")
async def shutdown_event():
    """Gracefully shutdown the multi-agent system"""
    global integration_manager
    
    if integration_manager:
        logger.info("Shutting down SEPAL Multi-Agent System...")
        shutdown_result = await integration_manager.shutdown_system()
        logger.info(f"Shutdown result: {shutdown_result['status']}")

# Health and status endpoints
@app.get("/health")
async def health_check():
    """System health check"""
    if not integration_manager:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        status = await integration_manager.get_system_status()
        return {
            "status": "healthy",
            "system_status": status,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Health check failed: {str(e)}")

@app.get("/status")
async def system_status():
    """Detailed system status"""
    if not integration_manager:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    return await integration_manager.get_system_status()

@app.get("/workflows")
async def list_workflows():
    """List available workflow templates"""
    if not integration_manager:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    return await integration_manager.list_available_workflows()

# Core analysis endpoints
@app.post("/analyze/crop-monitoring")
async def analyze_crop_monitoring(request: CropMonitoringRequest, background_tasks: BackgroundTasks):
    """Perform comprehensive crop monitoring analysis"""
    if not integration_manager:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        # Create execution context
        context = integration_manager.create_execution_context(
            user_id=request.user_id,
            geometry=request.geometry,
            parameters={
                "crop_type": request.crop_type,
                "start_date": request.start_date,
                "end_date": request.end_date,
                "planting_date": request.planting_date,
                "alert_thresholds": request.alert_thresholds
            },
            execution_mode=ExecutionMode.HYBRID,
            priority=TaskPriority[request.priority.upper()],
            quality_requirements=request.quality_requirements
        )
        
        # Execute crop monitoring workflow
        result = await integration_manager.execute_workflow_by_type(
            WorkflowType.CROP_MONITORING, context
        )
        
        return result
        
    except Exception as e:
        logger.error(f"Crop monitoring analysis failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

@app.post("/analyze/yield-prediction")
async def analyze_yield_prediction(request: YieldPredictionRequest, background_tasks: BackgroundTasks):
    """Perform ML-based yield prediction analysis"""
    if not integration_manager:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        # Create execution context
        context = integration_manager.create_execution_context(
            user_id=request.user_id,
            geometry=request.geometry,
            parameters={
                "crop_type": request.crop_type,
                "planting_date": request.planting_date,
                "expected_harvest_date": request.expected_harvest_date,
                "current_date": datetime.now().strftime("%Y-%m-%d"),
                "model_types": request.model_types,
                "historical_years": request.historical_years
            },
            execution_mode=ExecutionMode.HYBRID,
            priority=TaskPriority[request.priority.upper()],
            quality_requirements=request.quality_requirements
        )
        
        # Execute yield prediction workflow
        result = await integration_manager.execute_workflow_by_type(
            WorkflowType.YIELD_PREDICTION, context
        )
        
        return result
        
    except Exception as e:
        logger.error(f"Yield prediction analysis failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

@app.post("/analyze/carbon-sequestration")
async def analyze_carbon_sequestration(request: CarbonAnalysisRequest, background_tasks: BackgroundTasks):
    """Perform carbon sequestration analysis"""
    if not integration_manager:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        # Create execution context
        context = integration_manager.create_execution_context(
            user_id=request.user_id,
            geometry=request.geometry,
            parameters={
                "land_use_type": request.land_use_type,
                "management_practice": request.management_practice,
                "analysis_start_date": request.start_date,
                "analysis_end_date": request.end_date,
                "include_biomass": request.include_biomass,
                "credit_standards": request.credit_standards
            },
            execution_mode=ExecutionMode.HYBRID,
            priority=TaskPriority[request.priority.upper()],
            quality_requirements=request.quality_requirements
        )
        
        # Execute carbon sequestration workflow
        result = await integration_manager.execute_workflow_by_type(
            WorkflowType.CARBON_SEQUESTRATION, context
        )
        
        return result
        
    except Exception as e:
        logger.error(f"Carbon sequestration analysis failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

@app.post("/analyze/comprehensive")
async def analyze_comprehensive(request: AnalysisRequest, background_tasks: BackgroundTasks):
    """Perform comprehensive multi-domain analysis"""
    if not integration_manager:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        # Create execution context
        context = integration_manager.create_execution_context(
            user_id=request.user_id,
            geometry=request.geometry,
            parameters={
                "analysis_start_date": request.start_date,
                "analysis_end_date": request.end_date
            },
            execution_mode=ExecutionMode.HYBRID,
            priority=TaskPriority[request.priority.upper()],
            quality_requirements=request.quality_requirements
        )
        
        # Execute comprehensive analysis workflow
        result = await integration_manager.execute_workflow_by_type(
            WorkflowType.COMPREHENSIVE_ANALYSIS, context
        )
        
        return result
        
    except Exception as e:
        logger.error(f"Comprehensive analysis failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

# Generic workflow execution endpoint
@app.post("/execute-workflow")
async def execute_workflow(request: WorkflowExecutionRequest, background_tasks: BackgroundTasks):
    """Execute specific workflow template"""
    if not integration_manager:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        # Create execution context from request
        context = ExecutionContext(
            user_id=request.context.get("user_id", "anonymous"),
            request_id=request.context.get("request_id", ""),
            geometry=request.context.get("geometry", {}),
            parameters=request.context.get("parameters", {}),
            quality_requirements=request.context.get("quality_requirements", {}),
            execution_mode=ExecutionMode[request.execution_mode.upper()],
            priority=TaskPriority[request.priority.upper()]
        )
        
        # Execute workflow
        result = await integration_manager.execute_workflow(request.template_id, context)
        
        return result
        
    except Exception as e:
        logger.error(f"Workflow execution failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Workflow execution failed: {str(e)}")

# Agent-specific endpoints
@app.get("/agents")
async def list_agents():
    """List all available agents"""
    if not integration_manager:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    status = await integration_manager.get_system_status()
    return status["agent_status"]

@app.get("/agents/{agent_role}")
async def get_agent_status(agent_role: str):
    """Get specific agent status"""
    if not integration_manager:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        agent_role_enum = AgentRole(agent_role.lower())
        if agent_role_enum not in integration_manager.agent_instances:
            raise HTTPException(status_code=404, detail=f"Agent not found: {agent_role}")
        
        agent_instance = integration_manager.agent_instances[agent_role_enum]
        
        # Get detailed agent status
        if hasattr(agent_instance.instance, 'get_agent_status'):
            detailed_status = agent_instance.instance.get_agent_status()
        else:
            detailed_status = {"message": "Detailed status not available"}
        
        return {
            "agent_role": agent_role,
            "status": agent_instance.status,
            "last_used": agent_instance.last_used.isoformat(),
            "success_count": agent_instance.success_count,
            "error_count": agent_instance.error_count,
            "performance_metrics": agent_instance.performance_metrics,
            "detailed_status": detailed_status
        }
        
    except ValueError:
        raise HTTPException(status_code=404, detail=f"Invalid agent role: {agent_role}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get agent status: {str(e)}")

# Utility endpoints
@app.get("/")
async def root():
    """Root endpoint with system information"""
    return {
        "system": "SEPAL Multi-Agent Agricultural Intelligence System",
        "version": "1.0.0",
        "description": "Comprehensive agricultural analysis using CrewAI multi-agent framework",
        "framework": "CrewAI",
        "capabilities": [
            "Crop Health Monitoring",
            "Yield Prediction", 
            "Carbon Sequestration Analysis",
            "Weather Intelligence",
            "Multi-Modal Data Fusion",
            "Quality Assurance",
            "Workflow Orchestration"
        ],
        "endpoints": {
            "health": "/health",
            "status": "/status", 
            "workflows": "/workflows",
            "agents": "/agents",
            "crop_monitoring": "/analyze/crop-monitoring",
            "yield_prediction": "/analyze/yield-prediction",
            "carbon_analysis": "/analyze/carbon-sequestration",
            "comprehensive": "/analyze/comprehensive"
        },
        "documentation": "/docs"
    }

# Development and testing endpoints
@app.post("/test/sample-analysis")
async def test_sample_analysis():
    """Test endpoint with sample data"""
    if not integration_manager:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    # Sample geometry (small area for testing)
    sample_geometry = {
        "type": "Polygon",
        "coordinates": [[
            [-123.0, 44.0],
            [-123.0, 44.1], 
            [-122.9, 44.1],
            [-122.9, 44.0],
            [-123.0, 44.0]
        ]]
    }
    
    # Create test context
    context = integration_manager.create_execution_context(
        user_id="test_user",
        geometry=sample_geometry,
        parameters={
            "crop_type": "corn",
            "analysis_start_date": "2024-01-01",
            "analysis_end_date": "2024-07-01"
        },
        execution_mode=ExecutionMode.HYBRID,
        priority=TaskPriority.MEDIUM
    )
    
    # Execute crop monitoring workflow
    try:
        result = await integration_manager.execute_workflow_by_type(
            WorkflowType.CROP_MONITORING, context
        )
        return {
            "test_status": "success",
            "message": "Sample analysis completed successfully",
            "result": result
        }
    except Exception as e:
        return {
            "test_status": "failed", 
            "message": f"Sample analysis failed: {str(e)}"
        }

# Command line interface
def create_app():
    """Create FastAPI app (used for testing)"""
    return app

async def main():
    """Main entry point for command line usage"""
    try:
        logger.info("Initializing SEPAL Multi-Agent System...")
        
        # Load configuration
        config = SEPALAgentConfig()
        
        # Create and initialize integration manager
        global integration_manager
        integration_manager = AgentIntegrationManager(config)
        
        init_result = await integration_manager.initialize_system()
        
        if init_result["status"] == "success":
            logger.info("System initialized successfully")
            logger.info(f"Available agents: {len(integration_manager.agent_instances)}")
            logger.info(f"Available workflows: {len(integration_manager.workflow_manager.templates)}")
            
            # Example usage
            logger.info("Running sample analysis...")
            
            sample_geometry = {
                "type": "Polygon", 
                "coordinates": [[
                    [-123.0, 44.0],
                    [-123.0, 44.1],
                    [-122.9, 44.1], 
                    [-122.9, 44.0],
                    [-123.0, 44.0]
                ]]
            }
            
            context = integration_manager.create_execution_context(
                user_id="cli_user",
                geometry=sample_geometry,
                parameters={
                    "crop_type": "corn",
                    "analysis_start_date": "2024-01-01",
                    "analysis_end_date": "2024-07-01"
                }
            )
            
            result = await integration_manager.execute_workflow_by_type(
                WorkflowType.CROP_MONITORING, context
            )
            
            logger.info(f"Sample analysis completed: {result['status']}")
            
            # Shutdown
            await integration_manager.shutdown_system()
            logger.info("System shutdown completed")
            
        else:
            logger.error(f"System initialization failed: {init_result['message']}")
            
    except Exception as e:
        logger.error(f"Error in main: {str(e)}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="SEPAL Multi-Agent System")
    parser.add_argument("--mode", choices=["server", "cli"], default="server", help="Run mode")
    parser.add_argument("--host", default="0.0.0.0", help="Server host")
    parser.add_argument("--port", type=int, default=8000, help="Server port")
    
    args = parser.parse_args()
    
    if args.mode == "server":
        logger.info(f"Starting SEPAL Multi-Agent System server on {args.host}:{args.port}")
        uvicorn.run(app, host=args.host, port=args.port)
    else:
        logger.info("Running SEPAL Multi-Agent System in CLI mode")
        asyncio.run(main())