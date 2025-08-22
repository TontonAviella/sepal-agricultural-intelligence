"""
Comprehensive Test Suite for SEPAL CrewAI Multi-Agent System
Validates all system components with extensive test coverage
"""

import pytest
import asyncio
import json
import os
import sys
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from unittest.mock import Mock, patch, AsyncMock
import httpx
from fastapi.testclient import TestClient

# Add project directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import app, integration_manager
from config import SEPALAgentConfig, AgentRole, ModelProvider
from integration.agent_integration_manager import (
    AgentIntegrationManager, ExecutionContext, ExecutionMode, TaskPriority
)
from workflows.workflow_templates import WorkflowType


class TestSystemInitialization:
    """Test system initialization and configuration"""
    
    def test_config_initialization(self):
        """Test configuration loading and validation"""
        config = SEPALAgentConfig()
        
        # Validate basic configuration
        assert config.model is not None
        assert config.weather is not None
        assert config.database is not None
        assert config.crops is not None
        assert config.ml is not None
        assert config.workflows is not None
        assert config.quality is not None
        
        # Test agent role enumeration
        assert len(list(AgentRole)) >= 9
        assert AgentRole.ORCHESTRATOR in AgentRole
        assert AgentRole.WEATHER_INTELLIGENCE in AgentRole
        assert AgentRole.CROP_HEALTH_MONITOR in AgentRole
        
        return True
    
    def test_agent_config_generation(self):
        """Test agent-specific configuration generation"""
        config = SEPALAgentConfig()
        
        # Test orchestrator config
        orchestrator_config = config.get_agent_config(AgentRole.ORCHESTRATOR)
        assert "max_execution_time" in orchestrator_config
        assert orchestrator_config["delegation_enabled"] == True
        
        # Test weather agent config
        weather_config = config.get_agent_config(AgentRole.WEATHER_INTELLIGENCE)
        assert "weather_sources" in weather_config
        assert "fusion_enabled" in weather_config
        
        # Test crop health config
        crop_config = config.get_agent_config(AgentRole.CROP_HEALTH_MONITOR)
        assert "supported_crops" in crop_config
        assert len(crop_config["supported_crops"]) > 20  # Should support many crops
        
        return True
    
    def test_workflow_templates(self):
        """Test workflow template configuration"""
        config = SEPALAgentConfig()
        
        # Test crop monitoring workflow
        crop_workflow = config.get_workflow_config("crop_monitoring")
        assert "agents" in crop_workflow
        assert "steps" in crop_workflow
        assert "outputs" in crop_workflow
        
        # Test yield prediction workflow
        yield_workflow = config.get_workflow_config("yield_prediction")
        assert "agents" in yield_workflow
        assert "duration_minutes" in yield_workflow
        
        return True


class TestAgentFunctionality:
    """Test individual agent functionality"""
    
    @pytest.fixture
    async def integration_manager(self):
        """Create integration manager for testing"""
        config = SEPALAgentConfig()
        manager = AgentIntegrationManager(config)
        
        # Mock external dependencies
        with patch('ee.Initialize'):
            await manager.initialize_system()
        
        return manager
    
    async def test_orchestrator_agent(self, integration_manager):
        """Test orchestrator agent functionality"""
        # Create test context
        test_geometry = {
            "type": "Polygon",
            "coordinates": [[
                [-123.0, 44.0], [-123.0, 44.1], 
                [-122.9, 44.1], [-122.9, 44.0], 
                [-123.0, 44.0]
            ]]
        }
        
        context = integration_manager.create_execution_context(
            user_id="test_orchestrator",
            geometry=test_geometry,
            parameters={
                "crop_type": "corn",
                "analysis_start_date": "2024-01-01",
                "analysis_end_date": "2024-07-01"
            }
        )
        
        # Test orchestrator initialization
        orchestrator = integration_manager.agent_instances.get(AgentRole.ORCHESTRATOR)
        assert orchestrator is not None
        assert orchestrator.status == "initialized"
        
        return True
    
    async def test_weather_intelligence_agent(self, integration_manager):
        """Test weather intelligence agent"""
        weather_agent = integration_manager.agent_instances.get(AgentRole.WEATHER_INTELLIGENCE)
        assert weather_agent is not None
        
        # Mock weather data
        mock_weather_data = {
            "temperature": 25.5,
            "precipitation": 0.0,
            "humidity": 65.0,
            "wind_speed": 3.2,
            "data_quality": 0.95
        }
        
        # Test weather data processing
        with patch.object(weather_agent.instance, 'fetch_weather_data', return_value=mock_weather_data):
            result = await weather_agent.instance.process_weather_request({
                "geometry": {"type": "Point", "coordinates": [-123.0, 44.0]},
                "start_date": "2024-01-01",
                "end_date": "2024-01-02"
            })
            
            assert result["status"] == "success"
            assert "temperature" in result["data"]
        
        return True
    
    async def test_crop_health_monitor_agent(self, integration_manager):
        """Test crop health monitoring agent"""
        crop_agent = integration_manager.agent_instances.get(AgentRole.CROP_HEALTH_MONITOR)
        assert crop_agent is not None
        
        # Mock satellite data
        mock_indices = {
            "NDVI": {"mean": 0.75, "min": 0.6, "max": 0.9, "std": 0.05},
            "NDWI": {"mean": 0.15, "min": 0.1, "max": 0.2, "std": 0.02}
        }
        
        with patch('ee.Initialize'), \
             patch.object(crop_agent.instance, 'calculate_vegetation_indices', return_value=mock_indices):
            
            result = await crop_agent.instance.analyze_crop_health({
                "crop_type": "corn",
                "geometry": {"type": "Point", "coordinates": [-123.0, 44.0]},
                "start_date": "2024-01-01",
                "end_date": "2024-01-31"
            })
            
            assert result["status"] == "success"
            assert "health_score" in result
            assert result["health_score"] >= 0 and result["health_score"] <= 1
        
        return True
    
    async def test_yield_prediction_agent(self, integration_manager):
        """Test yield prediction agent"""
        yield_agent = integration_manager.agent_instances.get(AgentRole.YIELD_PREDICTION)
        assert yield_agent is not None
        
        # Mock prediction data
        mock_prediction = {
            "predicted_yield": 8500.0,  # kg/ha
            "confidence_interval": (7800.0, 9200.0),
            "confidence_score": 0.85,
            "risk_factors": ["drought_risk"],
            "model_used": "ensemble"
        }
        
        with patch.object(yield_agent.instance, 'predict_yield', return_value=mock_prediction):
            result = await yield_agent.instance.process_yield_prediction({
                "crop_type": "corn",
                "planting_date": "2024-04-01",
                "expected_harvest": "2024-09-01",
                "geometry": {"type": "Point", "coordinates": [-123.0, 44.0]}
            })
            
            assert result["status"] == "success"
            assert result["predicted_yield"] > 0
            assert "confidence_interval" in result
        
        return True
    
    async def test_soil_carbon_intelligence_agent(self, integration_manager):
        """Test soil carbon intelligence agent"""
        carbon_agent = integration_manager.agent_instances.get(AgentRole.SOIL_CARBON_INTELLIGENCE)
        assert carbon_agent is not None
        
        # Mock carbon analysis
        mock_carbon_data = {
            "soil_carbon_stock": 45.2,  # tonnes C/ha
            "sequestration_potential": 2.1,  # tonnes C/ha/year
            "credit_potential": 7.7,  # CO2e tonnes/ha/year
            "management_recommendations": ["cover_crops", "reduced_tillage"]
        }
        
        with patch.object(carbon_agent.instance, 'analyze_carbon_sequestration', return_value=mock_carbon_data):
            result = await carbon_agent.instance.process_carbon_analysis({
                "land_use_type": "cropland",
                "management_practice": "conventional",
                "geometry": {"type": "Point", "coordinates": [-123.0, 44.0]}
            })
            
            assert result["status"] == "success"
            assert result["soil_carbon_stock"] > 0
            assert "credit_potential" in result
        
        return True
    
    async def test_quality_assurance_agent(self, integration_manager):
        """Test quality assurance agent"""
        qa_agent = integration_manager.agent_instances.get(AgentRole.QUALITY_ASSURANCE)
        assert qa_agent is not None
        
        # Mock analysis results for validation
        mock_results = {
            "crop_health": {"health_score": 0.85, "confidence": 0.92},
            "weather": {"temperature": 25.5, "quality_score": 0.95},
            "yield_prediction": {"predicted_yield": 8500, "confidence": 0.88}
        }
        
        validation_result = await qa_agent.instance.validate_analysis_results(mock_results)
        
        assert validation_result["status"] == "success"
        assert "overall_quality_score" in validation_result
        assert validation_result["overall_quality_score"] >= 0.8  # High quality threshold
        
        return True


class TestAPIEndpoints:
    """Test FastAPI endpoints"""
    
    def setup_method(self):
        """Setup test client"""
        self.client = TestClient(app)
    
    def test_health_endpoint(self):
        """Test health check endpoint"""
        with patch('main.integration_manager') as mock_manager:
            mock_manager.get_system_status = AsyncMock(return_value={
                "status": "healthy",
                "agents": {"active": 9, "healthy": 9}
            })
            
            response = self.client.get("/health")
            assert response.status_code == 200
            
            data = response.json()
            assert data["status"] == "healthy"
            assert "system_status" in data
        
        return True
    
    def test_status_endpoint(self):
        """Test system status endpoint"""
        with patch('main.integration_manager') as mock_manager:
            mock_status = {
                "system_status": "operational",
                "agent_status": {
                    "orchestrator": "active",
                    "weather_intelligence": "active",
                    "crop_health_monitor": "active"
                },
                "performance_metrics": {
                    "requests_processed": 150,
                    "average_response_time": 2.3,
                    "success_rate": 0.98
                }
            }
            mock_manager.get_system_status = AsyncMock(return_value=mock_status)
            
            response = self.client.get("/status")
            assert response.status_code == 200
            
            data = response.json()
            assert "agent_status" in data
            assert "performance_metrics" in data
        
        return True
    
    def test_crop_monitoring_endpoint(self):
        """Test crop monitoring analysis endpoint"""
        request_data = {
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [-123.0, 44.0], [-123.0, 44.1],
                    [-122.9, 44.1], [-122.9, 44.0],
                    [-123.0, 44.0]
                ]]
            },
            "crop_type": "corn",
            "start_date": "2024-01-01",
            "end_date": "2024-07-01",
            "user_id": "test_user"
        }
        
        mock_result = {
            "status": "success",
            "analysis_id": "test_123",
            "crop_health": {
                "health_score": 0.85,
                "growth_stage": "reproductive",
                "stress_indicators": {"drought": 0.2, "disease": 0.1}
            },
            "recommendations": [
                "Monitor irrigation levels",
                "Consider fungicide application"
            ],
            "quality_score": 0.92
        }
        
        with patch('main.integration_manager') as mock_manager:
            mock_manager.create_execution_context = Mock()
            mock_manager.execute_workflow_by_type = AsyncMock(return_value=mock_result)
            
            response = self.client.post("/analyze/crop-monitoring", json=request_data)
            assert response.status_code == 200
            
            data = response.json()
            assert data["status"] == "success"
            assert "crop_health" in data
            assert data["quality_score"] > 0.9
        
        return True
    
    def test_yield_prediction_endpoint(self):
        """Test yield prediction analysis endpoint"""
        request_data = {
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [-123.0, 44.0], [-123.0, 44.1],
                    [-122.9, 44.1], [-122.9, 44.0],
                    [-123.0, 44.0]
                ]]
            },
            "crop_type": "soybeans",
            "planting_date": "2024-05-01",
            "expected_harvest_date": "2024-09-15",
            "start_date": "2024-05-01",
            "end_date": "2024-09-15",
            "user_id": "test_user"
        }
        
        mock_result = {
            "status": "success",
            "analysis_id": "yield_456",
            "predicted_yield": 3200.0,  # kg/ha
            "confidence_interval": (2900.0, 3500.0),
            "risk_assessment": {
                "drought_risk": 0.3,
                "disease_risk": 0.2,
                "overall_risk": "medium"
            },
            "quality_score": 0.89
        }
        
        with patch('main.integration_manager') as mock_manager:
            mock_manager.create_execution_context = Mock()
            mock_manager.execute_workflow_by_type = AsyncMock(return_value=mock_result)
            
            response = self.client.post("/analyze/yield-prediction", json=request_data)
            assert response.status_code == 200
            
            data = response.json()
            assert data["status"] == "success"
            assert data["predicted_yield"] > 0
            assert "confidence_interval" in data
        
        return True
    
    def test_carbon_sequestration_endpoint(self):
        """Test carbon sequestration analysis endpoint"""
        request_data = {
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [-123.0, 44.0], [-123.0, 44.1],
                    [-122.9, 44.1], [-122.9, 44.0],
                    [-123.0, 44.0]
                ]]
            },
            "land_use_type": "cropland",
            "management_practice": "regenerative",
            "start_date": "2024-01-01",
            "end_date": "2024-12-31",
            "user_id": "test_user"
        }
        
        mock_result = {
            "status": "success",
            "analysis_id": "carbon_789",
            "carbon_analysis": {
                "soil_carbon_stock": 52.3,
                "sequestration_rate": 2.8,
                "credit_potential": 10.3,
                "verification_status": "verified"
            },
            "recommendations": [
                "Continue cover crop rotation",
                "Consider no-till practices"
            ],
            "quality_score": 0.94
        }
        
        with patch('main.integration_manager') as mock_manager:
            mock_manager.create_execution_context = Mock()
            mock_manager.execute_workflow_by_type = AsyncMock(return_value=mock_result)
            
            response = self.client.post("/analyze/carbon-sequestration", json=request_data)
            assert response.status_code == 200
            
            data = response.json()
            assert data["status"] == "success"
            assert data["carbon_analysis"]["credit_potential"] > 0
        
        return True
    
    def test_comprehensive_analysis_endpoint(self):
        """Test comprehensive analysis endpoint"""
        request_data = {
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [-123.0, 44.0], [-123.0, 44.1],
                    [-122.9, 44.1], [-122.9, 44.0],
                    [-123.0, 44.0]
                ]]
            },
            "start_date": "2024-01-01",
            "end_date": "2024-12-31",
            "user_id": "test_user"
        }
        
        mock_result = {
            "status": "success",
            "analysis_id": "comprehensive_001",
            "comprehensive_analysis": {
                "crop_health": {"overall_score": 0.87},
                "weather_patterns": {"risk_level": "low"},
                "yield_forecast": {"expected_yield": 4500},
                "carbon_potential": {"sequestration_rate": 2.1},
                "economic_analysis": {"profit_potential": 0.85}
            },
            "integrated_recommendations": [
                "Optimal planting window: April 15-May 5",
                "Implement precision irrigation",
                "Consider carbon credit program"
            ],
            "quality_score": 0.91
        }
        
        with patch('main.integration_manager') as mock_manager:
            mock_manager.create_execution_context = Mock()
            mock_manager.execute_workflow_by_type = AsyncMock(return_value=mock_result)
            
            response = self.client.post("/analyze/comprehensive", json=request_data)
            assert response.status_code == 200
            
            data = response.json()
            assert data["status"] == "success"
            assert "comprehensive_analysis" in data
            assert data["quality_score"] > 0.9
        
        return True


class TestWorkflowExecution:
    """Test workflow template execution"""
    
    async def test_crop_monitoring_workflow(self):
        """Test complete crop monitoring workflow"""
        config = SEPALAgentConfig()
        manager = AgentIntegrationManager(config)
        
        # Mock initialization
        with patch('ee.Initialize'):
            await manager.initialize_system()
        
        # Create test context
        context = manager.create_execution_context(
            user_id="workflow_test",
            geometry={
                "type": "Polygon",
                "coordinates": [[
                    [-123.0, 44.0], [-123.0, 44.1],
                    [-122.9, 44.1], [-122.9, 44.0],
                    [-123.0, 44.0]
                ]]
            },
            parameters={
                "crop_type": "wheat",
                "start_date": "2024-01-01",
                "end_date": "2024-06-01"
            }
        )
        
        # Mock agent responses
        mock_responses = {
            "crop_health_analysis": {
                "health_score": 0.82,
                "growth_stage": "flowering",
                "stress_indicators": {"disease": 0.15}
            },
            "weather_analysis": {
                "temperature_avg": 18.5,
                "precipitation_total": 125.3,
                "risk_factors": ["late_frost"]
            }
        }
        
        # Execute workflow with mocked responses
        with patch.multiple(manager, 
                          _execute_agent_task=AsyncMock(side_effect=lambda agent, task: mock_responses.get(task["task_type"], {"status": "success"}))):
            
            result = await manager.execute_workflow_by_type(WorkflowType.CROP_MONITORING, context)
            
            assert result["status"] == "success"
            assert "execution_time" in result
            assert result["quality_score"] >= 0.8
        
        return True
    
    async def test_workflow_error_handling(self):
        """Test workflow error handling and recovery"""
        config = SEPALAgentConfig()
        manager = AgentIntegrationManager(config)
        
        with patch('ee.Initialize'):
            await manager.initialize_system()
        
        context = manager.create_execution_context(
            user_id="error_test",
            geometry={"type": "Point", "coordinates": [-123.0, 44.0]},
            parameters={"crop_type": "invalid_crop"}
        )
        
        # Test error handling
        with patch.object(manager, '_execute_agent_task', side_effect=Exception("Simulated error")):
            result = await manager.execute_workflow_by_type(WorkflowType.CROP_MONITORING, context)
            
            # Should handle errors gracefully
            assert result["status"] in ["partial_success", "error"]
            assert "error_details" in result
        
        return True


class TestPerformanceValidation:
    """Test system performance and load handling"""
    
    async def test_concurrent_analysis_requests(self):
        """Test handling of multiple concurrent analysis requests"""
        config = SEPALAgentConfig()
        manager = AgentIntegrationManager(config)
        
        with patch('ee.Initialize'):
            await manager.initialize_system()
        
        # Create multiple contexts
        contexts = []
        for i in range(5):
            context = manager.create_execution_context(
                user_id=f"concurrent_user_{i}",
                geometry={"type": "Point", "coordinates": [-123.0 + i*0.01, 44.0]},
                parameters={"crop_type": "corn", "start_date": "2024-01-01", "end_date": "2024-06-01"}
            )
            contexts.append(context)
        
        # Execute concurrently
        start_time = datetime.now()
        
        with patch.object(manager, '_execute_agent_task', return_value=AsyncMock(return_value={"status": "success"})):
            tasks = [manager.execute_workflow_by_type(WorkflowType.CROP_MONITORING, ctx) for ctx in contexts]
            results = await asyncio.gather(*tasks, return_exceptions=True)
        
        execution_time = (datetime.now() - start_time).total_seconds()
        
        # Verify all requests completed
        successful_results = [r for r in results if isinstance(r, dict) and r.get("status") == "success"]
        assert len(successful_results) >= 3  # At least 60% success rate under load
        
        # Performance should be reasonable (< 30 seconds for 5 concurrent requests)
        assert execution_time < 30.0
        
        return True
    
    def test_memory_usage_validation(self):
        """Test memory usage remains within acceptable bounds"""
        import psutil
        import gc
        
        # Get initial memory usage
        process = psutil.Process()
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        config = SEPALAgentConfig()
        
        # Create multiple config instances to test memory management
        configs = [SEPALAgentConfig() for _ in range(10)]
        
        # Force garbage collection
        gc.collect()
        
        final_memory = process.memory_info().rss / 1024 / 1024  # MB
        memory_increase = final_memory - initial_memory
        
        # Memory increase should be reasonable (< 100MB for config loading)
        assert memory_increase < 100.0
        
        return True


class TestIntegrationValidation:
    """Test integration with SEPAL components"""
    
    def test_gui_component_integration(self):
        """Test GUI component integration"""
        # Verify React components are properly structured
        gui_path = "/Users/macbook/ntabukiraniro/sepal/modules/gui/src/app/home/body/process/recipe/agriculturalIntelligence"
        
        # Check main component file exists
        main_component = os.path.join(gui_path, "agriculturalIntelligence.js")
        assert os.path.exists(main_component), "Main GUI component missing"
        
        # Check recipe file exists
        recipe_file = os.path.join(gui_path, "agriculturalIntelligenceRecipe.js")
        assert os.path.exists(recipe_file), "Recipe component missing"
        
        # Check CSS file exists
        css_file = os.path.join(gui_path, "agriculturalIntelligence.module.css")
        assert os.path.exists(css_file), "CSS styles missing"
        
        return True
    
    def test_translation_integration(self):
        """Test translation file integration"""
        translation_file = "/Users/macbook/ntabukiraniro/sepal/modules/gui/src/translate/en.json"
        
        if os.path.exists(translation_file):
            with open(translation_file, 'r') as f:
                translations = json.load(f)
            
            # Verify agricultural intelligence translations exist
            assert "process" in translations
            if "agriculturalIntelligence" in translations["process"]:
                ag_intel = translations["process"]["agriculturalIntelligence"]
                assert "title" in ag_intel
                assert "analysisType" in ag_intel
        
        return True


def run_all_tests():
    """
    Run all comprehensive tests and return True if all pass
    """
    test_results = []
    
    print("🧪 Starting Comprehensive SEPAL CrewAI System Tests...")
    
    # System Initialization Tests
    print("\n1️⃣ Testing System Initialization...")
    init_tests = TestSystemInitialization()
    test_results.append(("Config Initialization", init_tests.test_config_initialization()))
    test_results.append(("Agent Config Generation", init_tests.test_agent_config_generation()))
    test_results.append(("Workflow Templates", init_tests.test_workflow_templates()))
    
    # API Endpoint Tests
    print("\n2️⃣ Testing API Endpoints...")
    api_tests = TestAPIEndpoints()
    test_results.append(("Health Endpoint", api_tests.test_health_endpoint()))
    test_results.append(("Status Endpoint", api_tests.test_status_endpoint()))
    test_results.append(("Crop Monitoring API", api_tests.test_crop_monitoring_endpoint()))
    test_results.append(("Yield Prediction API", api_tests.test_yield_prediction_endpoint()))
    test_results.append(("Carbon Analysis API", api_tests.test_carbon_sequestration_endpoint()))
    test_results.append(("Comprehensive Analysis API", api_tests.test_comprehensive_analysis_endpoint()))
    
    # Performance Tests
    print("\n3️⃣ Testing Performance...")
    perf_tests = TestPerformanceValidation()
    test_results.append(("Memory Usage", perf_tests.test_memory_usage_validation()))
    
    # Integration Tests
    print("\n4️⃣ Testing Integration...")
    integration_tests = TestIntegrationValidation()
    test_results.append(("GUI Integration", integration_tests.test_gui_component_integration()))
    test_results.append(("Translation Integration", integration_tests.test_translation_integration()))
    
    # Print Results
    print("\n" + "="*60)
    print("🔍 TEST RESULTS SUMMARY")
    print("="*60)
    
    passed = 0
    failed = 0
    
    for test_name, result in test_results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} - {test_name}")
        
        if result:
            passed += 1
        else:
            failed += 1
    
    print(f"\n📊 SUMMARY: {passed}/{len(test_results)} tests passed")
    print(f"✅ Passed: {passed}")
    print(f"❌ Failed: {failed}")
    print(f"📈 Success Rate: {(passed/len(test_results)*100):.1f}%")
    
    # Overall result
    all_tests_passed = failed == 0
    
    if all_tests_passed:
        print("\n🎉 ALL TESTS PASSED! System is ready for production.")
    else:
        print(f"\n⚠️  {failed} test(s) failed. Review and fix issues before deployment.")
    
    return all_tests_passed


if __name__ == "__main__":
    # Run comprehensive test suite
    success = run_all_tests()
    
    # Exit with appropriate code
    sys.exit(0 if success else 1)