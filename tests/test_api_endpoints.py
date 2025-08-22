"""
FastAPI Endpoints and Server Functionality Tests
Comprehensive testing for all REST API endpoints and server behavior
"""

import pytest
import json
import os
import sys
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from unittest.mock import Mock, patch, AsyncMock
import httpx
from fastapi.testclient import TestClient
from fastapi import status

# Add project directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import app, integration_manager
from config import SEPALAgentConfig, AgentRole
from integration.agent_integration_manager import AgentIntegrationManager
from workflows.workflow_templates import WorkflowType


class TestHealthAndStatusEndpoints:
    """Test health monitoring and system status endpoints"""
    
    def setup_method(self):
        """Setup test client for each test"""
        self.client = TestClient(app)
    
    def test_health_endpoint_success(self):
        """Test health check endpoint with healthy system"""
        mock_status = {
            "system_status": "operational",
            "agents": {"active": 7, "healthy": 7, "errors": 0},
            "performance": {"success_rate": 0.98, "avg_response_time": 2.1},
            "timestamp": datetime.now().isoformat()
        }
        
        with patch('main.integration_manager') as mock_manager:
            mock_manager.get_system_status = AsyncMock(return_value=mock_status)
            
            response = self.client.get("/health")
            
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["status"] == "healthy"
            assert "system_status" in data
            assert "timestamp" in data
        
        return True
    
    def test_health_endpoint_system_not_initialized(self):
        """Test health check when system is not initialized"""
        with patch('main.integration_manager', None):
            response = self.client.get("/health")
            
            assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
            data = response.json()
            assert "System not initialized" in data["detail"]
        
        return True
    
    def test_health_endpoint_system_error(self):
        """Test health check when system encounters error"""
        with patch('main.integration_manager') as mock_manager:
            mock_manager.get_system_status = AsyncMock(side_effect=Exception("System error"))
            
            response = self.client.get("/health")
            
            assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
            data = response.json()
            assert "Health check failed" in data["detail"]
        
        return True
    
    def test_status_endpoint_detailed(self):
        """Test detailed system status endpoint"""
        detailed_status = {
            "system_status": "operational",
            "agent_status": {
                "orchestrator": {"status": "active", "last_used": "2024-01-15T10:30:00Z", "success_count": 150},
                "weather_intelligence": {"status": "active", "last_used": "2024-01-15T10:28:00Z", "success_count": 89},
                "crop_health_monitor": {"status": "active", "last_used": "2024-01-15T10:25:00Z", "success_count": 203}
            },
            "performance_metrics": {
                "total_requests": 1250,
                "successful_requests": 1225,
                "failed_requests": 25,
                "average_response_time": 2.3,
                "success_rate": 0.98
            },
            "resource_usage": {
                "cpu_usage": 0.35,
                "memory_usage": 0.62,
                "active_workflows": 3
            }
        }
        
        with patch('main.integration_manager') as mock_manager:
            mock_manager.get_system_status = AsyncMock(return_value=detailed_status)
            
            response = self.client.get("/status")
            
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert "agent_status" in data
            assert "performance_metrics" in data
            assert "resource_usage" in data
            assert len(data["agent_status"]) >= 3
        
        return True
    
    def test_workflows_endpoint(self):
        """Test available workflows listing endpoint"""
        mock_workflows = {
            "available_workflows": [
                {
                    "id": "crop_monitoring",
                    "name": "Crop Health Monitoring",
                    "description": "Comprehensive crop health assessment",
                    "estimated_duration": 15,
                    "agents_required": ["crop_health_monitor", "weather_intelligence"]
                },
                {
                    "id": "yield_prediction", 
                    "name": "Yield Prediction",
                    "description": "ML-based yield forecasting",
                    "estimated_duration": 30,
                    "agents_required": ["yield_prediction", "weather_intelligence", "data_analyst"]
                },
                {
                    "id": "carbon_sequestration",
                    "name": "Carbon Sequestration Analysis",
                    "description": "Comprehensive carbon analysis",
                    "estimated_duration": 45,
                    "agents_required": ["soil_carbon_intelligence", "satellite_analyst"]
                }
            ]
        }
        
        with patch('main.integration_manager') as mock_manager:
            mock_manager.list_available_workflows = AsyncMock(return_value=mock_workflows)
            
            response = self.client.get("/workflows")
            
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert "available_workflows" in data
            assert len(data["available_workflows"]) >= 3
        
        return True


class TestAnalysisEndpoints:
    """Test core analysis endpoints"""
    
    def setup_method(self):
        """Setup test client and mock data"""
        self.client = TestClient(app)
        
        # Standard test geometry
        self.test_geometry = {
            "type": "Polygon",
            "coordinates": [[
                [-123.0, 44.0], [-123.0, 44.1],
                [-122.9, 44.1], [-122.9, 44.0],
                [-123.0, 44.0]
            ]]
        }
    
    def test_crop_monitoring_endpoint_success(self):
        """Test successful crop monitoring analysis"""
        request_data = {
            "geometry": self.test_geometry,
            "crop_type": "corn",
            "start_date": "2024-01-01",
            "end_date": "2024-07-01",
            "user_id": "test_user_crop",
            "planting_date": "2024-04-15",
            "alert_thresholds": {
                "health_score_min": 0.7,
                "stress_level_max": 0.4
            }
        }
        
        mock_result = {
            "status": "success",
            "analysis_id": "crop_analysis_12345",
            "workflow_type": "crop_monitoring",
            "execution_time": 145.2,
            "crop_health_analysis": {
                "overall_health_score": 0.87,
                "growth_stage": "reproductive",
                "stress_indicators": {
                    "drought_stress": 0.25,
                    "disease_pressure": 0.10,
                    "nutrient_stress": 0.05
                },
                "vegetation_indices": {
                    "ndvi": 0.82, "evi": 0.68, "savi": 0.75, "ndwi": 0.18
                },
                "early_warnings": [
                    {
                        "alert_type": "water_stress_increasing",
                        "severity": "medium",
                        "confidence": 0.87,
                        "recommended_action": "monitor_irrigation",
                        "timeframe": "next_7_days"
                    }
                ]
            },
            "weather_analysis": {
                "current_conditions": {
                    "temperature": 28.5,
                    "precipitation_7day": 5.2,
                    "humidity": 58,
                    "wind_speed": 3.2
                },
                "agricultural_indices": {
                    "growing_degree_days": 1245,
                    "drought_stress_index": 0.35,
                    "heat_stress_days": 3
                },
                "forecast_7day": {
                    "precipitation_expected": 15.8,
                    "temperature_trend": "cooling",
                    "irrigation_recommendation": "increase_frequency"
                }
            },
            "integrated_recommendations": [
                "Monitor soil moisture levels closely",
                "Consider supplemental irrigation in next 5-7 days",
                "Continue current nutrient management program"
            ],
            "overall_quality_score": 0.92,
            "confidence_level": 0.89
        }
        
        with patch('main.integration_manager') as mock_manager:
            mock_manager.create_execution_context = Mock()
            mock_manager.execute_workflow_by_type = AsyncMock(return_value=mock_result)
            
            response = self.client.post("/analyze/crop-monitoring", json=request_data)
            
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["status"] == "success"
            assert data["workflow_type"] == "crop_monitoring"
            assert "crop_health_analysis" in data
            assert "weather_analysis" in data
            assert data["overall_quality_score"] > 0.9
            assert len(data["integrated_recommendations"]) > 0
        
        return True
    
    def test_crop_monitoring_invalid_request(self):
        """Test crop monitoring with invalid request data"""
        invalid_requests = [
            # Missing required fields
            {
                "geometry": self.test_geometry,
                "crop_type": "corn"
                # Missing start_date, end_date
            },
            # Invalid geometry
            {
                "geometry": {"type": "Invalid", "coordinates": []},
                "crop_type": "corn",
                "start_date": "2024-01-01",
                "end_date": "2024-07-01"
            },
            # Invalid crop type
            {
                "geometry": self.test_geometry,
                "crop_type": "",  # Empty crop type
                "start_date": "2024-01-01", 
                "end_date": "2024-07-01"
            },
            # Invalid date format
            {
                "geometry": self.test_geometry,
                "crop_type": "corn",
                "start_date": "invalid-date",
                "end_date": "2024-07-01"
            }
        ]
        
        for invalid_request in invalid_requests:
            response = self.client.post("/analyze/crop-monitoring", json=invalid_request)
            assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
        
        return True
    
    def test_yield_prediction_endpoint_success(self):
        """Test successful yield prediction analysis"""
        request_data = {
            "geometry": self.test_geometry,
            "crop_type": "soybeans",
            "planting_date": "2024-05-01",
            "expected_harvest_date": "2024-09-15",
            "start_date": "2024-05-01",
            "end_date": "2024-09-15",
            "user_id": "test_user_yield",
            "model_types": ["random_forest", "xgboost", "neural_network"],
            "historical_years": 10
        }
        
        mock_result = {
            "status": "success",
            "analysis_id": "yield_prediction_67890",
            "workflow_type": "yield_prediction", 
            "execution_time": 285.7,
            "ml_prediction": {
                "ensemble_prediction": {
                    "predicted_yield": 3450.0,  # kg/ha
                    "confidence_interval": (3150.0, 3750.0),
                    "prediction_confidence": 0.89
                },
                "individual_models": {
                    "random_forest": {"yield": 3420.0, "confidence": 0.87, "feature_importance": {"ndvi": 0.32}},
                    "xgboost": {"yield": 3480.0, "confidence": 0.91, "feature_importance": {"gdd": 0.28}},
                    "neural_network": {"yield": 3450.0, "confidence": 0.85, "feature_importance": {"precip": 0.22}}
                },
                "model_agreement": 0.94,
                "prediction_uncertainty": 0.11
            },
            "risk_assessment": {
                "overall_risk_level": "low_to_medium",
                "risk_factors": [
                    {
                        "factor": "late_season_drought",
                        "probability": 0.20,
                        "yield_impact": -280.0,
                        "critical_period": "grain_filling",
                        "mitigation": "supplemental_irrigation"
                    },
                    {
                        "factor": "disease_outbreak",
                        "probability": 0.12,
                        "yield_impact": -350.0,
                        "critical_period": "pod_development",
                        "mitigation": "fungicide_application"
                    }
                ],
                "risk_adjusted_yield": 3325.0,
                "scenario_analysis": {
                    "best_case": 3850.0,
                    "most_likely": 3450.0,
                    "worst_case": 2750.0
                }
            },
            "overall_quality_score": 0.91,
            "confidence_level": 0.88
        }
        
        with patch('main.integration_manager') as mock_manager:
            mock_manager.create_execution_context = Mock()
            mock_manager.execute_workflow_by_type = AsyncMock(return_value=mock_result)
            
            response = self.client.post("/analyze/yield-prediction", json=request_data)
            
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["status"] == "success"
            assert "ml_prediction" in data
            assert "risk_assessment" in data
            assert data["ml_prediction"]["predicted_yield"] > 0
            assert len(data["risk_assessment"]["risk_factors"]) > 0
        
        return True
    
    def test_carbon_sequestration_endpoint_success(self):
        """Test successful carbon sequestration analysis"""
        request_data = {
            "geometry": self.test_geometry,
            "land_use_type": "cropland",
            "management_practice": "regenerative",
            "start_date": "2024-01-01",
            "end_date": "2024-12-31",
            "user_id": "test_user_carbon",
            "include_biomass": True,
            "credit_standards": ["verra_vcs", "american_carbon_registry"]
        }
        
        mock_result = {
            "status": "success",
            "analysis_id": "carbon_analysis_13579",
            "workflow_type": "carbon_sequestration",
            "execution_time": 425.1,
            "soil_carbon_analysis": {
                "current_soil_carbon": {
                    "stock_0_30cm": 118.5,  # tonnes C/ha
                    "stock_30_100cm": 92.3,
                    "total_stock": 210.8
                },
                "sequestration_analysis": {
                    "annual_sequestration_rate": 2.8,  # tonnes C/ha/year
                    "management_impact": 1.6,  # additional from regenerative
                    "sequestration_potential_20yr": 52.0,
                    "time_to_saturation": 35  # years
                },
                "carbon_pools": {
                    "active_pool": 0.28,
                    "slow_pool": 0.42,
                    "passive_pool": 0.30
                }
            },
            "biomass_estimation": {
                "above_ground_biomass": 11.7,  # tonnes/ha
                "below_ground_biomass": 2.8,
                "biomass_carbon": 5.4,
                "residue_carbon": 1.8
            },
            "carbon_credit_analysis": {
                "annual_credits": 10.3,  # tonnes CO2e/ha/year
                "total_credits_20yr": 206.0,
                "verification_status": "eligible",
                "standards_compliance": {
                    "verra_vcs": {
                        "compliant": True,
                        "methodology": "VM0017",
                        "estimated_credits": 195.0,
                        "additionality_proven": True
                    },
                    "american_carbon_registry": {
                        "compliant": True,
                        "methodology": "Soil_Carbon_ACR",
                        "estimated_credits": 187.0,
                        "permanence_verified": True
                    }
                },
                "economic_analysis": {
                    "credit_price_per_tonne": 45.0,
                    "gross_revenue_20yr": 9270.0,
                    "verification_costs": 1420.0,
                    "net_revenue": 7850.0,
                    "roi_percentage": 22.5
                }
            },
            "management_recommendations": [
                "Continue no-till practices",
                "Maintain diverse crop rotation",
                "Consider additional cover crops",
                "Monitor soil carbon levels annually"
            ],
            "overall_quality_score": 0.93,
            "confidence_level": 0.90
        }
        
        with patch('main.integration_manager') as mock_manager:
            mock_manager.create_execution_context = Mock()
            mock_manager.execute_workflow_by_type = AsyncMock(return_value=mock_result)
            
            response = self.client.post("/analyze/carbon-sequestration", json=request_data)
            
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["status"] == "success"
            assert "soil_carbon_analysis" in data
            assert "carbon_credit_analysis" in data
            assert data["carbon_credit_analysis"]["annual_credits"] > 0
            assert data["carbon_credit_analysis"]["economic_analysis"]["net_revenue"] > 0
        
        return True
    
    def test_comprehensive_analysis_endpoint_success(self):
        """Test successful comprehensive analysis"""
        request_data = {
            "geometry": self.test_geometry,
            "start_date": "2024-01-01", 
            "end_date": "2024-12-31",
            "user_id": "test_user_comprehensive",
            "priority": "high",
            "quality_requirements": {
                "min_confidence": 0.85,
                "min_data_completeness": 0.90
            }
        }
        
        mock_result = {
            "status": "success",
            "analysis_id": "comprehensive_24680",
            "workflow_type": "comprehensive_analysis",
            "execution_time": 850.3,
            "comprehensive_analysis": {
                "crop_health_summary": {
                    "overall_score": 0.87,
                    "risk_level": "low",
                    "management_quality": "excellent",
                    "key_issues": ["minor_water_stress"]
                },
                "yield_forecast_summary": {
                    "expected_yield": 8750.0,
                    "confidence": 0.89,
                    "risk_adjusted": 8450.0,
                    "yield_potential": "above_average"
                },
                "carbon_potential_summary": {
                    "sequestration_rate": 2.5,
                    "credit_revenue_annual": 6800.0,
                    "sustainability_score": 0.91,
                    "improvement_potential": "high"
                },
                "weather_impact_summary": {
                    "current_conditions": "favorable",
                    "seasonal_outlook": "positive",
                    "risk_factors": ["late_summer_drought_risk"],
                    "adaptation_needs": ["water_management"]
                },
                "economic_analysis_summary": {
                    "profitability_score": 0.85,
                    "risk_adjusted_roi": 0.78,
                    "sustainability_premium": 0.12,
                    "market_outlook": "positive"
                }
            },
            "cross_domain_insights": [
                "Strong correlation between soil health and carbon potential",
                "Weather patterns support above-average yield expectations", 
                "Carbon credit revenue could offset 15% of production costs",
                "Integrated management approach showing excellent results"
            ],
            "integrated_recommendations": [
                "Maintain current sustainable practices",
                "Consider carbon credit program enrollment",
                "Implement precision water management",
                "Monitor late-season weather patterns closely"
            ],
            "priority_actions": [
                {
                    "action": "water_management_optimization",
                    "urgency": "medium",
                    "impact": "high",
                    "timeframe": "next_30_days"
                },
                {
                    "action": "carbon_credit_program_evaluation", 
                    "urgency": "low",
                    "impact": "medium",
                    "timeframe": "next_90_days"
                }
            ],
            "overall_quality_score": 0.91,
            "confidence_level": 0.88
        }
        
        with patch('main.integration_manager') as mock_manager:
            mock_manager.create_execution_context = Mock()
            mock_manager.execute_workflow_by_type = AsyncMock(return_value=mock_result)
            
            response = self.client.post("/analyze/comprehensive", json=request_data)
            
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["status"] == "success"
            assert "comprehensive_analysis" in data
            assert "cross_domain_insights" in data
            assert "integrated_recommendations" in data
            assert len(data["cross_domain_insights"]) > 0
            assert len(data["integrated_recommendations"]) > 0
        
        return True
    
    def test_analysis_endpoint_errors(self):
        """Test analysis endpoint error handling"""
        # Test system not initialized
        with patch('main.integration_manager', None):
            response = self.client.post("/analyze/crop-monitoring", json={
                "geometry": self.test_geometry,
                "crop_type": "corn",
                "start_date": "2024-01-01",
                "end_date": "2024-07-01"
            })
            
            assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        
        # Test analysis execution failure
        with patch('main.integration_manager') as mock_manager:
            mock_manager.create_execution_context = Mock()
            mock_manager.execute_workflow_by_type = AsyncMock(side_effect=Exception("Analysis failed"))
            
            response = self.client.post("/analyze/crop-monitoring", json={
                "geometry": self.test_geometry,
                "crop_type": "corn",
                "start_date": "2024-01-01",
                "end_date": "2024-07-01"
            })
            
            assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
            assert "Analysis failed" in response.json()["detail"]
        
        return True


class TestGenericWorkflowEndpoint:
    """Test generic workflow execution endpoint"""
    
    def setup_method(self):
        """Setup test client"""
        self.client = TestClient(app)
    
    def test_execute_workflow_success(self):
        """Test successful generic workflow execution"""
        request_data = {
            "template_id": "custom_analysis_template",
            "context": {
                "user_id": "test_user_generic",
                "geometry": {
                    "type": "Point", 
                    "coordinates": [-123.0, 44.0]
                },
                "parameters": {
                    "analysis_type": "custom",
                    "focus_areas": ["sustainability", "productivity"]
                },
                "quality_requirements": {
                    "min_confidence": 0.80
                }
            },
            "execution_mode": "hybrid",
            "priority": "medium"
        }
        
        mock_result = {
            "status": "success",
            "analysis_id": "generic_workflow_98765",
            "template_id": "custom_analysis_template",
            "execution_time": 320.5,
            "custom_analysis_results": {
                "sustainability_score": 0.88,
                "productivity_score": 0.85,
                "integrated_score": 0.865
            },
            "recommendations": [
                "Focus on water use efficiency",
                "Consider diversified crop rotation"
            ],
            "overall_quality_score": 0.89
        }
        
        with patch('main.integration_manager') as mock_manager:
            mock_manager.execute_workflow = AsyncMock(return_value=mock_result)
            
            response = self.client.post("/execute-workflow", json=request_data)
            
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["status"] == "success"
            assert data["template_id"] == "custom_analysis_template"
        
        return True
    
    def test_execute_workflow_invalid_request(self):
        """Test generic workflow execution with invalid request"""
        invalid_request = {
            "template_id": "",  # Empty template ID
            "context": {},  # Empty context
            "execution_mode": "invalid_mode"  # Invalid mode
        }
        
        response = self.client.post("/execute-workflow", json=invalid_request)
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
        
        return True


class TestAgentEndpoints:
    """Test agent-specific endpoints"""
    
    def setup_method(self):
        """Setup test client"""
        self.client = TestClient(app)
    
    def test_list_agents_success(self):
        """Test listing all available agents"""
        mock_status = {
            "agent_status": {
                "orchestrator": {
                    "status": "active",
                    "last_used": "2024-01-15T10:30:00Z",
                    "success_count": 150,
                    "error_count": 2,
                    "performance_metrics": {"avg_response_time": 1.8}
                },
                "weather_intelligence": {
                    "status": "active",
                    "last_used": "2024-01-15T10:28:00Z", 
                    "success_count": 89,
                    "error_count": 1,
                    "performance_metrics": {"avg_response_time": 2.3}
                },
                "crop_health_monitor": {
                    "status": "active",
                    "last_used": "2024-01-15T10:25:00Z",
                    "success_count": 203,
                    "error_count": 5,
                    "performance_metrics": {"avg_response_time": 3.1}
                }
            }
        }
        
        with patch('main.integration_manager') as mock_manager:
            mock_manager.get_system_status = AsyncMock(return_value=mock_status)
            
            response = self.client.get("/agents")
            
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert len(data) >= 3
            assert "orchestrator" in data
            assert "weather_intelligence" in data
            assert "crop_health_monitor" in data
        
        return True
    
    def test_get_specific_agent_status(self):
        """Test getting specific agent status"""
        mock_agent_instance = Mock()
        mock_agent_instance.status = "active"
        mock_agent_instance.last_used = datetime.now()
        mock_agent_instance.success_count = 150
        mock_agent_instance.error_count = 2
        mock_agent_instance.performance_metrics = {"avg_response_time": 1.8, "success_rate": 0.987}
        
        # Mock detailed status method
        mock_agent_instance.instance.get_agent_status = Mock(return_value={
            "specialized_capabilities": ["task_decomposition", "resource_allocation"],
            "current_workload": 3,
            "memory_usage": "45MB",
            "model_performance": {"accuracy": 0.92, "efficiency": 0.88}
        })
        
        with patch('main.integration_manager') as mock_manager:
            mock_manager.agent_instances = {
                AgentRole.ORCHESTRATOR: mock_agent_instance
            }
            
            response = self.client.get("/agents/orchestrator")
            
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["agent_role"] == "orchestrator"
            assert data["status"] == "active"
            assert data["success_count"] == 150
            assert "detailed_status" in data
        
        return True
    
    def test_get_invalid_agent_status(self):
        """Test getting status for invalid agent"""
        with patch('main.integration_manager') as mock_manager:
            mock_manager.agent_instances = {}
            
            response = self.client.get("/agents/invalid_agent")
            
            assert response.status_code == status.HTTP_404_NOT_FOUND
            assert "Invalid agent role" in response.json()["detail"]
        
        return True


class TestRootAndUtilityEndpoints:
    """Test root and utility endpoints"""
    
    def setup_method(self):
        """Setup test client"""
        self.client = TestClient(app)
    
    def test_root_endpoint(self):
        """Test root endpoint system information"""
        response = self.client.get("/")
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["system"] == "SEPAL Multi-Agent Agricultural Intelligence System"
        assert data["version"] == "1.0.0"
        assert "capabilities" in data
        assert "endpoints" in data
        assert len(data["capabilities"]) >= 6
        assert len(data["endpoints"]) >= 6
        
        return True
    
    def test_sample_analysis_endpoint(self):
        """Test sample analysis endpoint"""
        mock_result = {
            "status": "success",
            "analysis_id": "sample_test_001",
            "crop_health": {"health_score": 0.85},
            "execution_time": 125.3,
            "quality_score": 0.91
        }
        
        with patch('main.integration_manager') as mock_manager:
            mock_manager.create_execution_context = Mock()
            mock_manager.execute_workflow_by_type = AsyncMock(return_value=mock_result)
            
            response = self.client.post("/test/sample-analysis")
            
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["test_status"] == "success"
            assert "result" in data
        
        return True
    
    def test_sample_analysis_failure(self):
        """Test sample analysis endpoint with failure"""
        with patch('main.integration_manager') as mock_manager:
            mock_manager.create_execution_context = Mock()
            mock_manager.execute_workflow_by_type = AsyncMock(side_effect=Exception("Test failure"))
            
            response = self.client.post("/test/sample-analysis")
            
            assert response.status_code == status.HTTP_200_OK  # Endpoint handles errors gracefully
            data = response.json()
            assert data["test_status"] == "failed"
            assert "Test failure" in data["message"]
        
        return True


def run_api_endpoint_tests():
    """
    Execute comprehensive API endpoint tests
    """
    test_results = []
    
    print("🌐 Starting API Endpoints and Server Functionality Tests...")
    
    # Health and Status Endpoints
    print("\n💚 Testing Health & Status Endpoints...")
    health_tests = TestHealthAndStatusEndpoints()
    try:
        test_results.append(("Health Endpoint - Success", health_tests.test_health_endpoint_success()))
        test_results.append(("Health Endpoint - Not Initialized", health_tests.test_health_endpoint_system_not_initialized()))
        test_results.append(("Health Endpoint - System Error", health_tests.test_health_endpoint_system_error()))
        test_results.append(("Status Endpoint - Detailed", health_tests.test_status_endpoint_detailed()))
        test_results.append(("Workflows Endpoint", health_tests.test_workflows_endpoint()))
    except Exception as e:
        test_results.append(("Health & Status Tests", False))
    
    # Analysis Endpoints
    print("\n📊 Testing Analysis Endpoints...")
    analysis_tests = TestAnalysisEndpoints()
    try:
        test_results.append(("Crop Monitoring - Success", analysis_tests.test_crop_monitoring_endpoint_success()))
        test_results.append(("Crop Monitoring - Invalid Request", analysis_tests.test_crop_monitoring_invalid_request()))
        test_results.append(("Yield Prediction - Success", analysis_tests.test_yield_prediction_endpoint_success()))
        test_results.append(("Carbon Sequestration - Success", analysis_tests.test_carbon_sequestration_endpoint_success()))
        test_results.append(("Comprehensive Analysis - Success", analysis_tests.test_comprehensive_analysis_endpoint_success()))
        test_results.append(("Analysis Endpoints - Error Handling", analysis_tests.test_analysis_endpoint_errors()))
    except Exception as e:
        test_results.append(("Analysis Endpoints Tests", False))
    
    # Generic Workflow Endpoint
    print("\n⚙️ Testing Generic Workflow Endpoint...")
    workflow_tests = TestGenericWorkflowEndpoint()
    try:
        test_results.append(("Generic Workflow - Success", workflow_tests.test_execute_workflow_success()))
        test_results.append(("Generic Workflow - Invalid Request", workflow_tests.test_execute_workflow_invalid_request()))
    except Exception as e:
        test_results.append(("Generic Workflow Tests", False))
    
    # Agent Endpoints
    print("\n🤖 Testing Agent-Specific Endpoints...")
    agent_tests = TestAgentEndpoints()
    try:
        test_results.append(("List Agents", agent_tests.test_list_agents_success()))
        test_results.append(("Get Specific Agent Status", agent_tests.test_get_specific_agent_status()))
        test_results.append(("Invalid Agent Status", agent_tests.test_get_invalid_agent_status()))
    except Exception as e:
        test_results.append(("Agent Endpoints Tests", False))
    
    # Utility Endpoints
    print("\n🔧 Testing Utility Endpoints...")
    utility_tests = TestRootAndUtilityEndpoints()
    try:
        test_results.append(("Root Endpoint", utility_tests.test_root_endpoint()))
        test_results.append(("Sample Analysis - Success", utility_tests.test_sample_analysis_endpoint()))
        test_results.append(("Sample Analysis - Failure", utility_tests.test_sample_analysis_failure()))
    except Exception as e:
        test_results.append(("Utility Endpoints Tests", False))
    
    # Print Results
    print("\n" + "="*60)
    print("🔍 API ENDPOINTS TEST RESULTS")
    print("="*60)
    
    passed = sum(1 for _, result in test_results if result)
    failed = len(test_results) - passed
    
    for test_name, result in test_results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} - {test_name}")
    
    print(f"\n📊 SUMMARY: {passed}/{len(test_results)} tests passed")
    print(f"✅ Passed: {passed}")
    print(f"❌ Failed: {failed}")
    print(f"📈 Success Rate: {(passed/len(test_results)*100):.1f}%")
    
    all_tests_passed = failed == 0
    
    if all_tests_passed:
        print("\n🎉 ALL API ENDPOINT TESTS PASSED!")
    else:
        print(f"\n⚠️  {failed} API endpoint test(s) failed.")
    
    return all_tests_passed


if __name__ == "__main__":
    success = run_api_endpoint_tests()
    sys.exit(0 if success else 1)