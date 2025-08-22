"""
Workflow Templates - Pre-defined Agricultural Analysis Workflows
Comprehensive workflow orchestration for multi-agent agricultural intelligence
"""

import json
import asyncio
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
from abc import ABC, abstractmethod

from config import SEPALAgentConfig, AgentRole

class WorkflowType(Enum):
    CROP_MONITORING = "crop_monitoring"
    YIELD_PREDICTION = "yield_prediction"
    CARBON_SEQUESTRATION = "carbon_sequestration"
    COMPREHENSIVE_ANALYSIS = "comprehensive_analysis"
    EARLY_WARNING = "early_warning"
    SEASONAL_PLANNING = "seasonal_planning"
    RISK_ASSESSMENT = "risk_assessment"
    QUALITY_AUDIT = "quality_audit"

class WorkflowStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

class TaskPriority(Enum):
    CRITICAL = 1
    HIGH = 2
    MEDIUM = 3
    LOW = 4

@dataclass
class WorkflowStep:
    """Individual workflow step definition"""
    step_id: str
    agent_role: AgentRole
    task_description: str
    parameters: Dict[str, Any]
    dependencies: List[str]
    estimated_duration_minutes: int
    priority: TaskPriority
    retry_count: int = 3
    timeout_minutes: int = 30
    required_outputs: List[str] = None
    optional_outputs: List[str] = None

@dataclass
class WorkflowTemplate:
    """Complete workflow template definition"""
    template_id: str
    name: str
    description: str
    workflow_type: WorkflowType
    version: str
    steps: List[WorkflowStep]
    estimated_total_duration: int
    success_criteria: Dict[str, Any]
    failure_conditions: List[str]
    quality_requirements: Dict[str, Any]
    metadata: Dict[str, Any]

@dataclass
class WorkflowExecution:
    """Workflow execution instance"""
    execution_id: str
    template: WorkflowTemplate
    status: WorkflowStatus
    start_time: datetime
    end_time: Optional[datetime]
    current_step: Optional[str]
    completed_steps: List[str]
    failed_steps: List[str]
    results: Dict[str, Any]
    quality_assessment: Optional[Dict[str, Any]]
    errors: List[Dict[str, Any]]
    context: Dict[str, Any]

class BaseWorkflowTemplate(ABC):
    """Base class for workflow templates"""
    
    def __init__(self, config: SEPALAgentConfig):
        self.config = config
    
    @abstractmethod
    def create_template(self) -> WorkflowTemplate:
        """Create workflow template"""
        pass
    
    def create_step(self, step_id: str, agent_role: AgentRole, 
                   task_description: str, parameters: Dict[str, Any],
                   dependencies: List[str] = None, 
                   estimated_duration: int = 10,
                   priority: TaskPriority = TaskPriority.MEDIUM) -> WorkflowStep:
        """Helper method to create workflow steps"""
        
        return WorkflowStep(
            step_id=step_id,
            agent_role=agent_role,
            task_description=task_description,
            parameters=parameters,
            dependencies=dependencies or [],
            estimated_duration_minutes=estimated_duration,
            priority=priority
        )

class CropMonitoringWorkflowTemplate(BaseWorkflowTemplate):
    """Comprehensive crop monitoring workflow"""
    
    def create_template(self) -> WorkflowTemplate:
        """Create crop monitoring workflow template"""
        
        steps = [
            # Step 1: Weather Intelligence
            self.create_step(
                step_id="weather_analysis",
                agent_role=AgentRole.WEATHER_INTELLIGENCE,
                task_description="Analyze current weather conditions and agricultural indices",
                parameters={
                    "data_sources": ["NOAA", "ERA5", "ECMWF"],
                    "parameters": ["temperature", "precipitation", "humidity", "wind_speed", "solar_radiation"],
                    "agricultural_indices": True,
                    "forecast_horizon_days": 14
                },
                estimated_duration=8,
                priority=TaskPriority.HIGH
            ),
            
            # Step 2: Satellite Analysis (Parallel with weather)
            self.create_step(
                step_id="satellite_analysis",
                agent_role=AgentRole.SATELLITE_ANALYST,
                task_description="Analyze satellite imagery for vegetation indices and crop conditions",
                parameters={
                    "satellites": ["Sentinel-2", "Landsat-8"],
                    "indices": ["NDVI", "NDWI", "SAVI", "EVI", "MSAVI"],
                    "cloud_threshold": 20,
                    "time_series_analysis": True
                },
                estimated_duration=15,
                priority=TaskPriority.HIGH
            ),
            
            # Step 3: Multi-Modal Fusion
            self.create_step(
                step_id="data_fusion",
                agent_role=AgentRole.MULTI_MODAL_FUSION,
                task_description="Fuse weather and satellite data for comprehensive analysis",
                parameters={
                    "fusion_method": "temporal_correlation",
                    "correlation_analysis": True,
                    "anomaly_detection": True,
                    "temporal_alignment": True
                },
                dependencies=["weather_analysis", "satellite_analysis"],
                estimated_duration=12,
                priority=TaskPriority.HIGH
            ),
            
            # Step 4: Crop Health Assessment
            self.create_step(
                step_id="health_assessment",
                agent_role=AgentRole.CROP_HEALTH_MONITOR,
                task_description="Comprehensive crop health assessment with early warning",
                parameters={
                    "stress_detection": True,
                    "growth_stage_tracking": True,
                    "early_warning": True,
                    "include_predictions": True,
                    "alert_thresholds": "standard"
                },
                dependencies=["data_fusion"],
                estimated_duration=18,
                priority=TaskPriority.CRITICAL
            ),
            
            # Step 5: Quality Assurance
            self.create_step(
                step_id="quality_validation",
                agent_role=AgentRole.QUALITY_ASSURANCE,
                task_description="Validate results quality and consistency",
                parameters={
                    "cross_validation": True,
                    "confidence_level": 0.95,
                    "strict_mode": False,
                    "include_recommendations": True
                },
                dependencies=["health_assessment"],
                estimated_duration=8,
                priority=TaskPriority.MEDIUM
            )
        ]
        
        return WorkflowTemplate(
            template_id="crop_monitoring_v1.0",
            name="Comprehensive Crop Monitoring",
            description="Multi-modal crop health monitoring with weather correlation and early warning",
            workflow_type=WorkflowType.CROP_MONITORING,
            version="1.0",
            steps=steps,
            estimated_total_duration=61,  # Sum of parallel execution
            success_criteria={
                "minimum_confidence": 0.85,
                "required_outputs": ["health_score", "growth_stage", "alerts", "recommendations"],
                "quality_gate_pass": True
            },
            failure_conditions=[
                "critical_data_unavailable",
                "confidence_below_threshold",
                "quality_gate_failure"
            ],
            quality_requirements={
                "minimum_overall_score": 0.8,
                "minimum_accuracy": 0.85,
                "minimum_completeness": 0.9
            },
            metadata={
                "use_cases": ["routine_monitoring", "early_warning", "growth_tracking"],
                "suitable_crops": "all",
                "frequency": "weekly_to_monthly"
            }
        )

class YieldPredictionWorkflowTemplate(BaseWorkflowTemplate):
    """ML-based yield prediction workflow"""
    
    def create_template(self) -> WorkflowTemplate:
        """Create yield prediction workflow template"""
        
        steps = [
            # Step 1: Historical Data Analysis
            self.create_step(
                step_id="historical_analysis",
                agent_role=AgentRole.DATA_ANALYST,
                task_description="Analyze historical yield patterns and trends",
                parameters={
                    "years_back": 10,
                    "trend_analysis": True,
                    "weather_correlation": True,
                    "yield_variability_analysis": True
                },
                estimated_duration=20,
                priority=TaskPriority.HIGH
            ),
            
            # Step 2: Weather Intelligence (Parallel)
            self.create_step(
                step_id="weather_analysis",
                agent_role=AgentRole.WEATHER_INTELLIGENCE,
                task_description="Comprehensive weather analysis for yield prediction",
                parameters={
                    "seasonal_analysis": True,
                    "agricultural_indices": True,
                    "forecast_integration": True,
                    "climate_correlations": True
                },
                estimated_duration=12,
                priority=TaskPriority.HIGH
            ),
            
            # Step 3: Current Season Assessment
            self.create_step(
                step_id="current_season_analysis",
                agent_role=AgentRole.CROP_HEALTH_MONITOR,
                task_description="Assess current season crop conditions",
                parameters={
                    "comprehensive_assessment": True,
                    "yield_impact_analysis": True,
                    "stress_quantification": True
                },
                dependencies=["weather_analysis"],
                estimated_duration=15,
                priority=TaskPriority.HIGH
            ),
            
            # Step 4: Multi-Modal Fusion
            self.create_step(
                step_id="data_integration",
                agent_role=AgentRole.MULTI_MODAL_FUSION,
                task_description="Integrate historical, weather, and current season data",
                parameters={
                    "historical_integration": True,
                    "yield_correlation_analysis": True,
                    "feature_engineering": True
                },
                dependencies=["historical_analysis", "current_season_analysis"],
                estimated_duration=18,
                priority=TaskPriority.HIGH
            ),
            
            # Step 5: Yield Prediction
            self.create_step(
                step_id="yield_prediction",
                agent_role=AgentRole.YIELD_PREDICTION,
                task_description="Generate ML-based yield predictions with uncertainty quantification",
                parameters={
                    "model_types": ["ensemble"],
                    "confidence_level": 0.9,
                    "include_uncertainty": True,
                    "scenario_analysis": True,
                    "market_analysis": True
                },
                dependencies=["data_integration"],
                estimated_duration=25,
                priority=TaskPriority.CRITICAL
            ),
            
            # Step 6: Quality Assurance
            self.create_step(
                step_id="prediction_validation",
                agent_role=AgentRole.QUALITY_ASSURANCE,
                task_description="Validate prediction quality and model performance",
                parameters={
                    "model_validation": True,
                    "uncertainty_assessment": True,
                    "cross_validation": True,
                    "historical_accuracy_check": True
                },
                dependencies=["yield_prediction"],
                estimated_duration=12,
                priority=TaskPriority.MEDIUM
            )
        ]
        
        return WorkflowTemplate(
            template_id="yield_prediction_v1.0",
            name="ML-Based Yield Prediction",
            description="Comprehensive yield forecasting using ensemble ML models with uncertainty quantification",
            workflow_type=WorkflowType.YIELD_PREDICTION,
            version="1.0",
            steps=steps,
            estimated_total_duration=102,
            success_criteria={
                "minimum_confidence": 0.8,
                "required_outputs": ["predicted_yield", "confidence_interval", "risk_assessment"],
                "model_performance": {"accuracy": 0.85, "r2": 0.7}
            },
            failure_conditions=[
                "insufficient_historical_data",
                "model_convergence_failure",
                "extreme_uncertainty"
            ],
            quality_requirements={
                "minimum_overall_score": 0.85,
                "minimum_accuracy": 0.85,
                "maximum_uncertainty": 0.3
            },
            metadata={
                "use_cases": ["harvest_planning", "market_preparation", "insurance"],
                "optimal_timing": "mid_to_late_season",
                "update_frequency": "bi_weekly"
            }
        )

class CarbonSequestrationWorkflowTemplate(BaseWorkflowTemplate):
    """Carbon sequestration analysis and optimization workflow"""
    
    def create_template(self) -> WorkflowTemplate:
        """Create carbon sequestration workflow template"""
        
        steps = [
            # Step 1: Satellite Analysis for Biomass
            self.create_step(
                step_id="biomass_analysis",
                agent_role=AgentRole.SATELLITE_ANALYST,
                task_description="Analyze satellite imagery for biomass estimation",
                parameters={
                    "biomass_modeling": True,
                    "vegetation_indices": ["NDVI", "EVI", "SAVI"],
                    "temporal_analysis": True,
                    "change_detection": True
                },
                estimated_duration=18,
                priority=TaskPriority.HIGH
            ),
            
            # Step 2: Soil Carbon Intelligence
            self.create_step(
                step_id="soil_carbon_analysis",
                agent_role=AgentRole.SOIL_CARBON_INTELLIGENCE,
                task_description="Comprehensive soil carbon assessment and sequestration modeling",
                parameters={
                    "include_biomass": True,
                    "credit_standards": ["verra_vcs", "gold_standard"],
                    "scenario_analysis": True,
                    "monitoring_plan": True,
                    "management_optimization": True
                },
                dependencies=["biomass_analysis"],
                estimated_duration=35,
                priority=TaskPriority.CRITICAL
            ),
            
            # Step 3: Weather Correlation
            self.create_step(
                step_id="climate_correlation",
                agent_role=AgentRole.WEATHER_INTELLIGENCE,
                task_description="Analyze climate impacts on carbon sequestration",
                parameters={
                    "carbon_correlation": True,
                    "seasonal_analysis": True,
                    "drought_impact_assessment": True
                },
                estimated_duration=12,
                priority=TaskPriority.MEDIUM
            ),
            
            # Step 4: Multi-Modal Integration
            self.create_step(
                step_id="carbon_data_fusion",
                agent_role=AgentRole.MULTI_MODAL_FUSION,
                task_description="Integrate carbon, biomass, and climate data",
                parameters={
                    "carbon_focused_fusion": True,
                    "temporal_correlation": True,
                    "management_impact_analysis": True
                },
                dependencies=["soil_carbon_analysis", "climate_correlation"],
                estimated_duration=15,
                priority=TaskPriority.HIGH
            ),
            
            # Step 5: Quality Validation
            self.create_step(
                step_id="carbon_quality_check",
                agent_role=AgentRole.QUALITY_ASSURANCE,
                task_description="Validate carbon analysis quality for credit eligibility",
                parameters={
                    "carbon_credit_validation": True,
                    "uncertainty_assessment": True,
                    "methodology_compliance": True
                },
                dependencies=["carbon_data_fusion"],
                estimated_duration=15,
                priority=TaskPriority.HIGH
            )
        ]
        
        return WorkflowTemplate(
            template_id="carbon_sequestration_v1.0",
            name="Carbon Sequestration Analysis",
            description="Comprehensive carbon stock assessment with credit potential and management optimization",
            workflow_type=WorkflowType.CARBON_SEQUESTRATION,
            version="1.0",
            steps=steps,
            estimated_total_duration=95,
            success_criteria={
                "carbon_assessment_complete": True,
                "credit_eligibility_determined": True,
                "management_recommendations": True,
                "quality_validated": True
            },
            failure_conditions=[
                "insufficient_soil_data",
                "biomass_estimation_failure",
                "credit_standard_non_compliance"
            ],
            quality_requirements={
                "minimum_overall_score": 0.88,
                "carbon_measurement_accuracy": 0.9,
                "uncertainty_threshold": 0.2
            },
            metadata={
                "use_cases": ["carbon_credits", "sustainability_reporting", "management_optimization"],
                "applicable_practices": ["regenerative", "conservation", "agroforestry"],
                "verification_ready": True
            }
        )

class ComprehensiveAnalysisWorkflowTemplate(BaseWorkflowTemplate):
    """Comprehensive multi-domain analysis workflow"""
    
    def create_template(self) -> WorkflowTemplate:
        """Create comprehensive analysis workflow template"""
        
        steps = [
            # Step 1: Weather Intelligence Foundation
            self.create_step(
                step_id="comprehensive_weather",
                agent_role=AgentRole.WEATHER_INTELLIGENCE,
                task_description="Comprehensive weather and climate analysis",
                parameters={
                    "multi_source_fusion": True,
                    "historical_analysis": True,
                    "forecast_integration": True,
                    "extreme_event_analysis": True
                },
                estimated_duration=15,
                priority=TaskPriority.HIGH
            ),
            
            # Step 2: Satellite Analysis (Parallel)
            self.create_step(
                step_id="comprehensive_satellite",
                agent_role=AgentRole.SATELLITE_ANALYST,
                task_description="Comprehensive satellite-based analysis",
                parameters={
                    "multi_spectral_analysis": True,
                    "time_series_analysis": True,
                    "change_detection": True,
                    "anomaly_detection": True
                },
                estimated_duration=25,
                priority=TaskPriority.HIGH
            ),
            
            # Step 3: Multi-Modal Fusion
            self.create_step(
                step_id="comprehensive_fusion",
                agent_role=AgentRole.MULTI_MODAL_FUSION,
                task_description="Advanced multi-modal data fusion and correlation analysis",
                parameters={
                    "comprehensive_correlation": True,
                    "pattern_recognition": True,
                    "predictive_analytics": True,
                    "uncertainty_quantification": True
                },
                dependencies=["comprehensive_weather", "comprehensive_satellite"],
                estimated_duration=20,
                priority=TaskPriority.CRITICAL
            ),
            
            # Step 4: Crop Health Assessment
            self.create_step(
                step_id="comprehensive_health",
                agent_role=AgentRole.CROP_HEALTH_MONITOR,
                task_description="Comprehensive crop health and stress analysis",
                parameters={
                    "multi_crop_analysis": True,
                    "comprehensive_stress_detection": True,
                    "predictive_health_modeling": True,
                    "management_optimization": True
                },
                dependencies=["comprehensive_fusion"],
                estimated_duration=22,
                priority=TaskPriority.HIGH
            ),
            
            # Step 5: Yield Prediction
            self.create_step(
                step_id="comprehensive_yield",
                agent_role=AgentRole.YIELD_PREDICTION,
                task_description="Advanced yield prediction with comprehensive modeling",
                parameters={
                    "ensemble_modeling": True,
                    "uncertainty_analysis": True,
                    "scenario_modeling": True,
                    "market_integration": True
                },
                dependencies=["comprehensive_health"],
                estimated_duration=30,
                priority=TaskPriority.HIGH
            ),
            
            # Step 6: Carbon Analysis (Parallel with yield)
            self.create_step(
                step_id="comprehensive_carbon",
                agent_role=AgentRole.SOIL_CARBON_INTELLIGENCE,
                task_description="Comprehensive carbon sequestration and sustainability analysis",
                parameters={
                    "comprehensive_carbon_modeling": True,
                    "credit_optimization": True,
                    "sustainability_metrics": True,
                    "management_scenarios": True
                },
                dependencies=["comprehensive_fusion"],
                estimated_duration=35,
                priority=TaskPriority.MEDIUM
            ),
            
            # Step 7: Quality Assurance
            self.create_step(
                step_id="comprehensive_qa",
                agent_role=AgentRole.QUALITY_ASSURANCE,
                task_description="Comprehensive quality validation across all domains",
                parameters={
                    "multi_domain_validation": True,
                    "comprehensive_cross_validation": True,
                    "uncertainty_assessment": True,
                    "confidence_scoring": True
                },
                dependencies=["comprehensive_yield", "comprehensive_carbon"],
                estimated_duration=25,
                priority=TaskPriority.CRITICAL
            )
        ]
        
        return WorkflowTemplate(
            template_id="comprehensive_analysis_v1.0",
            name="Comprehensive Agricultural Intelligence Analysis",
            description="Complete multi-domain analysis covering crop health, yield, carbon, and sustainability",
            workflow_type=WorkflowType.COMPREHENSIVE_ANALYSIS,
            version="1.0",
            steps=steps,
            estimated_total_duration=172,
            success_criteria={
                "all_domains_analyzed": True,
                "cross_domain_validation": True,
                "comprehensive_recommendations": True,
                "quality_threshold_met": True
            },
            failure_conditions=[
                "critical_data_unavailable",
                "multiple_agent_failures",
                "quality_threshold_not_met"
            ],
            quality_requirements={
                "minimum_overall_score": 0.9,
                "minimum_accuracy": 0.88,
                "cross_domain_consistency": 0.85
            },
            metadata={
                "use_cases": ["research", "comprehensive_reporting", "strategic_planning"],
                "complexity": "high",
                "resource_intensive": True
            }
        )

class WorkflowTemplateManager:
    """Manages workflow templates and execution"""
    
    def __init__(self, config: SEPALAgentConfig):
        self.config = config
        self.templates = {}
        self.executions = {}
        
        # Initialize built-in templates
        self._initialize_templates()
    
    def _initialize_templates(self):
        """Initialize built-in workflow templates"""
        
        template_classes = [
            CropMonitoringWorkflowTemplate,
            YieldPredictionWorkflowTemplate, 
            CarbonSequestrationWorkflowTemplate,
            ComprehensiveAnalysisWorkflowTemplate
        ]
        
        for template_class in template_classes:
            template_instance = template_class(self.config)
            template = template_instance.create_template()
            self.templates[template.template_id] = template
    
    def get_template(self, template_id: str) -> Optional[WorkflowTemplate]:
        """Get workflow template by ID"""
        return self.templates.get(template_id)
    
    def list_templates(self) -> List[Dict[str, Any]]:
        """List all available workflow templates"""
        
        return [
            {
                "template_id": template.template_id,
                "name": template.name,
                "description": template.description,
                "workflow_type": template.workflow_type.value,
                "version": template.version,
                "estimated_duration": template.estimated_total_duration,
                "step_count": len(template.steps),
                "complexity": template.metadata.get("complexity", "medium")
            }
            for template in self.templates.values()
        ]
    
    def get_templates_by_type(self, workflow_type: WorkflowType) -> List[WorkflowTemplate]:
        """Get templates by workflow type"""
        
        return [
            template for template in self.templates.values()
            if template.workflow_type == workflow_type
        ]
    
    def create_custom_template(self, template_data: Dict[str, Any]) -> WorkflowTemplate:
        """Create custom workflow template"""
        
        # Parse steps
        steps = []
        for step_data in template_data.get("steps", []):
            step = WorkflowStep(
                step_id=step_data["step_id"],
                agent_role=AgentRole(step_data["agent_role"]),
                task_description=step_data["task_description"],
                parameters=step_data.get("parameters", {}),
                dependencies=step_data.get("dependencies", []),
                estimated_duration_minutes=step_data.get("estimated_duration", 10),
                priority=TaskPriority(step_data.get("priority", 3))
            )
            steps.append(step)
        
        # Create template
        template = WorkflowTemplate(
            template_id=template_data["template_id"],
            name=template_data["name"],
            description=template_data["description"],
            workflow_type=WorkflowType(template_data["workflow_type"]),
            version=template_data.get("version", "1.0"),
            steps=steps,
            estimated_total_duration=template_data.get("estimated_total_duration", 60),
            success_criteria=template_data.get("success_criteria", {}),
            failure_conditions=template_data.get("failure_conditions", []),
            quality_requirements=template_data.get("quality_requirements", {}),
            metadata=template_data.get("metadata", {})
        )
        
        # Store template
        self.templates[template.template_id] = template
        
        return template
    
    def validate_template(self, template: WorkflowTemplate) -> Dict[str, Any]:
        """Validate workflow template"""
        
        validation_results = {
            "valid": True,
            "warnings": [],
            "errors": []
        }
        
        # Check for circular dependencies
        if self._has_circular_dependencies(template.steps):
            validation_results["valid"] = False
            validation_results["errors"].append("Circular dependencies detected in workflow steps")
        
        # Check for unreachable steps
        unreachable_steps = self._find_unreachable_steps(template.steps)
        if unreachable_steps:
            validation_results["warnings"].append(f"Unreachable steps detected: {unreachable_steps}")
        
        # Check step consistency
        step_issues = self._validate_steps(template.steps)
        validation_results["warnings"].extend(step_issues)
        
        return validation_results
    
    def _has_circular_dependencies(self, steps: List[WorkflowStep]) -> bool:
        """Check for circular dependencies in workflow steps"""
        
        # Build dependency graph
        graph = {}
        for step in steps:
            graph[step.step_id] = step.dependencies
        
        # Check for cycles using DFS
        visited = set()
        rec_stack = set()
        
        def has_cycle(node):
            if node not in visited:
                visited.add(node)
                rec_stack.add(node)
                
                for neighbor in graph.get(node, []):
                    if neighbor not in visited:
                        if has_cycle(neighbor):
                            return True
                    elif neighbor in rec_stack:
                        return True
                
                rec_stack.remove(node)
            return False
        
        for step_id in graph:
            if step_id not in visited:
                if has_cycle(step_id):
                    return True
        
        return False
    
    def _find_unreachable_steps(self, steps: List[WorkflowStep]) -> List[str]:
        """Find steps that cannot be reached due to missing dependencies"""
        
        step_ids = {step.step_id for step in steps}
        unreachable = []
        
        for step in steps:
            for dependency in step.dependencies:
                if dependency not in step_ids:
                    unreachable.append(step.step_id)
                    break
        
        return unreachable
    
    def _validate_steps(self, steps: List[WorkflowStep]) -> List[str]:
        """Validate individual steps"""
        
        issues = []
        
        for step in steps:
            # Check for reasonable duration estimates
            if step.estimated_duration_minutes > 180:  # 3 hours
                issues.append(f"Step {step.step_id} has very long estimated duration: {step.estimated_duration_minutes} minutes")
            
            # Check for missing parameters
            if not step.parameters:
                issues.append(f"Step {step.step_id} has no parameters defined")
        
        return issues
    
    def get_execution_order(self, template: WorkflowTemplate) -> List[List[str]]:
        """Get execution order for template steps (considering parallel execution)"""
        
        # Build dependency graph
        graph = {}
        in_degree = {}
        
        for step in template.steps:
            graph[step.step_id] = []
            in_degree[step.step_id] = 0
        
        for step in template.steps:
            for dependency in step.dependencies:
                if dependency in graph:
                    graph[dependency].append(step.step_id)
                    in_degree[step.step_id] += 1
        
        # Topological sort with parallel execution levels
        execution_order = []
        queue = [step_id for step_id, degree in in_degree.items() if degree == 0]
        
        while queue:
            # All steps in current queue can execute in parallel
            current_level = queue.copy()
            execution_order.append(current_level)
            queue.clear()
            
            # Process all steps in current level
            for step_id in current_level:
                for neighbor in graph[step_id]:
                    in_degree[neighbor] -= 1
                    if in_degree[neighbor] == 0:
                        queue.append(neighbor)
        
        return execution_order
    
    def estimate_execution_time(self, template: WorkflowTemplate) -> Dict[str, int]:
        """Estimate execution time for template"""
        
        execution_order = self.get_execution_order(template)
        step_durations = {step.step_id: step.estimated_duration_minutes for step in template.steps}
        
        # Calculate parallel execution time
        total_time = 0
        for level in execution_order:
            level_max_time = max(step_durations[step_id] for step_id in level)
            total_time += level_max_time
        
        return {
            "sequential_time": sum(step_durations.values()),
            "parallel_time": total_time,
            "efficiency": round((sum(step_durations.values()) / total_time), 2) if total_time > 0 else 1.0,
            "parallel_levels": len(execution_order)
        }
    
    def get_template_statistics(self) -> Dict[str, Any]:
        """Get statistics about loaded templates"""
        
        stats = {
            "total_templates": len(self.templates),
            "templates_by_type": {},
            "average_duration": 0,
            "average_steps": 0,
            "complexity_distribution": {"low": 0, "medium": 0, "high": 0}
        }
        
        # Templates by type
        for template in self.templates.values():
            workflow_type = template.workflow_type.value
            if workflow_type not in stats["templates_by_type"]:
                stats["templates_by_type"][workflow_type] = 0
            stats["templates_by_type"][workflow_type] += 1
        
        # Average metrics
        if self.templates:
            stats["average_duration"] = sum(t.estimated_total_duration for t in self.templates.values()) / len(self.templates)
            stats["average_steps"] = sum(len(t.steps) for t in self.templates.values()) / len(self.templates)
        
        # Complexity distribution
        for template in self.templates.values():
            complexity = template.metadata.get("complexity", "medium")
            if complexity in stats["complexity_distribution"]:
                stats["complexity_distribution"][complexity] += 1
        
        return stats