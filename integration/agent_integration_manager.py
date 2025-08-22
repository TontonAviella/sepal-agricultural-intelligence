"""
Agent Integration Manager - Orchestration and Integration Layer
Manages agent lifecycle, workflow execution, and system integration
"""

import json
import asyncio
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass, asdict
from enum import Enum
import traceback
import uuid

from config import SEPALAgentConfig, AgentRole
from workflows.workflow_templates import (
    WorkflowTemplate, WorkflowExecution, WorkflowStatus, TaskPriority,
    WorkflowTemplateManager, WorkflowType
)

# Import all agent classes
from agents.orchestrator_agent import OrchestratorAgent
from agents.weather_intelligence_agent import WeatherIntelligenceAgent  
from agents.crop_health_monitor_agent import CropHealthMonitorAgent
from agents.yield_prediction_agent import YieldPredictionAgent
from agents.soil_carbon_intelligence_agent import SoilCarbonIntelligenceAgent
from agents.multi_modal_fusion_agent import MultiModalFusionAgent
from agents.quality_assurance_agent import QualityAssuranceAgent

class IntegrationStatus(Enum):
    INITIALIZING = "initializing"
    READY = "ready"
    BUSY = "busy"
    ERROR = "error"
    MAINTENANCE = "maintenance"

class ExecutionMode(Enum):
    SEQUENTIAL = "sequential"
    PARALLEL = "parallel"
    HYBRID = "hybrid"

@dataclass
class AgentInstance:
    """Agent instance information"""
    agent_role: AgentRole
    agent_class: Any
    instance: Any
    status: str
    last_used: datetime
    performance_metrics: Dict[str, Any]
    error_count: int = 0
    success_count: int = 0

@dataclass
class ExecutionContext:
    """Workflow execution context"""
    user_id: str
    request_id: str
    geometry: Dict[str, Any]
    parameters: Dict[str, Any]
    quality_requirements: Dict[str, Any]
    execution_mode: ExecutionMode
    priority: TaskPriority
    timeout_minutes: int = 60

class AgentIntegrationManager:
    """
    Central integration manager for the multi-agent system
    Handles agent lifecycle, workflow execution, and system coordination
    """
    
    def __init__(self, config: SEPALAgentConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Core components
        self.workflow_manager = WorkflowTemplateManager(config)
        self.agent_instances = {}
        self.active_executions = {}
        
        # System status
        self.status = IntegrationStatus.INITIALIZING
        self.initialization_time = None
        self.system_metrics = {
            "total_executions": 0,
            "successful_executions": 0,
            "failed_executions": 0,
            "average_execution_time": 0,
            "uptime_seconds": 0
        }
        
        # Performance tracking
        self.execution_history = []
        self.max_history_size = 1000
        
    async def initialize_system(self) -> Dict[str, Any]:
        """Initialize the complete multi-agent system"""
        
        try:
            self.logger.info("Initializing SEPAL Multi-Agent System...")
            
            # Initialize all agent instances
            await self._initialize_agents()
            
            # Validate workflow templates
            await self._validate_templates()
            
            # Perform system health checks
            health_status = await self._perform_health_checks()
            
            if health_status["overall_health"] == "healthy":
                self.status = IntegrationStatus.READY
                self.initialization_time = datetime.now()
                
                self.logger.info("SEPAL Multi-Agent System initialized successfully")
                
                return {
                    "status": "success",
                    "message": "Multi-agent system initialized successfully",
                    "system_status": self.status.value,
                    "agents_initialized": len(self.agent_instances),
                    "templates_available": len(self.workflow_manager.templates),
                    "health_status": health_status,
                    "initialization_time": self.initialization_time.isoformat()
                }
            else:
                self.status = IntegrationStatus.ERROR
                return {
                    "status": "error",
                    "message": "System initialization failed health checks",
                    "health_status": health_status
                }
                
        except Exception as e:
            self.status = IntegrationStatus.ERROR
            self.logger.error(f"System initialization failed: {str(e)}")
            return {
                "status": "error",
                "message": f"System initialization failed: {str(e)}",
                "error_details": str(traceback.format_exc())
            }
    
    async def _initialize_agents(self):
        """Initialize all agent instances"""
        
        agent_configs = {
            AgentRole.ORCHESTRATOR: OrchestratorAgent,
            AgentRole.WEATHER_INTELLIGENCE: WeatherIntelligenceAgent,
            AgentRole.CROP_HEALTH_MONITOR: CropHealthMonitorAgent,
            AgentRole.YIELD_PREDICTION: YieldPredictionAgent,
            AgentRole.SOIL_CARBON_INTELLIGENCE: SoilCarbonIntelligenceAgent,
            AgentRole.MULTI_MODAL_FUSION: MultiModalFusionAgent,
            AgentRole.QUALITY_ASSURANCE: QualityAssuranceAgent
        }
        
        for agent_role, agent_class in agent_configs.items():
            try:
                # Create agent instance
                agent_instance = agent_class(self.config)
                
                # Initialize agent if it has an initialization method
                if hasattr(agent_instance, 'initialize'):
                    await agent_instance.initialize()
                
                # Create agent instance record
                self.agent_instances[agent_role] = AgentInstance(
                    agent_role=agent_role,
                    agent_class=agent_class,
                    instance=agent_instance,
                    status="ready",
                    last_used=datetime.now(),
                    performance_metrics={
                        "average_execution_time": 0,
                        "success_rate": 1.0,
                        "last_error": None
                    }
                )
                
                self.logger.info(f"Initialized {agent_role.value} agent")
                
            except Exception as e:
                self.logger.error(f"Failed to initialize {agent_role.value} agent: {str(e)}")
                raise
    
    async def _validate_templates(self):
        """Validate all workflow templates"""
        
        for template_id, template in self.workflow_manager.templates.items():
            validation_result = self.workflow_manager.validate_template(template)
            
            if not validation_result["valid"]:
                self.logger.error(f"Template validation failed for {template_id}: {validation_result['errors']}")
                raise ValueError(f"Invalid workflow template: {template_id}")
            
            if validation_result["warnings"]:
                self.logger.warning(f"Template warnings for {template_id}: {validation_result['warnings']}")
    
    async def _perform_health_checks(self) -> Dict[str, Any]:
        """Perform system health checks"""
        
        health_status = {
            "overall_health": "healthy",
            "agents": {},
            "templates": {},
            "system_resources": {},
            "timestamp": datetime.now().isoformat()
        }
        
        # Check agent health
        for agent_role, agent_instance in self.agent_instances.items():
            try:
                # Basic health check - try to get agent status
                if hasattr(agent_instance.instance, 'get_agent_status'):
                    status = agent_instance.instance.get_agent_status()
                    health_status["agents"][agent_role.value] = {
                        "status": "healthy",
                        "details": status
                    }
                else:
                    health_status["agents"][agent_role.value] = {
                        "status": "healthy",
                        "details": "Basic health check passed"
                    }
                    
            except Exception as e:
                health_status["agents"][agent_role.value] = {
                    "status": "unhealthy",
                    "error": str(e)
                }
                health_status["overall_health"] = "degraded"
        
        # Check template health
        health_status["templates"] = {
            "total_templates": len(self.workflow_manager.templates),
            "template_types": len(set(t.workflow_type for t in self.workflow_manager.templates.values())),
            "status": "healthy"
        }
        
        # Check system resources
        health_status["system_resources"] = {
            "active_executions": len(self.active_executions),
            "max_concurrent": self.config.max_concurrent_agents,
            "utilization": len(self.active_executions) / self.config.max_concurrent_agents,
            "status": "healthy" if len(self.active_executions) < self.config.max_concurrent_agents * 0.9 else "high_load"
        }
        
        return health_status
    
    async def execute_workflow(self, template_id: str, context: ExecutionContext) -> Dict[str, Any]:
        """Execute a workflow using specified template"""
        
        try:
            # Validate system status
            if self.status != IntegrationStatus.READY:
                return {
                    "status": "error",
                    "message": f"System not ready for execution. Current status: {self.status.value}"
                }
            
            # Get workflow template
            template = self.workflow_manager.get_template(template_id)
            if not template:
                return {
                    "status": "error",
                    "message": f"Workflow template not found: {template_id}"
                }
            
            # Create workflow execution instance
            execution_id = f"exec_{uuid.uuid4().hex[:8]}"
            execution = WorkflowExecution(
                execution_id=execution_id,
                template=template,
                status=WorkflowStatus.PENDING,
                start_time=datetime.now(),
                end_time=None,
                current_step=None,
                completed_steps=[],
                failed_steps=[],
                results={},
                quality_assessment=None,
                errors=[],
                context=asdict(context)
            )
            
            # Add to active executions
            self.active_executions[execution_id] = execution
            
            # Execute workflow
            result = await self._execute_workflow_steps(execution)
            
            # Update system metrics
            self._update_system_metrics(execution, result)
            
            # Clean up
            del self.active_executions[execution_id]
            
            return result
            
        except Exception as e:
            self.logger.error(f"Workflow execution failed: {str(e)}")
            return {
                "status": "error",
                "message": f"Workflow execution failed: {str(e)}",
                "error_details": str(traceback.format_exc())
            }
    
    async def _execute_workflow_steps(self, execution: WorkflowExecution) -> Dict[str, Any]:
        """Execute workflow steps according to template"""
        
        execution.status = WorkflowStatus.RUNNING
        step_results = {}
        
        try:
            # Get execution order
            execution_order = self.workflow_manager.get_execution_order(execution.template)
            
            # Execute steps level by level (parallel within level, sequential between levels)
            for level_index, step_ids_in_level in enumerate(execution_order):
                self.logger.info(f"Executing workflow level {level_index + 1}: {step_ids_in_level}")
                
                # Execute all steps in current level in parallel
                level_tasks = []
                for step_id in step_ids_in_level:
                    step = self._get_step_by_id(execution.template.steps, step_id)
                    if step:
                        task = self._execute_workflow_step(execution, step, step_results)
                        level_tasks.append((step_id, task))
                
                # Wait for all steps in level to complete
                level_results = await asyncio.gather(
                    *[task for _, task in level_tasks],
                    return_exceptions=True
                )
                
                # Process results
                for (step_id, _), result in zip(level_tasks, level_results):
                    if isinstance(result, Exception):
                        execution.failed_steps.append(step_id)
                        execution.errors.append({
                            "step_id": step_id,
                            "error": str(result),
                            "timestamp": datetime.now().isoformat()
                        })
                        self.logger.error(f"Step {step_id} failed: {str(result)}")
                    else:
                        execution.completed_steps.append(step_id)
                        step_results[step_id] = result
                        self.logger.info(f"Step {step_id} completed successfully")
                
                # Check for critical failures
                critical_failures = [
                    step_id for step_id in step_ids_in_level
                    if step_id in execution.failed_steps and 
                    self._get_step_by_id(execution.template.steps, step_id).priority in [TaskPriority.CRITICAL, TaskPriority.HIGH]
                ]
                
                if critical_failures:
                    execution.status = WorkflowStatus.FAILED
                    return {
                        "status": "failed",
                        "message": f"Critical steps failed: {critical_failures}",
                        "execution_id": execution.execution_id,
                        "failed_steps": execution.failed_steps,
                        "errors": execution.errors
                    }
            
            # All steps completed - perform quality assurance
            if AgentRole.QUALITY_ASSURANCE in self.agent_instances:
                quality_result = await self._perform_final_quality_check(execution, step_results)
                execution.quality_assessment = quality_result
            
            # Compile final results
            execution.status = WorkflowStatus.COMPLETED
            execution.end_time = datetime.now()
            execution.results = step_results
            
            return {
                "status": "success",
                "execution_id": execution.execution_id,
                "workflow_type": execution.template.workflow_type.value,
                "results": step_results,
                "quality_assessment": execution.quality_assessment,
                "execution_time": (execution.end_time - execution.start_time).total_seconds(),
                "completed_steps": execution.completed_steps,
                "failed_steps": execution.failed_steps,
                "summary": self._generate_execution_summary(execution)
            }
            
        except Exception as e:
            execution.status = WorkflowStatus.FAILED
            execution.end_time = datetime.now()
            execution.errors.append({
                "error": str(e),
                "timestamp": datetime.now().isoformat(),
                "step": "workflow_execution"
            })
            
            return {
                "status": "failed",
                "execution_id": execution.execution_id,
                "message": f"Workflow execution failed: {str(e)}",
                "errors": execution.errors
            }
    
    async def _execute_workflow_step(self, execution: WorkflowExecution, step, previous_results: Dict) -> Dict[str, Any]:
        """Execute individual workflow step"""
        
        agent_instance = self.agent_instances.get(step.agent_role)
        if not agent_instance:
            raise ValueError(f"Agent not available for role: {step.agent_role.value}")
        
        # Prepare step parameters
        step_parameters = step.parameters.copy()
        
        # Add context information
        step_parameters.update({
            "geometry": execution.context["geometry"],
            "user_parameters": execution.context["parameters"]
        })
        
        # Add results from dependent steps
        for dependency in step.dependencies:
            if dependency in previous_results:
                step_parameters[f"dependency_{dependency}"] = previous_results[dependency]
        
        # Update agent usage tracking
        agent_instance.last_used = datetime.now()
        
        # Execute step based on agent type
        try:
            if step.agent_role == AgentRole.WEATHER_INTELLIGENCE:
                result = await agent_instance.instance.analyze_weather(step_parameters)
            elif step.agent_role == AgentRole.CROP_HEALTH_MONITOR:
                result = await agent_instance.instance.monitor_crop_health(step_parameters)
            elif step.agent_role == AgentRole.YIELD_PREDICTION:
                result = await agent_instance.instance.predict_yield(step_parameters)
            elif step.agent_role == AgentRole.SOIL_CARBON_INTELLIGENCE:
                result = await agent_instance.instance.analyze_carbon_potential(step_parameters)
            elif step.agent_role == AgentRole.MULTI_MODAL_FUSION:
                result = await agent_instance.instance.fuse_multi_modal_data(step_parameters)
            elif step.agent_role == AgentRole.QUALITY_ASSURANCE:
                result = await agent_instance.instance.assess_quality(previous_results, step_parameters.get("quality_requirements"))
            elif step.agent_role == AgentRole.ORCHESTRATOR:
                # For orchestrator, use the main processing method
                result = await agent_instance.instance.process_request(step_parameters)
            else:
                raise ValueError(f"Unknown agent role: {step.agent_role}")
            
            # Update performance metrics
            agent_instance.success_count += 1
            self._update_agent_performance_metrics(agent_instance, True, datetime.now() - agent_instance.last_used)
            
            return result
            
        except Exception as e:
            agent_instance.error_count += 1
            agent_instance.performance_metrics["last_error"] = str(e)
            self._update_agent_performance_metrics(agent_instance, False, datetime.now() - agent_instance.last_used)
            raise
    
    def _get_step_by_id(self, steps: List, step_id: str):
        """Get step by ID from steps list"""
        for step in steps:
            if step.step_id == step_id:
                return step
        return None
    
    async def _perform_final_quality_check(self, execution: WorkflowExecution, step_results: Dict) -> Dict[str, Any]:
        """Perform final quality check on workflow results"""
        
        try:
            qa_agent = self.agent_instances[AgentRole.QUALITY_ASSURANCE]
            
            quality_parameters = {
                "agent_results": step_results,
                "cross_validation_enabled": True,
                "confidence_level": 0.95,
                "quality_requirements": execution.context.get("quality_requirements", {})
            }
            
            return await qa_agent.instance.assess_quality(step_results, quality_parameters)
            
        except Exception as e:
            self.logger.error(f"Final quality check failed: {str(e)}")
            return {
                "status": "error",
                "message": f"Quality check failed: {str(e)}"
            }
    
    def _generate_execution_summary(self, execution: WorkflowExecution) -> Dict[str, str]:
        """Generate execution summary"""
        
        total_steps = len(execution.template.steps)
        completed_steps = len(execution.completed_steps)
        failed_steps = len(execution.failed_steps)
        
        execution_time = (execution.end_time - execution.start_time).total_seconds()
        
        return {
            "workflow_name": execution.template.name,
            "execution_status": execution.status.value,
            "completion_rate": f"{completed_steps}/{total_steps} steps completed",
            "execution_time": f"{execution_time:.1f} seconds",
            "quality_status": execution.quality_assessment.get("status", "unknown") if execution.quality_assessment else "not_assessed",
            "success_summary": f"Successfully executed {execution.template.name} workflow" if execution.status == WorkflowStatus.COMPLETED else f"Workflow execution incomplete: {failed_steps} steps failed"
        }
    
    def _update_agent_performance_metrics(self, agent_instance: AgentInstance, success: bool, execution_time: timedelta):
        """Update agent performance metrics"""
        
        execution_seconds = execution_time.total_seconds()
        
        # Update success rate
        total_executions = agent_instance.success_count + agent_instance.error_count
        agent_instance.performance_metrics["success_rate"] = agent_instance.success_count / total_executions
        
        # Update average execution time
        if success:
            current_avg = agent_instance.performance_metrics["average_execution_time"]
            agent_instance.performance_metrics["average_execution_time"] = (
                (current_avg * (agent_instance.success_count - 1) + execution_seconds) / agent_instance.success_count
            )
    
    def _update_system_metrics(self, execution: WorkflowExecution, result: Dict):
        """Update system-wide performance metrics"""
        
        self.system_metrics["total_executions"] += 1
        
        if result.get("status") == "success":
            self.system_metrics["successful_executions"] += 1
        else:
            self.system_metrics["failed_executions"] += 1
        
        # Update average execution time
        if execution.end_time and execution.start_time:
            execution_time = (execution.end_time - execution.start_time).total_seconds()
            current_avg = self.system_metrics["average_execution_time"]
            total_executions = self.system_metrics["total_executions"]
            
            self.system_metrics["average_execution_time"] = (
                (current_avg * (total_executions - 1) + execution_time) / total_executions
            )
        
        # Update uptime
        if self.initialization_time:
            self.system_metrics["uptime_seconds"] = (datetime.now() - self.initialization_time).total_seconds()
        
        # Add to execution history
        self.execution_history.append({
            "execution_id": execution.execution_id,
            "template_id": execution.template.template_id,
            "status": execution.status.value,
            "execution_time": (execution.end_time - execution.start_time).total_seconds() if execution.end_time else 0,
            "timestamp": execution.start_time.isoformat()
        })
        
        # Maintain history size limit
        if len(self.execution_history) > self.max_history_size:
            self.execution_history = self.execution_history[-self.max_history_size:]
    
    async def get_system_status(self) -> Dict[str, Any]:
        """Get comprehensive system status"""
        
        # Perform health checks
        health_status = await self._perform_health_checks()
        
        # Agent status
        agent_status = {}
        for agent_role, agent_instance in self.agent_instances.items():
            agent_status[agent_role.value] = {
                "status": agent_instance.status,
                "last_used": agent_instance.last_used.isoformat(),
                "success_count": agent_instance.success_count,
                "error_count": agent_instance.error_count,
                "performance_metrics": agent_instance.performance_metrics
            }
        
        # Workflow statistics
        workflow_stats = self.workflow_manager.get_template_statistics()
        
        return {
            "system_status": self.status.value,
            "initialization_time": self.initialization_time.isoformat() if self.initialization_time else None,
            "system_metrics": self.system_metrics,
            "health_status": health_status,
            "agent_status": agent_status,
            "workflow_statistics": workflow_stats,
            "active_executions": len(self.active_executions),
            "recent_executions": self.execution_history[-10:] if self.execution_history else []
        }
    
    async def list_available_workflows(self) -> List[Dict[str, Any]]:
        """List all available workflow templates"""
        
        templates = self.workflow_manager.list_templates()
        
        # Add execution statistics
        for template in templates:
            template_id = template["template_id"]
            executions = [h for h in self.execution_history if h["template_id"] == template_id]
            
            template["execution_statistics"] = {
                "total_executions": len(executions),
                "successful_executions": len([e for e in executions if e["status"] == "completed"]),
                "average_execution_time": sum(e["execution_time"] for e in executions) / len(executions) if executions else 0,
                "last_executed": max(e["timestamp"] for e in executions) if executions else None
            }
        
        return templates
    
    async def execute_workflow_by_type(self, workflow_type: WorkflowType, context: ExecutionContext) -> Dict[str, Any]:
        """Execute workflow by type (uses first matching template)"""
        
        templates = self.workflow_manager.get_templates_by_type(workflow_type)
        if not templates:
            return {
                "status": "error",
                "message": f"No templates found for workflow type: {workflow_type.value}"
            }
        
        # Use the first template (in production, could add selection logic)
        template = templates[0]
        return await self.execute_workflow(template.template_id, context)
    
    async def shutdown_system(self) -> Dict[str, Any]:
        """Gracefully shutdown the multi-agent system"""
        
        self.status = IntegrationStatus.MAINTENANCE
        
        try:
            # Cancel active executions
            for execution_id in list(self.active_executions.keys()):
                execution = self.active_executions[execution_id]
                execution.status = WorkflowStatus.CANCELLED
                del self.active_executions[execution_id]
            
            # Shutdown agents if they have shutdown methods
            for agent_role, agent_instance in self.agent_instances.items():
                if hasattr(agent_instance.instance, 'shutdown'):
                    await agent_instance.instance.shutdown()
            
            self.logger.info("SEPAL Multi-Agent System shutdown completed")
            
            return {
                "status": "success",
                "message": "System shutdown completed successfully",
                "final_metrics": self.system_metrics
            }
            
        except Exception as e:
            self.logger.error(f"System shutdown error: {str(e)}")
            return {
                "status": "error",
                "message": f"System shutdown encountered errors: {str(e)}"
            }
    
    def create_execution_context(self, user_id: str, geometry: Dict, parameters: Dict,
                               execution_mode: ExecutionMode = ExecutionMode.HYBRID,
                               priority: TaskPriority = TaskPriority.MEDIUM,
                               quality_requirements: Dict = None) -> ExecutionContext:
        """Helper method to create execution context"""
        
        return ExecutionContext(
            user_id=user_id,
            request_id=f"req_{uuid.uuid4().hex[:8]}",
            geometry=geometry,
            parameters=parameters,
            quality_requirements=quality_requirements or {},
            execution_mode=execution_mode,
            priority=priority
        )