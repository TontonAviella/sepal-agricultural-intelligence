"""
Quality Assurance Agent - Multi-Agent System Validation and Quality Control
Comprehensive quality validation, cross-agent verification, and result integrity assurance
"""

import json
import asyncio
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass
from enum import Enum
from crewai import Agent, Task, Crew
from crewai_tools import BaseTool
from pydantic import BaseModel, Field
import statistics
from scipy import stats
import warnings

from config import SEPALAgentConfig, AgentRole

class QualityLevel(Enum):
    EXCELLENT = "excellent"  # 95-100%
    GOOD = "good"           # 85-94%
    ACCEPTABLE = "acceptable"  # 70-84%
    POOR = "poor"          # 50-69%
    UNACCEPTABLE = "unacceptable"  # <50%

class ValidationStatus(Enum):
    PASSED = "passed"
    WARNING = "warning"
    FAILED = "failed"
    BLOCKED = "blocked"

class QualityDimension(Enum):
    ACCURACY = "accuracy"
    COMPLETENESS = "completeness"
    CONSISTENCY = "consistency"
    TIMELINESS = "timeliness"
    VALIDITY = "validity"
    PRECISION = "precision"
    RELIABILITY = "reliability"

@dataclass
class QualityAssessment:
    """Comprehensive quality assessment result"""
    assessment_id: str
    timestamp: datetime
    overall_quality_score: float
    overall_quality_level: QualityLevel
    validation_status: ValidationStatus
    dimension_scores: Dict[str, float]
    quality_issues: List[Dict[str, Any]]
    recommendations: List[str]
    validated_agents: List[str]
    cross_validation_results: Dict[str, Any]
    confidence_intervals: Dict[str, Tuple[float, float]]
    data_lineage: Dict[str, Any]
    compliance_status: Dict[str, bool]

@dataclass 
class ValidationRule:
    """Quality validation rule definition"""
    rule_id: str
    name: str
    description: str
    dimension: QualityDimension
    severity: str  # critical, high, medium, low
    validation_function: str
    parameters: Dict[str, Any]
    threshold_values: Dict[str, float]
    applicable_agents: List[str]

class QualityInput(BaseModel):
    """Input schema for quality assessment"""
    agent_results: Dict[str, Any] = Field(description="Results from multiple agents")
    validation_rules: Optional[List[str]] = Field(description="Specific validation rules to apply", default=None)
    cross_validation_enabled: bool = Field(description="Enable cross-agent validation", default=True)
    confidence_level: float = Field(description="Statistical confidence level", default=0.95)
    strict_mode: bool = Field(description="Strict validation mode", default=False)
    include_recommendations: bool = Field(description="Include improvement recommendations", default=True)

class DataValidationTool(BaseTool):
    name: str = "Data Validation Tool"
    description: str = "Validate data quality, completeness, and consistency across agent outputs"
    
    def _run(self, input_data: str) -> str:
        try:
            data = json.loads(input_data)
            agent_results = data.get("agent_results", {})
            strict_mode = data.get("strict_mode", False)
            
            # Validate data completeness
            completeness_score = self._validate_completeness(agent_results)
            
            # Validate data consistency
            consistency_score = self._validate_consistency(agent_results)
            
            # Validate data validity
            validity_score = self._validate_validity(agent_results)
            
            # Validate data accuracy (where ground truth available)
            accuracy_score = self._validate_accuracy(agent_results)
            
            # Identify data quality issues
            quality_issues = self._identify_data_quality_issues(agent_results, strict_mode)
            
            # Calculate overall data quality score
            dimension_scores = {
                "completeness": completeness_score,
                "consistency": consistency_score, 
                "validity": validity_score,
                "accuracy": accuracy_score
            }
            
            overall_score = np.mean(list(dimension_scores.values()))
            
            return json.dumps({
                "status": "success",
                "data_validation": {
                    "overall_score": round(overall_score, 3),
                    "dimension_scores": dimension_scores,
                    "quality_issues": quality_issues,
                    "validation_summary": self._generate_validation_summary(dimension_scores, quality_issues),
                    "timestamp": datetime.now().isoformat()
                }
            })
            
        except Exception as e:
            return json.dumps({"status": "error", "message": str(e)})
    
    def _validate_completeness(self, agent_results: Dict[str, Any]) -> float:
        """Validate completeness of agent results"""
        
        completeness_scores = []
        
        for agent_name, result in agent_results.items():
            if not result or result.get("status") != "success":
                completeness_scores.append(0.0)
                continue
            
            # Check for required fields based on agent type
            required_fields = self._get_required_fields(agent_name)
            present_fields = self._count_present_fields(result, required_fields)
            
            completeness = present_fields / len(required_fields) if required_fields else 1.0
            completeness_scores.append(completeness)
        
        return np.mean(completeness_scores) if completeness_scores else 0.0
    
    def _get_required_fields(self, agent_name: str) -> List[str]:
        """Get required fields for each agent type"""
        
        required_fields_map = {
            "weather_intelligence": ["weather_summary", "agricultural_indices", "data_sources"],
            "crop_health_monitor": ["health_score", "growth_stage", "stress_indicators", "recommendations"],
            "yield_prediction": ["predicted_yield_tons_ha", "confidence_interval", "risk_factors"],
            "soil_carbon_intelligence": ["carbon_stocks", "sequestration_analysis", "credit_potential"],
            "multi_modal_fusion": ["correlation_metrics", "fused_data", "temporal_alignment"],
            "satellite_analyst": ["vegetation_indices", "time_series", "anomalies"],
            "orchestrator": ["workflow_id", "tasks", "execution_time"]
        }
        
        return required_fields_map.get(agent_name.lower().replace(" ", "_"), [])
    
    def _count_present_fields(self, result: Dict, required_fields: List[str]) -> int:
        """Count present required fields in result"""
        
        present_count = 0
        
        def check_nested_field(obj: Any, field_path: str) -> bool:
            """Check if nested field exists"""
            try:
                parts = field_path.split('.')
                current = obj
                for part in parts:
                    if isinstance(current, dict) and part in current:
                        current = current[part]
                    else:
                        return False
                return current is not None
            except:
                return False
        
        for field in required_fields:
            if check_nested_field(result, field):
                present_count += 1
        
        return present_count
    
    def _validate_consistency(self, agent_results: Dict[str, Any]) -> float:
        """Validate consistency across agent results"""
        
        consistency_scores = []
        
        # Check temporal consistency
        temporal_score = self._check_temporal_consistency(agent_results)
        consistency_scores.append(temporal_score)
        
        # Check spatial consistency
        spatial_score = self._check_spatial_consistency(agent_results)
        consistency_scores.append(spatial_score)
        
        # Check value range consistency
        range_score = self._check_value_range_consistency(agent_results)
        consistency_scores.append(range_score)
        
        # Check unit consistency
        unit_score = self._check_unit_consistency(agent_results)
        consistency_scores.append(unit_score)
        
        return np.mean(consistency_scores)
    
    def _check_temporal_consistency(self, agent_results: Dict) -> float:
        """Check temporal consistency across results"""
        
        timestamps = []
        for agent_name, result in agent_results.items():
            timestamp = self._extract_timestamp(result)
            if timestamp:
                timestamps.append(timestamp)
        
        if len(timestamps) < 2:
            return 1.0
        
        # Check if all timestamps are within reasonable range (e.g., 24 hours)
        time_range = max(timestamps) - min(timestamps)
        max_acceptable_range = timedelta(hours=24)
        
        if time_range <= max_acceptable_range:
            return 1.0
        else:
            # Penalize based on how far outside acceptable range
            penalty = min(1.0, time_range.total_seconds() / (max_acceptable_range.total_seconds() * 7))
            return max(0.0, 1.0 - penalty)
    
    def _extract_timestamp(self, result: Dict) -> Optional[datetime]:
        """Extract timestamp from result"""
        
        timestamp_fields = ["timestamp", "analysis_timestamp", "assessment_date", "prediction_date"]
        
        for field in timestamp_fields:
            if field in result:
                try:
                    return datetime.fromisoformat(result[field].replace('Z', '+00:00'))
                except:
                    continue
        
        return None
    
    def _check_spatial_consistency(self, agent_results: Dict) -> float:
        """Check spatial consistency (geometry) across results"""
        
        geometries = []
        for agent_name, result in agent_results.items():
            geometry = self._extract_geometry(result)
            if geometry:
                geometries.append(geometry)
        
        if len(geometries) < 2:
            return 1.0
        
        # Simple check: all geometries should be similar
        # In production, use proper geometric comparison
        geometry_strings = [json.dumps(geom, sort_keys=True) for geom in geometries]
        unique_geometries = set(geometry_strings)
        
        return 1.0 if len(unique_geometries) <= 1 else 0.7  # Partial penalty for different geometries
    
    def _extract_geometry(self, result: Dict) -> Optional[Dict]:
        """Extract geometry from result"""
        
        # Look for geometry in common locations
        if "geometry" in result:
            return result["geometry"]
        
        # Look in nested structures
        for key, value in result.items():
            if isinstance(value, dict) and "geometry" in value:
                return value["geometry"]
        
        return None
    
    def _check_value_range_consistency(self, agent_results: Dict) -> float:
        """Check if values are within expected ranges"""
        
        range_scores = []
        
        for agent_name, result in agent_results.items():
            agent_score = self._validate_agent_value_ranges(agent_name, result)
            range_scores.append(agent_score)
        
        return np.mean(range_scores) if range_scores else 1.0
    
    def _validate_agent_value_ranges(self, agent_name: str, result: Dict) -> float:
        """Validate value ranges for specific agent"""
        
        # Define expected ranges for key metrics
        expected_ranges = {
            "crop_health_monitor": {
                "health_score": (0.0, 1.0),
                "confidence": (0.0, 1.0)
            },
            "yield_prediction": {
                "predicted_yield_tons_ha": (0.0, 200.0),
                "confidence_interval": [(0.0, 200.0), (0.0, 200.0)]
            },
            "weather_intelligence": {
                "temperature.mean": (-50.0, 60.0),
                "precipitation.total": (0.0, 5000.0)
            },
            "soil_carbon_intelligence": {
                "carbon_stocks.total_carbon_tons_ha": (0.0, 300.0),
                "sequestration_analysis.current_rate_tons_ha_year": (-5.0, 10.0)
            }
        }
        
        agent_ranges = expected_ranges.get(agent_name.lower().replace(" ", "_"), {})
        if not agent_ranges:
            return 1.0
        
        valid_count = 0
        total_count = 0
        
        for field_path, expected_range in agent_ranges.items():
            value = self._get_nested_value(result, field_path)
            if value is not None:
                total_count += 1
                if isinstance(expected_range, tuple) and len(expected_range) == 2:
                    min_val, max_val = expected_range
                    if min_val <= value <= max_val:
                        valid_count += 1
                elif isinstance(expected_range, list) and isinstance(value, list):
                    # For intervals or arrays
                    all_valid = True
                    for i, v in enumerate(value):
                        if i < len(expected_range) and isinstance(expected_range[i], tuple):
                            min_val, max_val = expected_range[i]
                            if not (min_val <= v <= max_val):
                                all_valid = False
                                break
                    if all_valid:
                        valid_count += 1
        
        return valid_count / total_count if total_count > 0 else 1.0
    
    def _get_nested_value(self, obj: Dict, path: str) -> Any:
        """Get nested value from object using dot notation"""
        
        try:
            parts = path.split('.')
            current = obj
            for part in parts:
                if isinstance(current, dict) and part in current:
                    current = current[part]
                else:
                    return None
            return current
        except:
            return None
    
    def _check_unit_consistency(self, agent_results: Dict) -> float:
        """Check unit consistency across results"""
        
        # For this implementation, assume units are consistent
        # In production, implement unit detection and conversion
        return 1.0
    
    def _validate_validity(self, agent_results: Dict) -> float:
        """Validate validity of data values"""
        
        validity_scores = []
        
        for agent_name, result in agent_results.items():
            if not result or result.get("status") != "success":
                validity_scores.append(0.0)
                continue
            
            # Check for valid data types, non-null critical values, etc.
            validity_score = self._check_result_validity(agent_name, result)
            validity_scores.append(validity_score)
        
        return np.mean(validity_scores) if validity_scores else 0.0
    
    def _check_result_validity(self, agent_name: str, result: Dict) -> float:
        """Check validity of individual agent result"""
        
        validity_checks = []
        
        # Check for NaN or infinite values
        nan_check = self._check_for_nan_values(result)
        validity_checks.append(nan_check)
        
        # Check for negative values where they shouldn't be
        negative_check = self._check_for_invalid_negatives(agent_name, result)
        validity_checks.append(negative_check)
        
        # Check for proper data structures
        structure_check = self._check_data_structures(agent_name, result)
        validity_checks.append(structure_check)
        
        return np.mean(validity_checks)
    
    def _check_for_nan_values(self, obj: Any) -> float:
        """Check for NaN or infinite values in result"""
        
        def has_invalid_values(item):
            if isinstance(item, (int, float)):
                return np.isnan(item) or np.isinf(item)
            elif isinstance(item, dict):
                return any(has_invalid_values(v) for v in item.values())
            elif isinstance(item, list):
                return any(has_invalid_values(v) for v in item)
            return False
        
        return 0.0 if has_invalid_values(obj) else 1.0
    
    def _check_for_invalid_negatives(self, agent_name: str, result: Dict) -> float:
        """Check for negative values where they shouldn't be"""
        
        # Define fields that shouldn't be negative
        non_negative_fields = {
            "crop_health_monitor": ["health_score", "confidence"],
            "yield_prediction": ["predicted_yield_tons_ha"],
            "weather_intelligence": ["precipitation.total"],
            "soil_carbon_intelligence": ["carbon_stocks.total_carbon_tons_ha"]
        }
        
        fields_to_check = non_negative_fields.get(agent_name.lower().replace(" ", "_"), [])
        
        if not fields_to_check:
            return 1.0
        
        valid_count = 0
        total_count = 0
        
        for field_path in fields_to_check:
            value = self._get_nested_value(result, field_path)
            if value is not None and isinstance(value, (int, float)):
                total_count += 1
                if value >= 0:
                    valid_count += 1
        
        return valid_count / total_count if total_count > 0 else 1.0
    
    def _check_data_structures(self, agent_name: str, result: Dict) -> float:
        """Check if data structures are correct"""
        
        # Basic structure validation - in production, use schemas
        required_types = {
            "status": str,
            "timestamp": str
        }
        
        valid_count = 0
        total_count = len(required_types)
        
        for field, expected_type in required_types.items():
            if field in result and isinstance(result[field], expected_type):
                valid_count += 1
        
        return valid_count / total_count
    
    def _validate_accuracy(self, agent_results: Dict) -> float:
        """Validate accuracy where ground truth is available"""
        
        # For this implementation, return neutral score
        # In production, compare against ground truth datasets
        return 0.8
    
    def _identify_data_quality_issues(self, agent_results: Dict, strict_mode: bool) -> List[Dict[str, Any]]:
        """Identify specific data quality issues"""
        
        issues = []
        
        for agent_name, result in agent_results.items():
            if not result:
                issues.append({
                    "agent": agent_name,
                    "severity": "critical",
                    "issue_type": "missing_result",
                    "description": "No result provided by agent",
                    "recommendation": "Check agent execution and error logs"
                })
                continue
            
            if result.get("status") != "success":
                issues.append({
                    "agent": agent_name,
                    "severity": "high",
                    "issue_type": "execution_failure",
                    "description": f"Agent execution failed: {result.get('message', 'Unknown error')}",
                    "recommendation": "Review agent configuration and input data"
                })
                continue
            
            # Check for missing critical fields
            required_fields = self._get_required_fields(agent_name)
            for field in required_fields:
                if not self._get_nested_value(result, field):
                    severity = "high" if strict_mode else "medium"
                    issues.append({
                        "agent": agent_name,
                        "severity": severity,
                        "issue_type": "missing_field",
                        "description": f"Missing required field: {field}",
                        "recommendation": f"Ensure {field} is included in agent output"
                    })
            
            # Check for low confidence scores
            confidence = self._get_nested_value(result, "confidence")
            if confidence and confidence < 0.7:
                issues.append({
                    "agent": agent_name,
                    "severity": "medium",
                    "issue_type": "low_confidence",
                    "description": f"Low confidence score: {confidence:.2f}",
                    "recommendation": "Review input data quality and agent parameters"
                })
        
        return issues
    
    def _generate_validation_summary(self, dimension_scores: Dict, quality_issues: List) -> Dict[str, Any]:
        """Generate validation summary"""
        
        critical_issues = [issue for issue in quality_issues if issue["severity"] == "critical"]
        high_issues = [issue for issue in quality_issues if issue["severity"] == "high"]
        
        return {
            "overall_status": "failed" if critical_issues else "warning" if high_issues else "passed",
            "critical_issues_count": len(critical_issues),
            "high_issues_count": len(high_issues),
            "total_issues_count": len(quality_issues),
            "best_dimension": max(dimension_scores.items(), key=lambda x: x[1])[0],
            "worst_dimension": min(dimension_scores.items(), key=lambda x: x[1])[0],
            "improvement_priority": "critical" if critical_issues else "high" if high_issues else "medium"
        }

class CrossValidationTool(BaseTool):
    name: str = "Cross Validation Tool"
    description: str = "Perform cross-validation between different agents to ensure consistency and accuracy"
    
    def _run(self, input_data: str) -> str:
        try:
            data = json.loads(input_data)
            agent_results = data.get("agent_results", {})
            confidence_level = data.get("confidence_level", 0.95)
            
            # Perform cross-validation checks
            cross_validation_results = {}
            
            # Weather-Crop Health consistency
            weather_crop_consistency = self._validate_weather_crop_consistency(agent_results)
            cross_validation_results["weather_crop_health"] = weather_crop_consistency
            
            # Crop Health-Yield consistency
            health_yield_consistency = self._validate_health_yield_consistency(agent_results)
            cross_validation_results["crop_health_yield"] = health_yield_consistency
            
            # Weather-Yield consistency
            weather_yield_consistency = self._validate_weather_yield_consistency(agent_results)
            cross_validation_results["weather_yield"] = weather_yield_consistency
            
            # Carbon-Management consistency
            carbon_management_consistency = self._validate_carbon_management_consistency(agent_results)
            cross_validation_results["carbon_management"] = carbon_management_consistency
            
            # Fusion validation
            fusion_validation = self._validate_fusion_consistency(agent_results)
            cross_validation_results["multi_modal_fusion"] = fusion_validation
            
            # Calculate overall cross-validation score
            scores = [result["consistency_score"] for result in cross_validation_results.values() if "consistency_score" in result]
            overall_score = np.mean(scores) if scores else 0.0
            
            return json.dumps({
                "status": "success",
                "cross_validation": {
                    "overall_score": round(overall_score, 3),
                    "validation_results": cross_validation_results,
                    "confidence_level": confidence_level,
                    "timestamp": datetime.now().isoformat()
                }
            })
            
        except Exception as e:
            return json.dumps({"status": "error", "message": str(e)})
    
    def _validate_weather_crop_consistency(self, agent_results: Dict) -> Dict[str, Any]:
        """Validate consistency between weather and crop health results"""
        
        weather_result = agent_results.get("weather_intelligence")
        crop_result = agent_results.get("crop_health_monitor") 
        
        if not weather_result or not crop_result:
            return {
                "consistency_score": 0.0,
                "status": "insufficient_data",
                "message": "Missing weather intelligence or crop health monitor results"
            }
        
        consistency_checks = []
        issues = []
        
        # Check if drought stress aligns with precipitation
        try:
            drought_stress = self._get_nested_value(crop_result, "stress_indicators.drought_stress")
            precipitation = self._get_nested_value(weather_result, "weather_summary.precipitation.total")
            
            if drought_stress is not None and precipitation is not None:
                # High drought stress should correlate with low precipitation
                expected_drought = max(0, 1 - precipitation / 100)  # Simplified model
                consistency = 1 - abs(drought_stress - expected_drought)
                consistency_checks.append(consistency)
                
                if consistency < 0.7:
                    issues.append({
                        "type": "drought_precipitation_mismatch",
                        "description": f"Drought stress ({drought_stress:.2f}) inconsistent with precipitation ({precipitation:.1f}mm)"
                    })
        except:
            pass
        
        # Check if temperature stress aligns with temperature extremes
        try:
            temp_stress = self._get_nested_value(crop_result, "stress_indicators.temperature_stress")
            avg_temp = self._get_nested_value(weather_result, "weather_summary.temperature.mean")
            heat_days = self._get_nested_value(weather_result, "agricultural_indices.heat_stress_days")
            
            if temp_stress is not None and heat_days is not None:
                expected_stress = min(1.0, heat_days / 30)  # Simplified model
                consistency = 1 - abs(temp_stress - expected_stress)
                consistency_checks.append(consistency)
                
                if consistency < 0.7:
                    issues.append({
                        "type": "temperature_stress_mismatch", 
                        "description": f"Temperature stress ({temp_stress:.2f}) inconsistent with heat stress days ({heat_days})"
                    })
        except:
            pass
        
        overall_consistency = np.mean(consistency_checks) if consistency_checks else 0.5
        
        return {
            "consistency_score": round(overall_consistency, 3),
            "checks_performed": len(consistency_checks),
            "issues": issues,
            "status": "consistent" if overall_consistency > 0.8 else "warning" if overall_consistency > 0.6 else "inconsistent"
        }
    
    def _validate_health_yield_consistency(self, agent_results: Dict) -> Dict[str, Any]:
        """Validate consistency between crop health and yield prediction results"""
        
        health_result = agent_results.get("crop_health_monitor")
        yield_result = agent_results.get("yield_prediction")
        
        if not health_result or not yield_result:
            return {
                "consistency_score": 0.0,
                "status": "insufficient_data", 
                "message": "Missing crop health monitor or yield prediction results"
            }
        
        consistency_checks = []
        issues = []
        
        # Check if health score aligns with yield prediction
        try:
            health_score = self._get_nested_value(health_result, "health_score")
            predicted_yield = self._get_nested_value(yield_result, "predicted_yield_tons_ha")
            
            if health_score is not None and predicted_yield is not None:
                # Normalize yield to 0-1 scale (assume 10 tons/ha as maximum)
                normalized_yield = min(1.0, predicted_yield / 10.0)
                
                # Health score and normalized yield should be correlated
                consistency = 1 - abs(health_score - normalized_yield)
                consistency_checks.append(consistency)
                
                if consistency < 0.6:
                    issues.append({
                        "type": "health_yield_mismatch",
                        "description": f"Health score ({health_score:.2f}) inconsistent with predicted yield ({predicted_yield:.1f} t/ha)"
                    })
        except:
            pass
        
        # Check if risk factors align
        try:
            crop_alerts = self._get_nested_value(health_result, "alerts")
            yield_risks = self._get_nested_value(yield_result, "risk_factors")
            
            if crop_alerts and yield_risks:
                # Count common risk themes
                alert_themes = self._extract_risk_themes(crop_alerts)
                yield_themes = self._extract_risk_themes(yield_risks)
                
                common_themes = set(alert_themes) & set(yield_themes)
                all_themes = set(alert_themes) | set(yield_themes)
                
                theme_consistency = len(common_themes) / len(all_themes) if all_themes else 1.0
                consistency_checks.append(theme_consistency)
                
                if theme_consistency < 0.5:
                    issues.append({
                        "type": "risk_factor_mismatch",
                        "description": "Risk factors between health monitoring and yield prediction show low alignment"
                    })
        except:
            pass
        
        overall_consistency = np.mean(consistency_checks) if consistency_checks else 0.5
        
        return {
            "consistency_score": round(overall_consistency, 3),
            "checks_performed": len(consistency_checks),
            "issues": issues,
            "status": "consistent" if overall_consistency > 0.8 else "warning" if overall_consistency > 0.6 else "inconsistent"
        }
    
    def _extract_risk_themes(self, risk_list: List[str]) -> List[str]:
        """Extract risk themes from risk descriptions"""
        
        themes = []
        risk_keywords = {
            "drought": ["drought", "water", "dry"],
            "temperature": ["heat", "temperature", "cold"],
            "disease": ["disease", "fungal", "bacterial"],
            "pest": ["pest", "insect", "bug"],
            "nutrient": ["nutrient", "nitrogen", "fertilizer"]
        }
        
        for risk_item in risk_list:
            risk_text = risk_item.lower() if isinstance(risk_item, str) else str(risk_item).lower()
            for theme, keywords in risk_keywords.items():
                if any(keyword in risk_text for keyword in keywords):
                    themes.append(theme)
                    break
        
        return list(set(themes))
    
    def _validate_weather_yield_consistency(self, agent_results: Dict) -> Dict[str, Any]:
        """Validate consistency between weather and yield prediction results"""
        
        weather_result = agent_results.get("weather_intelligence")
        yield_result = agent_results.get("yield_prediction")
        
        if not weather_result or not yield_result:
            return {
                "consistency_score": 0.0,
                "status": "insufficient_data",
                "message": "Missing weather intelligence or yield prediction results"
            }
        
        consistency_checks = []
        issues = []
        
        # Check if weather conditions align with yield predictions
        try:
            precipitation = self._get_nested_value(weather_result, "weather_summary.precipitation.total")
            predicted_yield = self._get_nested_value(yield_result, "predicted_yield_tons_ha")
            
            if precipitation is not None and predicted_yield is not None:
                # Very low precipitation should generally lead to lower yields
                if precipitation < 200 and predicted_yield > 8:  # Simplified thresholds
                    consistency_checks.append(0.3)  # Low consistency
                    issues.append({
                        "type": "precipitation_yield_mismatch",
                        "description": f"Low precipitation ({precipitation:.1f}mm) but high predicted yield ({predicted_yield:.1f} t/ha)"
                    })
                else:
                    consistency_checks.append(0.8)
        except:
            pass
        
        overall_consistency = np.mean(consistency_checks) if consistency_checks else 0.7
        
        return {
            "consistency_score": round(overall_consistency, 3),
            "checks_performed": len(consistency_checks),
            "issues": issues,
            "status": "consistent" if overall_consistency > 0.8 else "warning" if overall_consistency > 0.6 else "inconsistent"
        }
    
    def _validate_carbon_management_consistency(self, agent_results: Dict) -> Dict[str, Any]:
        """Validate consistency between carbon intelligence and management practices"""
        
        carbon_result = agent_results.get("soil_carbon_intelligence")
        
        if not carbon_result:
            return {
                "consistency_score": 0.0,
                "status": "insufficient_data",
                "message": "Missing soil carbon intelligence results"
            }
        
        consistency_checks = []
        issues = []
        
        # Check if sequestration rates align with management practices
        try:
            current_rate = self._get_nested_value(carbon_result, "sequestration_analysis.current_rate_tons_ha_year")
            optimal_rate = self._get_nested_value(carbon_result, "sequestration_analysis.potential_rate_tons_ha_year")
            
            if current_rate is not None and optimal_rate is not None:
                # Current rate should be less than or equal to optimal rate
                if current_rate <= optimal_rate * 1.1:  # Allow 10% tolerance
                    consistency_checks.append(1.0)
                else:
                    consistency_checks.append(0.5)
                    issues.append({
                        "type": "sequestration_rate_inconsistency",
                        "description": f"Current sequestration rate ({current_rate:.2f}) exceeds optimal rate ({optimal_rate:.2f})"
                    })
        except:
            pass
        
        overall_consistency = np.mean(consistency_checks) if consistency_checks else 0.8
        
        return {
            "consistency_score": round(overall_consistency, 3),
            "checks_performed": len(consistency_checks),
            "issues": issues,
            "status": "consistent" if overall_consistency > 0.8 else "warning" if overall_consistency > 0.6 else "inconsistent"
        }
    
    def _validate_fusion_consistency(self, agent_results: Dict) -> Dict[str, Any]:
        """Validate multi-modal fusion consistency"""
        
        fusion_result = agent_results.get("multi_modal_fusion")
        
        if not fusion_result:
            return {
                "consistency_score": 0.0,
                "status": "insufficient_data",
                "message": "Missing multi-modal fusion results"
            }
        
        consistency_checks = []
        issues = []
        
        # Check if fusion results are reasonable
        try:
            correlation_metrics = self._get_nested_value(fusion_result, "correlation_metrics")
            
            if correlation_metrics:
                # Check if correlations are within expected ranges
                for metric, value in correlation_metrics.items():
                    if isinstance(value, (int, float)):
                        if -1 <= value <= 1:  # Valid correlation range
                            consistency_checks.append(1.0)
                        else:
                            consistency_checks.append(0.0)
                            issues.append({
                                "type": "invalid_correlation",
                                "description": f"Invalid correlation value for {metric}: {value}"
                            })
        except:
            pass
        
        overall_consistency = np.mean(consistency_checks) if consistency_checks else 0.8
        
        return {
            "consistency_score": round(overall_consistency, 3),
            "checks_performed": len(consistency_checks),
            "issues": issues,
            "status": "consistent" if overall_consistency > 0.8 else "warning" if overall_consistency > 0.6 else "inconsistent"
        }
    
    def _get_nested_value(self, obj: Dict, path: str) -> Any:
        """Get nested value from object using dot notation"""
        
        try:
            parts = path.split('.')
            current = obj
            for part in parts:
                if isinstance(current, dict) and part in current:
                    current = current[part]
                else:
                    return None
            return current
        except:
            return None

class QualityAssuranceAgent:
    """
    Advanced Quality Assurance Agent
    Multi-dimensional quality validation and cross-agent verification system
    """
    
    def __init__(self, config: SEPALAgentConfig):
        self.config = config
        self.data_validation_tool = DataValidationTool()
        self.cross_validation_tool = CrossValidationTool()
        
        # Quality validation rules
        self.validation_rules = self._initialize_validation_rules()
        
        # Create the CrewAI agent
        self.agent = Agent(
            role="Quality Assurance Specialist",
            goal="Ensure the highest quality and reliability of multi-agent system outputs through comprehensive validation, cross-verification, and quality control processes",
            backstory="""You are a meticulous quality assurance specialist with extensive experience in 
            multi-system validation and agricultural data quality control. You have worked with international 
            agricultural organizations, research institutions, and technology companies to establish quality 
            standards for agricultural intelligence systems.
            
            Your expertise spans statistical validation, cross-system verification, data integrity assessment, 
            and quality framework implementation. You understand that in agricultural applications, quality 
            issues can have serious consequences - from poor farming decisions to food security impacts.
            
            You excel at identifying subtle inconsistencies, validating complex multi-modal data relationships, 
            and establishing robust quality assurance protocols. Your systematic approach ensures that every 
            output from the multi-agent system meets the highest standards of accuracy, consistency, and 
            reliability before reaching end users.""",
            verbose=True,
            allow_delegation=False,
            max_execution_time=600,  # 10 minutes
            tools=[
                self.data_validation_tool,
                self.cross_validation_tool
            ]
        )
    
    async def assess_quality(self, agent_results: Dict[str, Any], 
                           quality_requirements: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Main method for comprehensive quality assessment"""
        try:
            # Validate input
            quality_input = QualityInput(agent_results=agent_results)
            
            # Log quality assessment request
            self._log_quality_request(quality_input, quality_requirements)
            
            # Perform data validation
            validation_result = self.data_validation_tool._run(json.dumps({
                "agent_results": agent_results,
                "strict_mode": quality_requirements.get("strict_mode", False) if quality_requirements else False
            }))
            validation_data = json.loads(validation_result)
            
            # Perform cross-validation
            cross_validation_result = self.cross_validation_tool._run(json.dumps({
                "agent_results": agent_results,
                "confidence_level": quality_requirements.get("confidence_level", 0.95) if quality_requirements else 0.95
            }))
            cross_validation_data = json.loads(cross_validation_result)
            
            # Calculate overall quality assessment
            quality_assessment = self._generate_quality_assessment(
                agent_results, validation_data, cross_validation_data, quality_requirements
            )
            
            # Generate quality report
            quality_report = self._generate_quality_report(quality_assessment)
            
            # Create improvement recommendations
            improvement_recommendations = self._generate_improvement_recommendations(
                quality_assessment, validation_data, cross_validation_data
            )
            
            # Determine if results pass quality gates
            quality_gates_result = self._evaluate_quality_gates(
                quality_assessment, quality_requirements
            )
            
            return {
                "status": "success",
                "quality_assurance": {
                    "assessment": {
                        "overall_quality_score": quality_assessment.overall_quality_score,
                        "overall_quality_level": quality_assessment.overall_quality_level.value,
                        "validation_status": quality_assessment.validation_status.value,
                        "dimension_scores": quality_assessment.dimension_scores,
                        "confidence_intervals": quality_assessment.confidence_intervals,
                        "validated_agents": quality_assessment.validated_agents
                    },
                    "validation_results": validation_data.get("data_validation", {}),
                    "cross_validation_results": cross_validation_data.get("cross_validation", {}),
                    "quality_report": quality_report,
                    "improvement_recommendations": improvement_recommendations,
                    "quality_gates": quality_gates_result,
                    "quality_issues": quality_assessment.quality_issues,
                    "data_lineage": quality_assessment.data_lineage
                },
                "agent_info": {
                    "agent_role": "Quality Assurance Specialist",
                    "assessment_date": datetime.now().isoformat(),
                    "assessment_id": quality_assessment.assessment_id
                }
            }
            
        except Exception as e:
            return {
                "status": "error",
                "message": f"Quality assurance assessment failed: {str(e)}",
                "timestamp": datetime.now().isoformat()
            }
    
    def _initialize_validation_rules(self) -> List[ValidationRule]:
        """Initialize quality validation rules"""
        
        rules = [
            ValidationRule(
                rule_id="completeness_check",
                name="Data Completeness Validation",
                description="Ensure all required fields are present",
                dimension=QualityDimension.COMPLETENESS,
                severity="critical",
                validation_function="check_completeness",
                parameters={"required_fields_threshold": 0.9},
                threshold_values={"minimum_score": 0.8},
                applicable_agents=["all"]
            ),
            ValidationRule(
                rule_id="consistency_check", 
                name="Cross-Agent Consistency Validation",
                description="Validate consistency between agent results",
                dimension=QualityDimension.CONSISTENCY,
                severity="high",
                validation_function="check_consistency",
                parameters={"consistency_threshold": 0.7},
                threshold_values={"minimum_score": 0.7},
                applicable_agents=["all"]
            ),
            ValidationRule(
                rule_id="accuracy_check",
                name="Result Accuracy Validation", 
                description="Validate accuracy against known benchmarks",
                dimension=QualityDimension.ACCURACY,
                severity="high",
                validation_function="check_accuracy",
                parameters={"accuracy_threshold": 0.85},
                threshold_values={"minimum_score": 0.8},
                applicable_agents=["crop_health_monitor", "yield_prediction"]
            ),
            ValidationRule(
                rule_id="timeliness_check",
                name="Data Timeliness Validation",
                description="Ensure data is current and within acceptable time bounds",
                dimension=QualityDimension.TIMELINESS,
                severity="medium", 
                validation_function="check_timeliness",
                parameters={"max_age_hours": 24},
                threshold_values={"minimum_score": 0.9},
                applicable_agents=["weather_intelligence", "satellite_analyst"]
            )
        ]
        
        return rules
    
    def _generate_quality_assessment(self, agent_results: Dict, validation_data: Dict,
                                   cross_validation_data: Dict, 
                                   quality_requirements: Optional[Dict]) -> QualityAssessment:
        """Generate comprehensive quality assessment"""
        
        # Extract scores from validation results
        data_validation = validation_data.get("data_validation", {})
        cross_validation = cross_validation_data.get("cross_validation", {})
        
        # Calculate dimension scores
        dimension_scores = {
            QualityDimension.COMPLETENESS.value: data_validation.get("dimension_scores", {}).get("completeness", 0.0),
            QualityDimension.CONSISTENCY.value: data_validation.get("dimension_scores", {}).get("consistency", 0.0),
            QualityDimension.VALIDITY.value: data_validation.get("dimension_scores", {}).get("validity", 0.0),
            QualityDimension.ACCURACY.value: data_validation.get("dimension_scores", {}).get("accuracy", 0.0),
            QualityDimension.PRECISION.value: cross_validation.get("overall_score", 0.0),
            QualityDimension.RELIABILITY.value: self._calculate_reliability_score(agent_results),
            QualityDimension.TIMELINESS.value: self._calculate_timeliness_score(agent_results)
        }
        
        # Calculate overall quality score
        overall_score = np.mean(list(dimension_scores.values()))
        
        # Determine quality level
        if overall_score >= 0.95:
            quality_level = QualityLevel.EXCELLENT
        elif overall_score >= 0.85:
            quality_level = QualityLevel.GOOD
        elif overall_score >= 0.70:
            quality_level = QualityLevel.ACCEPTABLE
        elif overall_score >= 0.50:
            quality_level = QualityLevel.POOR
        else:
            quality_level = QualityLevel.UNACCEPTABLE
        
        # Determine validation status
        critical_issues = [issue for issue in data_validation.get("quality_issues", []) 
                          if issue.get("severity") == "critical"]
        high_issues = [issue for issue in data_validation.get("quality_issues", [])
                      if issue.get("severity") == "high"]
        
        if critical_issues:
            validation_status = ValidationStatus.FAILED
        elif high_issues or overall_score < 0.7:
            validation_status = ValidationStatus.WARNING
        else:
            validation_status = ValidationStatus.PASSED
        
        # Collect quality issues
        quality_issues = data_validation.get("quality_issues", [])
        quality_issues.extend(self._extract_cross_validation_issues(cross_validation))
        
        # Calculate confidence intervals
        confidence_intervals = self._calculate_confidence_intervals(dimension_scores)
        
        # Generate data lineage
        data_lineage = self._generate_data_lineage(agent_results)
        
        # Create assessment
        return QualityAssessment(
            assessment_id=f"qa_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            timestamp=datetime.now(),
            overall_quality_score=overall_score,
            overall_quality_level=quality_level,
            validation_status=validation_status,
            dimension_scores=dimension_scores,
            quality_issues=quality_issues,
            recommendations=self._generate_basic_recommendations(dimension_scores),
            validated_agents=list(agent_results.keys()),
            cross_validation_results=cross_validation,
            confidence_intervals=confidence_intervals,
            data_lineage=data_lineage,
            compliance_status=self._check_compliance_status(dimension_scores, quality_requirements)
        )
    
    def _calculate_reliability_score(self, agent_results: Dict) -> float:
        """Calculate reliability score based on agent execution success"""
        
        total_agents = len(agent_results)
        successful_agents = sum(1 for result in agent_results.values() 
                               if result and result.get("status") == "success")
        
        return successful_agents / total_agents if total_agents > 0 else 0.0
    
    def _calculate_timeliness_score(self, agent_results: Dict) -> float:
        """Calculate timeliness score based on data freshness"""
        
        timeliness_scores = []
        current_time = datetime.now()
        
        for agent_name, result in agent_results.items():
            if not result:
                timeliness_scores.append(0.0)
                continue
            
            timestamp = self._extract_timestamp(result)
            if timestamp:
                age_hours = (current_time - timestamp).total_seconds() / 3600
                # Score decreases with age, 0 penalty for < 1 hour, full penalty at 24 hours
                score = max(0.0, 1.0 - age_hours / 24.0)
                timeliness_scores.append(score)
            else:
                timeliness_scores.append(0.5)  # Unknown age gets neutral score
        
        return np.mean(timeliness_scores) if timeliness_scores else 0.0
    
    def _extract_timestamp(self, result: Dict) -> Optional[datetime]:
        """Extract timestamp from result"""
        
        timestamp_fields = ["timestamp", "analysis_timestamp", "assessment_date", "prediction_date"]
        
        for field in timestamp_fields:
            if field in result:
                try:
                    return datetime.fromisoformat(result[field].replace('Z', '+00:00'))
                except:
                    continue
        
        return None
    
    def _extract_cross_validation_issues(self, cross_validation: Dict) -> List[Dict[str, Any]]:
        """Extract issues from cross-validation results"""
        
        issues = []
        validation_results = cross_validation.get("validation_results", {})
        
        for validation_type, result in validation_results.items():
            if result.get("status") == "inconsistent":
                for issue in result.get("issues", []):
                    issues.append({
                        "agent": "cross_validation",
                        "severity": "medium",
                        "issue_type": f"cross_validation_{validation_type}",
                        "description": issue.get("description", "Cross-validation inconsistency"),
                        "recommendation": "Review agent configurations and data sources"
                    })
        
        return issues
    
    def _calculate_confidence_intervals(self, dimension_scores: Dict[str, float]) -> Dict[str, Tuple[float, float]]:
        """Calculate confidence intervals for dimension scores"""
        
        confidence_intervals = {}
        
        for dimension, score in dimension_scores.items():
            # Simple confidence interval based on score and assumed uncertainty
            uncertainty = 0.05 if score > 0.8 else 0.1 if score > 0.6 else 0.15
            
            lower_bound = max(0.0, score - uncertainty)
            upper_bound = min(1.0, score + uncertainty)
            
            confidence_intervals[dimension] = (round(lower_bound, 3), round(upper_bound, 3))
        
        return confidence_intervals
    
    def _generate_data_lineage(self, agent_results: Dict) -> Dict[str, Any]:
        """Generate data lineage information"""
        
        lineage = {
            "agents_executed": list(agent_results.keys()),
            "execution_timestamp": datetime.now().isoformat(),
            "data_sources": self._identify_data_sources(agent_results),
            "processing_chain": self._identify_processing_chain(agent_results),
            "quality_checkpoints": ["data_validation", "cross_validation", "quality_assessment"]
        }
        
        return lineage
    
    def _identify_data_sources(self, agent_results: Dict) -> List[str]:
        """Identify data sources used by agents"""
        
        data_sources = set()
        
        for agent_name, result in agent_results.items():
            if "data_sources" in result:
                if isinstance(result["data_sources"], dict):
                    data_sources.update(result["data_sources"].keys())
                elif isinstance(result["data_sources"], list):
                    data_sources.update(result["data_sources"])
        
        return list(data_sources)
    
    def _identify_processing_chain(self, agent_results: Dict) -> List[str]:
        """Identify processing chain based on agent dependencies"""
        
        # Simplified processing chain based on typical agricultural workflow
        typical_chain = [
            "weather_intelligence",
            "satellite_analyst", 
            "multi_modal_fusion",
            "crop_health_monitor",
            "yield_prediction",
            "soil_carbon_intelligence"
        ]
        
        # Filter to only include executed agents
        executed_chain = [agent for agent in typical_chain if agent in agent_results]
        
        return executed_chain
    
    def _check_compliance_status(self, dimension_scores: Dict, 
                                quality_requirements: Optional[Dict]) -> Dict[str, bool]:
        """Check compliance with quality requirements"""
        
        if not quality_requirements:
            # Default compliance requirements
            quality_requirements = {
                "minimum_overall_score": 0.8,
                "minimum_accuracy": 0.85,
                "minimum_completeness": 0.9,
                "minimum_consistency": 0.8
            }
        
        compliance = {}
        
        overall_score = np.mean(list(dimension_scores.values()))
        compliance["overall_quality"] = overall_score >= quality_requirements.get("minimum_overall_score", 0.8)
        compliance["accuracy"] = dimension_scores.get("accuracy", 0.0) >= quality_requirements.get("minimum_accuracy", 0.85)
        compliance["completeness"] = dimension_scores.get("completeness", 0.0) >= quality_requirements.get("minimum_completeness", 0.9)
        compliance["consistency"] = dimension_scores.get("consistency", 0.0) >= quality_requirements.get("minimum_consistency", 0.8)
        
        return compliance
    
    def _generate_basic_recommendations(self, dimension_scores: Dict[str, float]) -> List[str]:
        """Generate basic quality improvement recommendations"""
        
        recommendations = []
        
        for dimension, score in dimension_scores.items():
            if score < 0.7:
                if dimension == "completeness":
                    recommendations.append("Improve data completeness by ensuring all required fields are populated")
                elif dimension == "consistency":
                    recommendations.append("Address consistency issues between agent results")
                elif dimension == "accuracy":
                    recommendations.append("Review agent configurations and training data to improve accuracy")
                elif dimension == "timeliness":
                    recommendations.append("Ensure data sources are providing timely updates")
                else:
                    recommendations.append(f"Improve {dimension} through systematic review and optimization")
        
        if not recommendations:
            recommendations.append("Quality metrics are within acceptable ranges - continue current practices")
        
        return recommendations
    
    def _generate_quality_report(self, quality_assessment: QualityAssessment) -> Dict[str, str]:
        """Generate comprehensive quality report"""
        
        report = {
            "executive_summary": f"Overall quality assessment: {quality_assessment.overall_quality_level.value.upper()} " +
                               f"(score: {quality_assessment.overall_quality_score:.2f}). " +
                               f"Validation status: {quality_assessment.validation_status.value}.",
            
            "quality_metrics": f"Quality assessment across {len(quality_assessment.dimension_scores)} dimensions. " +
                             f"Best performing: {max(quality_assessment.dimension_scores.items(), key=lambda x: x[1])[0]} " +
                             f"({max(quality_assessment.dimension_scores.values()):.2f}). " +
                             f"Lowest performing: {min(quality_assessment.dimension_scores.items(), key=lambda x: x[1])[0]} " +
                             f"({min(quality_assessment.dimension_scores.values()):.2f}).",
            
            "validation_results": f"Validated results from {len(quality_assessment.validated_agents)} agents. " +
                                f"Identified {len(quality_assessment.quality_issues)} quality issues requiring attention.",
            
            "compliance_status": f"Compliance assessment completed. " +
                               f"Areas meeting requirements: {sum(1 for v in quality_assessment.compliance_status.values() if v)}" +
                               f"/{len(quality_assessment.compliance_status)}.",
            
            "recommendations": f"Generated {len(quality_assessment.recommendations)} specific recommendations " +
                             "for quality improvement and system optimization."
        }
        
        return report
    
    def _generate_improvement_recommendations(self, quality_assessment: QualityAssessment,
                                            validation_data: Dict, 
                                            cross_validation_data: Dict) -> List[Dict[str, Any]]:
        """Generate detailed improvement recommendations"""
        
        recommendations = []
        
        # Critical issues
        critical_issues = [issue for issue in quality_assessment.quality_issues 
                          if issue.get("severity") == "critical"]
        
        if critical_issues:
            recommendations.append({
                "category": "Critical Issues",
                "priority": "Immediate",
                "recommendation": "Address critical quality issues before proceeding",
                "rationale": f"Found {len(critical_issues)} critical issues that must be resolved",
                "specific_actions": [issue["recommendation"] for issue in critical_issues[:3]]
            })
        
        # Dimension-specific recommendations
        low_scoring_dimensions = [(dim, score) for dim, score in quality_assessment.dimension_scores.items() 
                                 if score < 0.8]
        
        for dimension, score in sorted(low_scoring_dimensions, key=lambda x: x[1])[:3]:
            recommendations.append({
                "category": f"{dimension.title()} Improvement",
                "priority": "High" if score < 0.6 else "Medium",
                "recommendation": f"Improve {dimension} score from {score:.2f} to >0.8",
                "rationale": f"{dimension.title()} below target threshold",
                "specific_actions": self._get_dimension_specific_actions(dimension, score)
            })
        
        # Cross-validation recommendations
        cv_overall_score = cross_validation_data.get("cross_validation", {}).get("overall_score", 1.0)
        if cv_overall_score < 0.8:
            recommendations.append({
                "category": "Cross-Validation Consistency",
                "priority": "Medium",
                "recommendation": "Improve consistency between agent results",
                "rationale": f"Cross-validation score ({cv_overall_score:.2f}) indicates inconsistencies",
                "specific_actions": ["Review agent configurations", "Validate input data sources", "Check temporal alignment"]
            })
        
        return recommendations
    
    def _get_dimension_specific_actions(self, dimension: str, score: float) -> List[str]:
        """Get specific actions for improving dimension scores"""
        
        actions = {
            "completeness": [
                "Ensure all agents provide complete output structures",
                "Implement data completeness validation in agent workflows",
                "Add default values for optional fields"
            ],
            "consistency": [
                "Standardize data formats across agents",
                "Implement cross-agent validation checks",
                "Synchronize temporal references"
            ],
            "accuracy": [
                "Validate against ground truth datasets",
                "Implement ensemble methods for improved accuracy",
                "Review and update model training data"
            ],
            "timeliness": [
                "Implement real-time data refresh mechanisms",
                "Set up automated data quality monitoring",
                "Establish data freshness thresholds"
            ]
        }
        
        return actions.get(dimension, ["Review and optimize implementation"])
    
    def _evaluate_quality_gates(self, quality_assessment: QualityAssessment,
                               quality_requirements: Optional[Dict]) -> Dict[str, Any]:
        """Evaluate if results pass quality gates"""
        
        gates = {
            "overall_quality_gate": {
                "passed": quality_assessment.validation_status != ValidationStatus.FAILED,
                "threshold": quality_requirements.get("minimum_overall_score", 0.8) if quality_requirements else 0.8,
                "actual_score": quality_assessment.overall_quality_score,
                "status": quality_assessment.validation_status.value
            },
            "critical_issues_gate": {
                "passed": len([i for i in quality_assessment.quality_issues if i.get("severity") == "critical"]) == 0,
                "critical_issues_count": len([i for i in quality_assessment.quality_issues if i.get("severity") == "critical"]),
                "status": "passed" if len([i for i in quality_assessment.quality_issues if i.get("severity") == "critical"]) == 0 else "failed"
            },
            "compliance_gate": {
                "passed": all(quality_assessment.compliance_status.values()),
                "compliance_rate": sum(quality_assessment.compliance_status.values()) / len(quality_assessment.compliance_status),
                "failed_requirements": [k for k, v in quality_assessment.compliance_status.items() if not v],
                "status": "passed" if all(quality_assessment.compliance_status.values()) else "failed"
            }
        }
        
        # Overall gate status
        gates["overall_gate_status"] = {
            "passed": all(gate["passed"] for gate in gates.values() if isinstance(gate, dict) and "passed" in gate),
            "recommendation": "Proceed with results" if all(gate["passed"] for gate in gates.values() if isinstance(gate, dict) and "passed" in gate) else "Review and address quality issues before proceeding"
        }
        
        return gates
    
    def _log_quality_request(self, quality_input: QualityInput, 
                           quality_requirements: Optional[Dict]):
        """Log quality assessment request for tracking and debugging"""
        
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "agents_assessed": list(quality_input.agent_results.keys()),
            "cross_validation_enabled": quality_input.cross_validation_enabled,
            "confidence_level": quality_input.confidence_level,
            "strict_mode": quality_input.strict_mode,
            "custom_requirements": quality_requirements is not None
        }
        
        print(f"[QUALITY_ASSURANCE] New assessment request: {json.dumps(log_entry, indent=2)}")
    
    def get_validation_rules(self) -> List[Dict[str, Any]]:
        """Get list of active validation rules"""
        
        return [
            {
                "rule_id": rule.rule_id,
                "name": rule.name,
                "description": rule.description,
                "dimension": rule.dimension.value,
                "severity": rule.severity,
                "applicable_agents": rule.applicable_agents
            } for rule in self.validation_rules
        ]
    
    def get_quality_dimensions(self) -> List[str]:
        """Get list of quality dimensions assessed"""
        
        return [dimension.value for dimension in QualityDimension]
    
    def get_agent_status(self) -> Dict[str, Any]:
        """Get current agent status and capabilities"""
        
        return {
            "agent_role": "Quality Assurance Specialist",
            "status": "active",
            "validation_rules_count": len(self.validation_rules),
            "quality_dimensions": self.get_quality_dimensions(),
            "assessment_capabilities": [
                "multi_dimensional_quality_assessment",
                "cross_agent_validation",
                "data_completeness_checking",
                "consistency_validation",
                "accuracy_assessment",
                "timeliness_evaluation",
                "compliance_verification",
                "quality_reporting",
                "improvement_recommendations"
            ],
            "tools_available": [
                "DataValidationTool",
                "CrossValidationTool"
            ],
            "timestamp": datetime.now().isoformat()
        }