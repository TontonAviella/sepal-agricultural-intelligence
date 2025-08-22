"""
Google Cloud Platform Enhanced Agricultural Tools
Advanced tools leveraging GCP services and Earth Engine for agricultural analysis
"""

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
import json

from crewai_tools import BaseTool
from pydantic import BaseModel, Field

# Import GCP services
from gcp_config import GCPEarthEngineManager
from services.earth_engine_service import EarthEngineService, ImageCollectionQuery

class GCPSatelliteAnalysisTool(BaseTool):
    """
    Advanced satellite analysis tool using Google Earth Engine
    Provides real satellite data access and vegetation index calculation
    """
    
    name: str = "GCP Satellite Analysis"
    description: str = "Analyze real satellite imagery using Google Earth Engine for vegetation indices, crop monitoring, and temporal analysis"
    
    def __init__(self):
        super().__init__()
        self.logger = logging.getLogger(__name__)
        self.gcp_manager = None
        self.ee_service = None
        self._initialize_services()
    
    def _initialize_services(self):
        """Initialize GCP and Earth Engine services"""
        try:
            self.gcp_manager = GCPEarthEngineManager()
            # Initialize services asynchronously in the run method
        except Exception as e:
            self.logger.error(f"Failed to initialize GCP services: {str(e)}")
    
    async def _ensure_services_initialized(self):
        """Ensure services are initialized"""
        if not self.ee_service:
            try:
                # Initialize all services
                init_results = await self.gcp_manager.initialize_all_services()
                if init_results['overall_success']:
                    self.ee_service = EarthEngineService(self.gcp_manager.ee_config)
                    self.logger.info("GCP and Earth Engine services initialized successfully")
                else:
                    raise Exception("Failed to initialize GCP services")
            except Exception as e:
                self.logger.error(f"Service initialization failed: {str(e)}")
                raise
    
    def _run(self, 
             geometry: Dict[str, Any],
             start_date: str,
             end_date: str,
             satellite: str = "sentinel2",
             indices: List[str] = None,
             analysis_type: str = "vegetation_indices") -> str:
        """
        Run satellite analysis using Earth Engine
        
        Args:
            geometry: GeoJSON geometry of the area
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            satellite: Satellite to use (sentinel2, landsat8, landsat9)
            indices: List of vegetation indices to calculate
            analysis_type: Type of analysis to perform
            
        Returns:
            JSON string with analysis results
        """
        return asyncio.run(self._async_run(geometry, start_date, end_date, satellite, indices, analysis_type))
    
    async def _async_run(self, geometry, start_date, end_date, satellite, indices, analysis_type):
        """Async implementation of satellite analysis"""
        try:
            await self._ensure_services_initialized()
            
            # Map satellite names to Earth Engine collection IDs
            satellite_collections = {
                'sentinel2': 'COPERNICUS/S2_SR_HARMONIZED',
                'landsat8': 'LANDSAT/LC08/C02/T1_L2',
                'landsat9': 'LANDSAT/LC09/C02/T1_L2'
            }
            
            collection_id = satellite_collections.get(satellite, 'COPERNICUS/S2_SR_HARMONIZED')
            
            # Default indices if none specified
            if indices is None:
                indices = ['NDVI', 'EVI', 'NDWI', 'SAVI']
            
            if analysis_type == "vegetation_indices":
                # Calculate vegetation indices
                result = await self.ee_service.calculate_vegetation_indices(
                    collection_id=collection_id,
                    geometry=geometry,
                    start_date=start_date,
                    end_date=end_date,
                    indices=indices
                )
            
            elif analysis_type == "change_detection":
                # Perform change detection
                # Split time period in half for baseline vs comparison
                start_dt = datetime.strptime(start_date, '%Y-%m-%d')
                end_dt = datetime.strptime(end_date, '%Y-%m-%d')
                mid_dt = start_dt + (end_dt - start_dt) / 2
                
                result = await self.ee_service.perform_change_detection(
                    collection_id=collection_id,
                    geometry=geometry,
                    baseline_start=start_date,
                    baseline_end=mid_dt.strftime('%Y-%m-%d'),
                    comparison_start=mid_dt.strftime('%Y-%m-%d'),
                    comparison_end=end_date,
                    index='NDVI'
                )
            
            else:
                # Basic satellite imagery query
                query = ImageCollectionQuery(
                    collection=collection_id,
                    start_date=start_date,
                    end_date=end_date,
                    geometry=geometry,
                    cloud_threshold=20.0,
                    bands=indices
                )
                result = await self.ee_service.get_satellite_imagery(query)
            
            return json.dumps(result, indent=2)
            
        except Exception as e:
            error_result = {
                'status': 'error',
                'message': f'Satellite analysis failed: {str(e)}',
                'timestamp': datetime.now().isoformat()
            }
            return json.dumps(error_result, indent=2)


class GCPClimateDataTool(BaseTool):
    """
    Climate data analysis tool using Google Earth Engine climate collections
    Provides access to ERA5, CHIRPS, TerraClimate, and other climate datasets
    """
    
    name: str = "GCP Climate Data Analysis"
    description: str = "Access and analyze climate data from Google Earth Engine including ERA5, CHIRPS, and TerraClimate for agricultural weather analysis"
    
    def __init__(self):
        super().__init__()
        self.logger = logging.getLogger(__name__)
        self.gcp_manager = None
        self.ee_service = None
        self._initialize_services()
    
    def _initialize_services(self):
        """Initialize GCP and Earth Engine services"""
        try:
            self.gcp_manager = GCPEarthEngineManager()
        except Exception as e:
            self.logger.error(f"Failed to initialize GCP services: {str(e)}")
    
    async def _ensure_services_initialized(self):
        """Ensure services are initialized"""
        if not self.ee_service:
            try:
                init_results = await self.gcp_manager.initialize_all_services()
                if init_results['overall_success']:
                    self.ee_service = EarthEngineService(self.gcp_manager.ee_config)
                else:
                    raise Exception("Failed to initialize GCP services")
            except Exception as e:
                self.logger.error(f"Service initialization failed: {str(e)}")
                raise
    
    def _run(self,
             geometry: Dict[str, Any],
             start_date: str,
             end_date: str,
             dataset: str = "era5",
             variables: List[str] = None) -> str:
        """
        Run climate data analysis
        
        Args:
            geometry: GeoJSON geometry of the area
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            dataset: Climate dataset (era5, chirps, terraclimate, gridmet)
            variables: List of climate variables to extract
            
        Returns:
            JSON string with climate analysis results
        """
        return asyncio.run(self._async_run(geometry, start_date, end_date, dataset, variables))
    
    async def _async_run(self, geometry, start_date, end_date, dataset, variables):
        """Async implementation of climate data analysis"""
        try:
            await self._ensure_services_initialized()
            
            # Map dataset names to Earth Engine collection IDs
            climate_collections = {
                'era5': 'ECMWF/ERA5_LAND/DAILY_AGGR',
                'chirps': 'UCSB-CHG/CHIRPS/DAILY',
                'terraclimate': 'IDAHO_EPSCOR/TERRACLIMATE',
                'gridmet': 'IDAHO_EPSCOR/GRIDMET'
            }
            
            collection_id = climate_collections.get(dataset, 'ECMWF/ERA5_LAND/DAILY_AGGR')
            
            # Get climate data
            result = await self.ee_service.get_climate_data(
                collection_id=collection_id,
                geometry=geometry,
                start_date=start_date,
                end_date=end_date,
                variables=variables
            )
            
            return json.dumps(result, indent=2)
            
        except Exception as e:
            error_result = {
                'status': 'error',
                'message': f'Climate data analysis failed: {str(e)}',
                'timestamp': datetime.now().isoformat()
            }
            return json.dumps(error_result, indent=2)


class GCPDataStorageTool(BaseTool):
    """
    Google Cloud Storage tool for agricultural data persistence and retrieval
    Handles caching, result storage, and data management
    """
    
    name: str = "GCP Data Storage"
    description: str = "Store and retrieve agricultural analysis results using Google Cloud Storage for data persistence, caching, and sharing"
    
    def __init__(self):
        super().__init__()
        self.logger = logging.getLogger(__name__)
        self.gcp_manager = None
        self.storage_client = None
        self._initialize_services()
    
    def _initialize_services(self):
        """Initialize GCP services"""
        try:
            self.gcp_manager = GCPEarthEngineManager()
        except Exception as e:
            self.logger.error(f"Failed to initialize GCP services: {str(e)}")
    
    async def _ensure_services_initialized(self):
        """Ensure services are initialized"""
        if not self.storage_client:
            try:
                init_results = await self.gcp_manager.initialize_all_services()
                if init_results['overall_success']:
                    self.storage_client = self.gcp_manager.gcp_config.storage_client
                else:
                    raise Exception("Failed to initialize GCP services")
            except Exception as e:
                self.logger.error(f"Service initialization failed: {str(e)}")
                raise
    
    def _run(self,
             action: str,
             bucket_type: str = "results",
             file_path: str = "",
             data: Dict[str, Any] = None) -> str:
        """
        Perform storage operations
        
        Args:
            action: Action to perform (store, retrieve, list, delete)
            bucket_type: Type of bucket (data, results, cache)
            file_path: Path/key for the file in storage
            data: Data to store (for store action)
            
        Returns:
            JSON string with operation results
        """
        return asyncio.run(self._async_run(action, bucket_type, file_path, data))
    
    async def _async_run(self, action, bucket_type, file_path, data):
        """Async implementation of storage operations"""
        try:
            await self._ensure_services_initialized()
            
            # Get bucket name
            bucket_names = {
                'data': self.gcp_manager.gcp_config.storage_bucket,
                'results': self.gcp_manager.gcp_config.results_bucket,
                'cache': self.gcp_manager.gcp_config.cache_bucket
            }
            
            bucket_name = bucket_names.get(bucket_type, bucket_names['results'])
            bucket = self.storage_client.bucket(bucket_name)
            
            if action == "store":
                # Store data
                blob = bucket.blob(file_path)
                if isinstance(data, dict):
                    blob.upload_from_string(json.dumps(data), content_type='application/json')
                else:
                    blob.upload_from_string(str(data))
                
                result = {
                    'status': 'success',
                    'action': 'store',
                    'bucket': bucket_name,
                    'file_path': file_path,
                    'size_bytes': blob.size,
                    'timestamp': datetime.now().isoformat()
                }
            
            elif action == "retrieve":
                # Retrieve data
                blob = bucket.blob(file_path)
                if blob.exists():
                    content = blob.download_as_text()
                    try:
                        # Try to parse as JSON
                        data_content = json.loads(content)
                    except:
                        # Return as string if not JSON
                        data_content = content
                    
                    result = {
                        'status': 'success',
                        'action': 'retrieve',
                        'bucket': bucket_name,
                        'file_path': file_path,
                        'data': data_content,
                        'timestamp': datetime.now().isoformat()
                    }
                else:
                    result = {
                        'status': 'error',
                        'message': f'File not found: {file_path}',
                        'bucket': bucket_name
                    }
            
            elif action == "list":
                # List files
                blobs = bucket.list_blobs(prefix=file_path)
                files = [{'name': blob.name, 'size': blob.size, 'updated': blob.updated.isoformat()} 
                        for blob in blobs]
                
                result = {
                    'status': 'success',
                    'action': 'list',
                    'bucket': bucket_name,
                    'prefix': file_path,
                    'files': files,
                    'count': len(files),
                    'timestamp': datetime.now().isoformat()
                }
            
            elif action == "delete":
                # Delete file
                blob = bucket.blob(file_path)
                if blob.exists():
                    blob.delete()
                    result = {
                        'status': 'success',
                        'action': 'delete',
                        'bucket': bucket_name,
                        'file_path': file_path,
                        'timestamp': datetime.now().isoformat()
                    }
                else:
                    result = {
                        'status': 'error',
                        'message': f'File not found: {file_path}',
                        'bucket': bucket_name
                    }
            
            else:
                result = {
                    'status': 'error',
                    'message': f'Unknown action: {action}',
                    'supported_actions': ['store', 'retrieve', 'list', 'delete']
                }
            
            return json.dumps(result, indent=2)
            
        except Exception as e:
            error_result = {
                'status': 'error',
                'message': f'Storage operation failed: {str(e)}',
                'timestamp': datetime.now().isoformat()
            }
            return json.dumps(error_result, indent=2)


class GCPBigQueryTool(BaseTool):
    """
    BigQuery tool for large-scale agricultural data analysis and storage
    Provides SQL-based analysis capabilities and data warehousing
    """
    
    name: str = "GCP BigQuery Analysis"
    description: str = "Perform large-scale agricultural data analysis using BigQuery SQL for data warehousing, analytics, and reporting"
    
    def __init__(self):
        super().__init__()
        self.logger = logging.getLogger(__name__)
        self.gcp_manager = None
        self.bigquery_client = None
        self._initialize_services()
    
    def _initialize_services(self):
        """Initialize GCP services"""
        try:
            self.gcp_manager = GCPEarthEngineManager()
        except Exception as e:
            self.logger.error(f"Failed to initialize GCP services: {str(e)}")
    
    async def _ensure_services_initialized(self):
        """Ensure services are initialized"""
        if not self.bigquery_client:
            try:
                init_results = await self.gcp_manager.initialize_all_services()
                if init_results['overall_success']:
                    self.bigquery_client = self.gcp_manager.gcp_config.bigquery_client
                else:
                    raise Exception("Failed to initialize GCP services")
            except Exception as e:
                self.logger.error(f"Service initialization failed: {str(e)}")
                raise
    
    def _run(self,
             action: str,
             table_name: str = "",
             data: Dict[str, Any] = None,
             query: str = "",
             filters: Dict[str, Any] = None) -> str:
        """
        Perform BigQuery operations
        
        Args:
            action: Action to perform (insert, query, create_table, get_stats)
            table_name: Table name for operations
            data: Data to insert (for insert action)
            query: SQL query to execute (for query action)
            filters: Filters for data retrieval
            
        Returns:
            JSON string with operation results
        """
        return asyncio.run(self._async_run(action, table_name, data, query, filters))
    
    async def _async_run(self, action, table_name, data, query, filters):
        """Async implementation of BigQuery operations"""
        try:
            await self._ensure_services_initialized()
            
            dataset_id = self.gcp_manager.gcp_config.bigquery_dataset
            
            if action == "insert":
                # Insert data into table
                table_ref = self.bigquery_client.dataset(dataset_id).table(table_name)
                table = self.bigquery_client.get_table(table_ref)
                
                # Ensure data is in list format
                if isinstance(data, dict):
                    rows_to_insert = [data]
                else:
                    rows_to_insert = data
                
                errors = self.bigquery_client.insert_rows_json(table, rows_to_insert)
                
                if errors:
                    result = {
                        'status': 'error',
                        'message': 'Insert failed',
                        'errors': errors
                    }
                else:
                    result = {
                        'status': 'success',
                        'action': 'insert',
                        'table': f"{dataset_id}.{table_name}",
                        'rows_inserted': len(rows_to_insert),
                        'timestamp': datetime.now().isoformat()
                    }
            
            elif action == "query":
                # Execute SQL query
                if not query:
                    # Build basic query with filters
                    query = f"SELECT * FROM `{self.gcp_manager.gcp_config.project_id}.{dataset_id}.{table_name}`"
                    
                    if filters:
                        where_clauses = []
                        for field, value in filters.items():
                            if isinstance(value, str):
                                where_clauses.append(f"{field} = '{value}'")
                            else:
                                where_clauses.append(f"{field} = {value}")
                        
                        if where_clauses:
                            query += " WHERE " + " AND ".join(where_clauses)
                    
                    query += " LIMIT 100"  # Default limit
                
                query_job = self.bigquery_client.query(query)
                results = query_job.result()
                
                # Convert results to list of dictionaries
                rows = []
                for row in results:
                    rows.append(dict(row))
                
                result = {
                    'status': 'success',
                    'action': 'query',
                    'query': query,
                    'rows': rows,
                    'row_count': len(rows),
                    'timestamp': datetime.now().isoformat()
                }
            
            elif action == "get_stats":
                # Get table statistics
                table_ref = self.bigquery_client.dataset(dataset_id).table(table_name)
                table = self.bigquery_client.get_table(table_ref)
                
                result = {
                    'status': 'success',
                    'action': 'get_stats',
                    'table': f"{dataset_id}.{table_name}",
                    'num_rows': table.num_rows,
                    'num_bytes': table.num_bytes,
                    'created': table.created.isoformat() if table.created else None,
                    'modified': table.modified.isoformat() if table.modified else None,
                    'schema': [{'name': field.name, 'type': field.field_type} for field in table.schema],
                    'timestamp': datetime.now().isoformat()
                }
            
            else:
                result = {
                    'status': 'error',
                    'message': f'Unknown action: {action}',
                    'supported_actions': ['insert', 'query', 'get_stats']
                }
            
            return json.dumps(result, indent=2)
            
        except Exception as e:
            error_result = {
                'status': 'error',
                'message': f'BigQuery operation failed: {str(e)}',
                'timestamp': datetime.now().isoformat()
            }
            return json.dumps(error_result, indent=2)


# Export all tools
__all__ = [
    'GCPSatelliteAnalysisTool',
    'GCPClimateDataTool', 
    'GCPDataStorageTool',
    'GCPBigQueryTool'
]