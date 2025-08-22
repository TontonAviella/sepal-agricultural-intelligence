"""
Google Cloud Platform and Earth Engine Configuration
Centralized configuration for GCP services and Earth Engine integration
"""

import os
import json
import logging
from typing import Dict, List, Any, Optional
from pathlib import Path
import ee
from google.cloud import storage, bigquery, functions_v1
from google.oauth2 import service_account
from google.auth import default
import google.auth.exceptions

class GCPConfig:
    """Google Cloud Platform configuration and authentication"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # GCP Configuration
        self.project_id = os.getenv('GCP_PROJECT_ID', 'sepal-agricultural-intelligence')
        self.region = os.getenv('GCP_REGION', 'us-central1')
        self.zone = os.getenv('GCP_ZONE', 'us-central1-a')
        
        # Service Account Configuration
        self.service_account_path = os.getenv('GOOGLE_APPLICATION_CREDENTIALS')
        self.service_account_email = os.getenv('GCP_SERVICE_ACCOUNT_EMAIL')
        
        # Storage Configuration
        self.storage_bucket = os.getenv('GCP_STORAGE_BUCKET', f'{self.project_id}-agricultural-data')
        self.results_bucket = os.getenv('GCP_RESULTS_BUCKET', f'{self.project_id}-analysis-results')
        self.cache_bucket = os.getenv('GCP_CACHE_BUCKET', f'{self.project_id}-cache')
        
        # BigQuery Configuration
        self.bigquery_dataset = os.getenv('BIGQUERY_DATASET', 'agricultural_intelligence')
        self.weather_table = os.getenv('WEATHER_TABLE', 'weather_data')
        self.satellite_table = os.getenv('SATELLITE_TABLE', 'satellite_data')
        self.yield_table = os.getenv('YIELD_TABLE', 'yield_predictions')
        self.carbon_table = os.getenv('CARBON_TABLE', 'carbon_analysis')
        
        # Cloud Functions Configuration
        self.functions_region = os.getenv('FUNCTIONS_REGION', 'us-central1')
        self.weather_function = os.getenv('WEATHER_FUNCTION', 'process-weather-data')
        self.satellite_function = os.getenv('SATELLITE_FUNCTION', 'process-satellite-data')
        
        # Initialize clients
        self.credentials = None
        self.storage_client = None
        self.bigquery_client = None
        self.functions_client = None
        
    def initialize_authentication(self) -> bool:
        """Initialize GCP authentication"""
        try:
            if self.service_account_path and os.path.exists(self.service_account_path):
                # Use service account file
                self.credentials = service_account.Credentials.from_service_account_file(
                    self.service_account_path,
                    scopes=[
                        'https://www.googleapis.com/auth/cloud-platform',
                        'https://www.googleapis.com/auth/earthengine'
                    ]
                )
                self.logger.info("Using service account authentication")
            else:
                # Use default credentials (ADC)
                self.credentials, project = default(scopes=[
                    'https://www.googleapis.com/auth/cloud-platform',
                    'https://www.googleapis.com/auth/earthengine'
                ])
                if not self.project_id:
                    self.project_id = project
                self.logger.info("Using application default credentials")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to initialize GCP authentication: {str(e)}")
            return False
    
    def initialize_clients(self) -> Dict[str, bool]:
        """Initialize GCP service clients"""
        results = {}
        
        try:
            # Storage client
            if self.credentials:
                self.storage_client = storage.Client(
                    project=self.project_id,
                    credentials=self.credentials
                )
            else:
                self.storage_client = storage.Client(project=self.project_id)
            results['storage'] = True
            self.logger.info("Storage client initialized")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize Storage client: {str(e)}")
            results['storage'] = False
        
        try:
            # BigQuery client
            if self.credentials:
                self.bigquery_client = bigquery.Client(
                    project=self.project_id,
                    credentials=self.credentials
                )
            else:
                self.bigquery_client = bigquery.Client(project=self.project_id)
            results['bigquery'] = True
            self.logger.info("BigQuery client initialized")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize BigQuery client: {str(e)}")
            results['bigquery'] = False
        
        try:
            # Cloud Functions client
            if self.credentials:
                self.functions_client = functions_v1.CloudFunctionsServiceClient(
                    credentials=self.credentials
                )
            else:
                self.functions_client = functions_v1.CloudFunctionsServiceClient()
            results['functions'] = True
            self.logger.info("Cloud Functions client initialized")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize Cloud Functions client: {str(e)}")
            results['functions'] = False
        
        return results
    
    def create_buckets(self) -> Dict[str, bool]:
        """Create necessary storage buckets"""
        results = {}
        
        if not self.storage_client:
            self.logger.error("Storage client not initialized")
            return {'error': True}
        
        buckets_to_create = [
            self.storage_bucket,
            self.results_bucket,
            self.cache_bucket
        ]
        
        for bucket_name in buckets_to_create:
            try:
                # Check if bucket exists
                bucket = self.storage_client.bucket(bucket_name)
                if not bucket.exists():
                    # Create bucket
                    bucket = self.storage_client.create_bucket(
                        bucket_name,
                        location=self.region
                    )
                    self.logger.info(f"Created bucket: {bucket_name}")
                else:
                    self.logger.info(f"Bucket already exists: {bucket_name}")
                
                results[bucket_name] = True
                
            except Exception as e:
                self.logger.error(f"Failed to create/verify bucket {bucket_name}: {str(e)}")
                results[bucket_name] = False
        
        return results
    
    def setup_bigquery_dataset(self) -> bool:
        """Set up BigQuery dataset and tables"""
        try:
            if not self.bigquery_client:
                self.logger.error("BigQuery client not initialized")
                return False
            
            # Create dataset
            dataset_id = f"{self.project_id}.{self.bigquery_dataset}"
            dataset = bigquery.Dataset(dataset_id)
            dataset.location = self.region
            
            try:
                dataset = self.bigquery_client.create_dataset(dataset, exists_ok=True)
                self.logger.info(f"Created/verified dataset: {self.bigquery_dataset}")
            except Exception as e:
                self.logger.error(f"Failed to create dataset: {str(e)}")
                return False
            
            # Create tables
            tables_schema = {
                self.weather_table: self._get_weather_table_schema(),
                self.satellite_table: self._get_satellite_table_schema(),
                self.yield_table: self._get_yield_table_schema(),
                self.carbon_table: self._get_carbon_table_schema()
            }
            
            for table_name, schema in tables_schema.items():
                try:
                    table_id = f"{dataset_id}.{table_name}"
                    table = bigquery.Table(table_id, schema=schema)
                    table = self.bigquery_client.create_table(table, exists_ok=True)
                    self.logger.info(f"Created/verified table: {table_name}")
                except Exception as e:
                    self.logger.error(f"Failed to create table {table_name}: {str(e)}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to setup BigQuery dataset: {str(e)}")
            return False
    
    def _get_weather_table_schema(self) -> List[bigquery.SchemaField]:
        """Get schema for weather data table"""
        return [
            bigquery.SchemaField("timestamp", "TIMESTAMP", mode="REQUIRED"),
            bigquery.SchemaField("geometry", "GEOGRAPHY", mode="REQUIRED"),
            bigquery.SchemaField("source", "STRING", mode="REQUIRED"),
            bigquery.SchemaField("temperature", "FLOAT", mode="NULLABLE"),
            bigquery.SchemaField("precipitation", "FLOAT", mode="NULLABLE"),
            bigquery.SchemaField("humidity", "FLOAT", mode="NULLABLE"),
            bigquery.SchemaField("wind_speed", "FLOAT", mode="NULLABLE"),
            bigquery.SchemaField("solar_radiation", "FLOAT", mode="NULLABLE"),
            bigquery.SchemaField("pressure", "FLOAT", mode="NULLABLE"),
            bigquery.SchemaField("agricultural_indices", "JSON", mode="NULLABLE"),
            bigquery.SchemaField("quality_flags", "JSON", mode="NULLABLE"),
            bigquery.SchemaField("created_at", "TIMESTAMP", mode="REQUIRED")
        ]
    
    def _get_satellite_table_schema(self) -> List[bigquery.SchemaField]:
        """Get schema for satellite data table"""
        return [
            bigquery.SchemaField("timestamp", "TIMESTAMP", mode="REQUIRED"),
            bigquery.SchemaField("geometry", "GEOGRAPHY", mode="REQUIRED"),
            bigquery.SchemaField("satellite", "STRING", mode="REQUIRED"),
            bigquery.SchemaField("scene_id", "STRING", mode="REQUIRED"),
            bigquery.SchemaField("cloud_coverage", "FLOAT", mode="NULLABLE"),
            bigquery.SchemaField("vegetation_indices", "JSON", mode="NULLABLE"),
            bigquery.SchemaField("spectral_bands", "JSON", mode="NULLABLE"),
            bigquery.SchemaField("quality_metrics", "JSON", mode="NULLABLE"),
            bigquery.SchemaField("processing_level", "STRING", mode="NULLABLE"),
            bigquery.SchemaField("created_at", "TIMESTAMP", mode="REQUIRED")
        ]
    
    def _get_yield_table_schema(self) -> List[bigquery.SchemaField]:
        """Get schema for yield predictions table"""
        return [
            bigquery.SchemaField("prediction_id", "STRING", mode="REQUIRED"),
            bigquery.SchemaField("timestamp", "TIMESTAMP", mode="REQUIRED"),
            bigquery.SchemaField("geometry", "GEOGRAPHY", mode="REQUIRED"),
            bigquery.SchemaField("crop_type", "STRING", mode="REQUIRED"),
            bigquery.SchemaField("predicted_yield", "FLOAT", mode="REQUIRED"),
            bigquery.SchemaField("confidence_interval", "JSON", mode="NULLABLE"),
            bigquery.SchemaField("model_type", "STRING", mode="REQUIRED"),
            bigquery.SchemaField("input_features", "JSON", mode="NULLABLE"),
            bigquery.SchemaField("quality_score", "FLOAT", mode="NULLABLE"),
            bigquery.SchemaField("created_at", "TIMESTAMP", mode="REQUIRED")
        ]
    
    def _get_carbon_table_schema(self) -> List[bigquery.SchemaField]:
        """Get schema for carbon analysis table"""
        return [
            bigquery.SchemaField("analysis_id", "STRING", mode="REQUIRED"),
            bigquery.SchemaField("timestamp", "TIMESTAMP", mode="REQUIRED"),
            bigquery.SchemaField("geometry", "GEOGRAPHY", mode="REQUIRED"),
            bigquery.SchemaField("land_use_type", "STRING", mode="REQUIRED"),
            bigquery.SchemaField("carbon_stock", "FLOAT", mode="NULLABLE"),
            bigquery.SchemaField("sequestration_potential", "JSON", mode="NULLABLE"),
            bigquery.SchemaField("credit_potential", "JSON", mode="NULLABLE"),
            bigquery.SchemaField("management_practices", "JSON", mode="NULLABLE"),
            bigquery.SchemaField("quality_score", "FLOAT", mode="NULLABLE"),
            bigquery.SchemaField("created_at", "TIMESTAMP", mode="REQUIRED")
        ]
    
    def get_config_summary(self) -> Dict[str, Any]:
        """Get configuration summary"""
        return {
            'project_id': self.project_id,
            'region': self.region,
            'storage_buckets': {
                'data': self.storage_bucket,
                'results': self.results_bucket,
                'cache': self.cache_bucket
            },
            'bigquery': {
                'dataset': self.bigquery_dataset,
                'tables': [self.weather_table, self.satellite_table, self.yield_table, self.carbon_table]
            },
            'authentication': {
                'service_account_configured': bool(self.service_account_path),
                'credentials_available': bool(self.credentials)
            }
        }


class EarthEngineConfig:
    """Google Earth Engine configuration and initialization"""
    
    def __init__(self, gcp_config: Optional[GCPConfig] = None):
        self.logger = logging.getLogger(__name__)
        self.gcp_config = gcp_config
        
        # Earth Engine Configuration
        self.ee_project = os.getenv('EE_PROJECT', None)
        self.ee_service_account_path = os.getenv('EE_SERVICE_ACCOUNT_KEY', None)
        
        # Satellite Collections
        self.satellite_collections = {
            'sentinel2': 'COPERNICUS/S2_SR_HARMONIZED',
            'landsat8': 'LANDSAT/LC08/C02/T1_L2',
            'landsat9': 'LANDSAT/LC09/C02/T1_L2',
            'modis': 'MODIS/061/MOD13Q1',
            'sentinel1': 'COPERNICUS/S1_GRD'
        }
        
        # Climate Collections
        self.climate_collections = {
            'era5': 'ECMWF/ERA5_LAND/DAILY_AGGR',
            'chirps': 'UCSB-CHG/CHIRPS/DAILY',
            'terraclimate': 'IDAHO_EPSCOR/TERRACLIMATE',
            'gridmet': 'IDAHO_EPSCOR/GRIDMET'
        }
        
        # Other useful collections
        self.ancillary_collections = {
            'dem': 'USGS/SRTMGL1_003',
            'soil': 'OpenLandMap/SOL/SOL_ORGANIC-CARBON_USDA-6A1C_M/v02',
            'land_cover': 'ESA/WorldCover/v200'
        }
        
        self.initialized = False
    
    def initialize_earth_engine(self) -> bool:
        """Initialize Google Earth Engine"""
        try:
            if self.ee_service_account_path and os.path.exists(self.ee_service_account_path):
                # Use service account for Earth Engine
                credentials = ee.ServiceAccountCredentials(
                    email=None,  # Will be read from the key file
                    key_file=self.ee_service_account_path
                )
                ee.Initialize(credentials, project=self.ee_project)
                self.logger.info("Earth Engine initialized with service account")
                
            elif self.gcp_config and self.gcp_config.credentials:
                # Use GCP credentials for Earth Engine
                ee.Initialize(
                    credentials=self.gcp_config.credentials,
                    project=self.ee_project or self.gcp_config.project_id
                )
                self.logger.info("Earth Engine initialized with GCP credentials")
                
            else:
                # Try to initialize with default authentication
                ee.Initialize(project=self.ee_project)
                self.logger.info("Earth Engine initialized with default authentication")
            
            # Test the connection
            test_image = ee.Image('LANDSAT/LC08/C02/T1_L2/LC08_044034_20140318')
            test_info = test_image.getInfo()
            
            self.initialized = True
            self.logger.info("Earth Engine connection verified successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to initialize Earth Engine: {str(e)}")
            self.initialized = False
            return False
    
    def test_collections_access(self) -> Dict[str, bool]:
        """Test access to key Earth Engine collections"""
        if not self.initialized:
            return {'error': 'Earth Engine not initialized'}
        
        results = {}
        
        # Test satellite collections
        for name, collection_id in self.satellite_collections.items():
            try:
                collection = ee.ImageCollection(collection_id)
                # Try to get basic info
                size = collection.limit(1).size().getInfo()
                results[f"satellite_{name}"] = True
                self.logger.info(f"Successfully accessed collection: {name}")
            except Exception as e:
                results[f"satellite_{name}"] = False
                self.logger.error(f"Failed to access collection {name}: {str(e)}")
        
        # Test climate collections
        for name, collection_id in self.climate_collections.items():
            try:
                collection = ee.ImageCollection(collection_id)
                size = collection.limit(1).size().getInfo()
                results[f"climate_{name}"] = True
                self.logger.info(f"Successfully accessed collection: {name}")
            except Exception as e:
                results[f"climate_{name}"] = False
                self.logger.error(f"Failed to access collection {name}: {str(e)}")
        
        return results
    
    def get_collection_info(self, collection_type: str, collection_name: str) -> Optional[Dict]:
        """Get information about a specific collection"""
        if not self.initialized:
            return None
        
        collection_maps = {
            'satellite': self.satellite_collections,
            'climate': self.climate_collections,
            'ancillary': self.ancillary_collections
        }
        
        if collection_type not in collection_maps:
            return None
        
        collection_id = collection_maps[collection_type].get(collection_name)
        if not collection_id:
            return None
        
        try:
            collection = ee.ImageCollection(collection_id)
            
            # Get basic collection info
            info = {
                'collection_id': collection_id,
                'collection_name': collection_name,
                'type': collection_type,
                'total_images': collection.size().getInfo(),
                'date_range': {
                    'start': collection.aggregate_min('system:time_start').getInfo(),
                    'end': collection.aggregate_max('system:time_start').getInfo()
                }
            }
            
            # Get sample image info
            sample_image = collection.first()
            image_info = sample_image.getInfo()
            
            info['band_names'] = image_info.get('bands', [])
            info['properties'] = list(image_info.get('properties', {}).keys())
            
            return info
            
        except Exception as e:
            self.logger.error(f"Failed to get collection info for {collection_name}: {str(e)}")
            return None
    
    def get_available_collections(self) -> Dict[str, List[str]]:
        """Get list of available collections by type"""
        return {
            'satellite': list(self.satellite_collections.keys()),
            'climate': list(self.climate_collections.keys()),
            'ancillary': list(self.ancillary_collections.keys())
        }
    
    def get_config_summary(self) -> Dict[str, Any]:
        """Get Earth Engine configuration summary"""
        return {
            'initialized': self.initialized,
            'project': self.ee_project,
            'service_account_configured': bool(self.ee_service_account_path),
            'available_collections': self.get_available_collections(),
            'total_collections': (
                len(self.satellite_collections) + 
                len(self.climate_collections) + 
                len(self.ancillary_collections)
            )
        }


class GCPEarthEngineManager:
    """Combined manager for GCP and Earth Engine services"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.gcp_config = GCPConfig()
        self.ee_config = EarthEngineConfig(self.gcp_config)
        
    async def initialize_all_services(self) -> Dict[str, Any]:
        """Initialize all GCP and Earth Engine services"""
        results = {
            'gcp_auth': False,
            'gcp_clients': {},
            'gcp_buckets': {},
            'bigquery_setup': False,
            'earth_engine_init': False,
            'collections_access': {},
            'overall_success': False
        }
        
        try:
            # Initialize GCP authentication
            results['gcp_auth'] = self.gcp_config.initialize_authentication()
            
            if results['gcp_auth']:
                # Initialize GCP clients
                results['gcp_clients'] = self.gcp_config.initialize_clients()
                
                # Create storage buckets
                results['gcp_buckets'] = self.gcp_config.create_buckets()
                
                # Setup BigQuery
                results['bigquery_setup'] = self.gcp_config.setup_bigquery_dataset()
            
            # Initialize Earth Engine
            results['earth_engine_init'] = self.ee_config.initialize_earth_engine()
            
            if results['earth_engine_init']:
                # Test collections access
                results['collections_access'] = self.ee_config.test_collections_access()
            
            # Check overall success
            results['overall_success'] = (
                results['gcp_auth'] and
                results['earth_engine_init'] and
                any(results['gcp_clients'].values()) and
                any(results['gcp_buckets'].values())
            )
            
            self.logger.info(f"Service initialization completed. Success: {results['overall_success']}")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize services: {str(e)}")
            results['error'] = str(e)
        
        return results
    
    def get_full_status(self) -> Dict[str, Any]:
        """Get complete status of all services"""
        return {
            'gcp_config': self.gcp_config.get_config_summary(),
            'earth_engine_config': self.ee_config.get_config_summary(),
            'service_health': {
                'storage_client_ready': bool(self.gcp_config.storage_client),
                'bigquery_client_ready': bool(self.gcp_config.bigquery_client),
                'functions_client_ready': bool(self.gcp_config.functions_client),
                'earth_engine_ready': self.ee_config.initialized
            }
        }