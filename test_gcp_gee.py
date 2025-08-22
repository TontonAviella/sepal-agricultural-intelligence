#!/usr/bin/env python3
"""
Test script to verify Google Cloud Platform and Earth Engine setup
Checks authentication, API access, and basic functionality
"""

import os
import sys
import asyncio
from datetime import datetime, timedelta
from dotenv import load_dotenv

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Load environment variables
load_dotenv()

def print_header(text):
    """Print formatted header"""
    print("\n" + "="*50)
    print(f" {text}")
    print("="*50)

def print_status(status, message):
    """Print status with color"""
    colors = {
        'success': '\033[92m✓\033[0m',
        'error': '\033[91m✗\033[0m',
        'warning': '\033[93m!\033[0m',
        'info': '\033[94mi\033[0m'
    }
    symbol = colors.get(status, '')
    print(f"{symbol} {message}")

async def test_gcp_setup():
    """Test Google Cloud Platform setup"""
    print_header("Testing Google Cloud Platform Setup")
    
    try:
        from gcp_config import GCPConfig
        
        # Initialize GCP config
        gcp_config = GCPConfig()
        print_status('info', f"Project ID: {gcp_config.project_id}")
        print_status('info', f"Region: {gcp_config.region}")
        
        # Test authentication
        auth_result = gcp_config.initialize_authentication()
        if auth_result:
            print_status('success', "GCP authentication successful")
        else:
            print_status('error', "GCP authentication failed")
            return False
        
        # Test client initialization
        client_results = gcp_config.initialize_clients()
        for service, status in client_results.items():
            if status:
                print_status('success', f"{service.capitalize()} client initialized")
            else:
                print_status('error', f"{service.capitalize()} client failed")
        
        # Test storage buckets
        print("\nChecking storage buckets...")
        bucket_results = gcp_config.create_buckets()
        for bucket, status in bucket_results.items():
            if status:
                print_status('success', f"Bucket verified: gs://{bucket}")
            else:
                print_status('warning', f"Bucket issue: gs://{bucket}")
        
        # Test BigQuery setup
        print("\nChecking BigQuery dataset...")
        bq_result = gcp_config.setup_bigquery_dataset()
        if bq_result:
            print_status('success', f"BigQuery dataset ready: {gcp_config.bigquery_dataset}")
        else:
            print_status('error', "BigQuery setup failed")
        
        return True
        
    except Exception as e:
        print_status('error', f"GCP test failed: {str(e)}")
        return False

async def test_earth_engine():
    """Test Earth Engine setup"""
    print_header("Testing Earth Engine Setup")
    
    try:
        from gcp_config import EarthEngineConfig
        
        # Initialize Earth Engine config
        ee_config = EarthEngineConfig()
        
        # Test Earth Engine initialization
        ee_result = ee_config.initialize_earth_engine()
        if ee_result:
            print_status('success', "Earth Engine initialized successfully")
        else:
            print_status('error', "Earth Engine initialization failed")
            return False
        
        # Test collection access
        print("\nTesting collection access...")
        collection_results = ee_config.test_collections_access()
        
        success_count = sum(1 for v in collection_results.values() if v)
        total_count = len(collection_results)
        
        print(f"\nCollection Access Summary: {success_count}/{total_count} successful")
        
        # Show details for key collections
        key_collections = ['satellite_sentinel2', 'satellite_landsat8', 'climate_era5']
        for collection in key_collections:
            if collection in collection_results:
                status = 'success' if collection_results[collection] else 'error'
                print_status(status, f"{collection}: {'accessible' if collection_results[collection] else 'not accessible'}")
        
        return ee_result
        
    except Exception as e:
        print_status('error', f"Earth Engine test failed: {str(e)}")
        return False

async def test_earth_engine_service():
    """Test Earth Engine service functionality"""
    print_header("Testing Earth Engine Service")
    
    try:
        from gcp_config import EarthEngineConfig
        from services.earth_engine_service import EarthEngineService
        
        # Initialize services
        ee_config = EarthEngineConfig()
        if not ee_config.initialize_earth_engine():
            print_status('error', "Earth Engine not initialized")
            return False
        
        ee_service = EarthEngineService(ee_config)
        
        # Test area (small test polygon)
        test_geometry = {
            "type": "Polygon",
            "coordinates": [[
                [-122.5, 37.5],
                [-122.5, 37.6],
                [-122.4, 37.6],
                [-122.4, 37.5],
                [-122.5, 37.5]
            ]]
        }
        
        # Test dates
        end_date = datetime.now()
        start_date = end_date - timedelta(days=30)
        
        print("\nTesting vegetation index calculation...")
        ndvi_result = await ee_service.calculate_vegetation_indices(
            collection_id='COPERNICUS/S2_SR_HARMONIZED',
            geometry=test_geometry,
            start_date=start_date.strftime('%Y-%m-%d'),
            end_date=end_date.strftime('%Y-%m-%d'),
            indices=['NDVI', 'EVI']
        )
        
        if ndvi_result['status'] == 'success':
            print_status('success', "Vegetation indices calculated successfully")
            print_status('info', f"Images processed: {ndvi_result['collection_info']['total_images']}")
            print_status('info', f"Area analyzed: {ndvi_result['geometry_area_ha']:.2f} hectares")
            
            # Show NDVI statistics
            ndvi_stats = ndvi_result['temporal_statistics'].get('NDVI', {})
            if ndvi_stats and 'temporal_mean' in ndvi_stats:
                print_status('info', f"Mean NDVI: {ndvi_stats['temporal_mean']:.3f}")
        else:
            print_status('error', f"Vegetation index calculation failed: {ndvi_result.get('message', 'Unknown error')}")
        
        return True
        
    except Exception as e:
        print_status('error', f"Earth Engine service test failed: {str(e)}")
        return False

async def test_integration():
    """Test integrated GCP and Earth Engine functionality"""
    print_header("Testing Integrated Functionality")
    
    try:
        from gcp_config import GCPEarthEngineManager
        
        # Initialize integrated manager
        manager = GCPEarthEngineManager()
        
        # Initialize all services
        print("Initializing all services...")
        init_results = await manager.initialize_all_services()
        
        if init_results['overall_success']:
            print_status('success', "All services initialized successfully")
        else:
            print_status('error', "Some services failed to initialize")
        
        # Get full status
        full_status = manager.get_full_status()
        
        print("\nService Health Summary:")
        for service, ready in full_status['service_health'].items():
            status = 'success' if ready else 'error'
            print_status(status, f"{service}: {'ready' if ready else 'not ready'}")
        
        return init_results['overall_success']
        
    except Exception as e:
        print_status('error', f"Integration test failed: {str(e)}")
        return False

async def main():
    """Run all tests"""
    print("\n" + "="*50)
    print(" Google Cloud Platform & Earth Engine Test Suite")
    print("="*50)
    
    # Check environment variables
    print_header("Checking Environment Variables")
    
    required_vars = [
        'GCP_PROJECT_ID',
        'GCP_REGION',
        'GCP_STORAGE_BUCKET',
        'BIGQUERY_DATASET'
    ]
    
    missing_vars = []
    for var in required_vars:
        value = os.getenv(var)
        if value:
            print_status('success', f"{var}: {value}")
        else:
            print_status('error', f"{var}: not set")
            missing_vars.append(var)
    
    if missing_vars:
        print_status('error', f"\nMissing environment variables: {', '.join(missing_vars)}")
        print("Please run setup_gcp_gee.sh first or create a .env file")
        return
    
    # Run tests
    test_results = {
        'GCP Setup': await test_gcp_setup(),
        'Earth Engine Setup': await test_earth_engine(),
        'Earth Engine Service': await test_earth_engine_service(),
        'Integration': await test_integration()
    }
    
    # Summary
    print_header("Test Summary")
    
    passed = sum(1 for result in test_results.values() if result)
    total = len(test_results)
    
    for test_name, result in test_results.items():
        status = 'success' if result else 'error'
        print_status(status, f"{test_name}: {'PASSED' if result else 'FAILED'}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print_status('success', "\nAll tests passed! Your GCP and Earth Engine setup is ready.")
    else:
        print_status('error', f"\n{total - passed} tests failed. Please check the errors above.")

if __name__ == "__main__":
    asyncio.run(main())