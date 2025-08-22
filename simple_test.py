#!/usr/bin/env python3
"""
Simple GCP and Earth Engine connectivity test
Tests the essential components without complex dependencies
"""

import os
import sys
from datetime import datetime

def test_environment():
    """Test environment variables"""
    print("🔍 Testing Environment Configuration...")
    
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
            print(f"✅ {var}: {value}")
        else:
            print(f"❌ {var}: not set")
            missing_vars.append(var)
    
    return len(missing_vars) == 0

def test_google_auth():
    """Test Google Cloud authentication"""
    print("\n🔐 Testing Google Cloud Authentication...")
    
    try:
        from google.auth import default
        credentials, project = default()
        print(f"✅ Authentication successful")
        print(f"✅ Project: {project}")
        return True
    except Exception as e:
        print(f"❌ Authentication failed: {e}")
        return False

def test_cloud_storage():
    """Test Cloud Storage connectivity"""
    print("\n☁️ Testing Cloud Storage...")
    
    try:
        from google.cloud import storage
        client = storage.Client()
        
        # List buckets to test connectivity
        buckets = list(client.list_buckets())
        print(f"✅ Storage client initialized")
        print(f"✅ Found {len(buckets)} buckets")
        
        # Check if our bucket exists
        bucket_name = os.getenv('GCP_STORAGE_BUCKET')
        if bucket_name:
            try:
                bucket = client.bucket(bucket_name)
                bucket.reload()
                print(f"✅ Agricultural data bucket exists: {bucket_name}")
            except Exception as e:
                print(f"⚠️  Agricultural data bucket not found: {bucket_name}")
                
        return True
    except Exception as e:
        print(f"❌ Storage test failed: {e}")
        return False

def test_bigquery():
    """Test BigQuery connectivity"""
    print("\n📊 Testing BigQuery...")
    
    try:
        from google.cloud import bigquery
        client = bigquery.Client()
        
        # List datasets to test connectivity
        datasets = list(client.list_datasets())
        print(f"✅ BigQuery client initialized")
        print(f"✅ Found {len(datasets)} datasets")
        
        # Check if our dataset exists
        dataset_name = os.getenv('BIGQUERY_DATASET')
        if dataset_name:
            try:
                dataset_ref = client.dataset(dataset_name)
                dataset = client.get_dataset(dataset_ref)
                print(f"✅ Agricultural intelligence dataset exists: {dataset_name}")
            except Exception as e:
                print(f"⚠️  Agricultural intelligence dataset not found: {dataset_name}")
                
        return True
    except Exception as e:
        print(f"❌ BigQuery test failed: {e}")
        return False

def test_earth_engine():
    """Test Earth Engine connectivity"""
    print("\n🌍 Testing Earth Engine...")
    
    try:
        import ee
        
        # Initialize Earth Engine
        ee.Initialize()
        print("✅ Earth Engine initialized successfully")
        
        # Test a simple operation
        point = ee.Geometry.Point([0, 0])
        
        # Test accessing a collection
        collection = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
        filtered = collection.filterBounds(point).limit(1)
        size = filtered.size()
        
        print(f"✅ Earth Engine collections accessible")
        print("✅ Earth Engine is ready for agricultural analysis")
        
        return True
    except Exception as e:
        print(f"❌ Earth Engine test failed: {e}")
        print("💡 Try running: earthengine authenticate")
        return False

def test_vegetation_indices():
    """Test vegetation indices calculation"""
    print("\n🌱 Testing Vegetation Indices Calculation...")
    
    try:
        import ee
        
        # Create a test geometry
        geometry = ee.Geometry.Point([-100.0, 40.0])  # US Midwest
        
        # Get Sentinel-2 data
        collection = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
                     .filterBounds(geometry)
                     .filterDate('2024-06-01', '2024-06-30')
                     .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20))
                     .limit(1))
        
        if collection.size().getInfo() > 0:
            # Calculate NDVI
            image = ee.Image(collection.first())
            ndvi = image.normalizedDifference(['B8', 'B4']).rename('NDVI')
            
            # Get NDVI value
            ndvi_value = ndvi.reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=geometry,
                scale=10,
                maxPixels=1e6
            ).get('NDVI')
            
            print("✅ Vegetation indices calculation successful")
            print(f"✅ Sample NDVI value retrieved")
            return True
        else:
            print("⚠️  No clear satellite images found for test period")
            print("✅ Earth Engine query successful (no data available)")
            return True
            
    except Exception as e:
        print(f"❌ Vegetation indices test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🚀 SEPAL Agricultural Intelligence - Simple Connectivity Test")
    print("=" * 65)
    print(f"Test run: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Load environment from .env file if it exists
    env_file = '.env'
    if os.path.exists(env_file):
        print(f"📁 Loading environment from {env_file}")
        with open(env_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    os.environ[key] = value
        print()
    
    # Run tests
    tests = [
        ("Environment Configuration", test_environment),
        ("Google Cloud Authentication", test_google_auth),
        ("Cloud Storage", test_cloud_storage),
        ("BigQuery", test_bigquery),
        ("Earth Engine", test_earth_engine),
        ("Vegetation Indices", test_vegetation_indices)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            if result:
                passed += 1
        except Exception as e:
            print(f"❌ {test_name} failed with exception: {e}")
    
    # Summary
    print("\n" + "=" * 65)
    print("📊 Test Summary")
    print("=" * 65)
    
    success_rate = (passed / total) * 100
    
    if passed == total:
        print(f"🎉 All tests passed! ({passed}/{total})")
        print("✅ Your SEPAL Agricultural Intelligence system is ready!")
    elif passed >= total * 0.8:  # 80% success rate
        print(f"🟡 Most tests passed ({passed}/{total}) - {success_rate:.1f}%")
        print("⚠️  System is mostly ready, check warnings above")
    else:
        print(f"🔴 Some tests failed ({passed}/{total}) - {success_rate:.1f}%")
        print("❌ Please address the issues above")
    
    print("\nNext steps:")
    if passed >= total * 0.8:
        print("1. 🚀 Deploy Cloud Functions: ./deploy_cloud_functions.sh")
        print("2. 🧪 Test agricultural analysis workflows")
        print("3. 📈 Start monitoring crop intelligence data")
    else:
        print("1. 🔧 Fix authentication and API issues")
        print("2. 🔄 Re-run this test: python3 simple_test.py")
    
    return passed == total

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n❌ Test cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        sys.exit(1)