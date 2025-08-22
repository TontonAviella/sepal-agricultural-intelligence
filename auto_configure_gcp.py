#!/usr/bin/env python3
"""
Auto-configure GCP credentials using Google Cloud CLI
Automatically detects and uses your existing gcloud authentication and project settings
"""

import os
import subprocess
import json
from pathlib import Path

def run_command(command, capture_output=True):
    """Run a command and return the output"""
    try:
        result = subprocess.run(
            command.split(), 
            capture_output=capture_output, 
            text=True, 
            check=True
        )
        return result.stdout.strip() if capture_output else True
    except subprocess.CalledProcessError as e:
        return None

def get_gcloud_config():
    """Get current gcloud configuration"""
    print("🔍 Detecting Google Cloud CLI configuration...")
    
    # Get current project
    project_id = run_command("gcloud config get-value project")
    if not project_id:
        print("❌ No project configured in gcloud")
        return None
    
    # Get current account
    account = run_command("gcloud config get-value account")
    if not account:
        print("❌ No account configured in gcloud")
        return None
    
    # Get current region (fallback to us-central1)
    region = run_command("gcloud config get-value compute/region") or "us-central1"
    
    # Get zone if available
    zone = run_command("gcloud config get-value compute/zone") or f"{region}-a"
    
    print(f"✅ Project: {project_id}")
    print(f"✅ Account: {account}")
    print(f"✅ Region: {region}")
    print(f"✅ Zone: {zone}")
    
    return {
        "project_id": project_id,
        "account": account,
        "region": region,
        "zone": zone
    }

def check_earth_engine_auth():
    """Check if Earth Engine is authenticated"""
    print("\n🌍 Checking Earth Engine authentication...")
    
    # Try to initialize Earth Engine
    try:
        import ee
        ee.Initialize()
        print("✅ Earth Engine already authenticated")
        return True
    except Exception as e:
        print("⚠️  Earth Engine not authenticated")
        print("Please run: earthengine authenticate")
        return False

def create_env_file(config):
    """Create .env file with detected configuration"""
    print("\n📝 Creating .env configuration file...")
    
    env_content = f"""# SEPAL Agricultural Intelligence GCP Configuration
# Auto-generated from Google Cloud CLI configuration
# Generated on: {subprocess.run(['date'], capture_output=True, text=True).stdout.strip()}

# Google Cloud Project Configuration
GCP_PROJECT_ID={config['project_id']}
GCP_REGION={config['region']}
GCP_ZONE={config['zone']}
GOOGLE_CLOUD_PROJECT={config['project_id']}

# Authentication (using gcloud CLI credentials)
GOOGLE_APPLICATION_CREDENTIALS=""  # Using gcloud auth application-default
USE_GCLOUD_AUTH=true

# Storage Configuration
GCS_BUCKET_DATA={config['project_id']}-agricultural-data
GCS_BUCKET_RESULTS={config['project_id']}-analysis-results  
GCS_BUCKET_CACHE={config['project_id']}-cache

# BigQuery Configuration
BIGQUERY_DATASET=agricultural_intelligence
BIGQUERY_LOCATION=US

# Earth Engine Configuration
EE_PROJECT={config['project_id']}
EE_SERVICE_ACCOUNT=""  # Using user authentication

# API Configuration
EARTH_ENGINE_API_KEY=""  # Not needed with user auth
GOOGLE_MAPS_API_KEY=""   # Optional: Add if using Maps API

# Cloud Functions Configuration
FUNCTIONS_REGION={config['region']}

# Development/Debug Settings
DEBUG=false
LOG_LEVEL=INFO
ENABLE_CACHE=true

# Optional: Weather API Keys (for enhanced weather data)
NOAA_API_KEY=""      # Optional: NOAA Climate Data API
ECMWF_API_KEY=""     # Optional: ECMWF API  
OPENWEATHER_API_KEY=""  # Optional: OpenWeather API

# Performance Settings
MAX_WORKERS=4
TIMEOUT_SECONDS=300
RETRY_ATTEMPTS=3
"""
    
    # Write to .env file
    env_path = Path(".env")
    with open(env_path, "w") as f:
        f.write(env_content)
    
    print(f"✅ Configuration saved to: {env_path.absolute()}")
    return env_path

def verify_apis_enabled(project_id):
    """Check if required APIs are enabled"""
    print(f"\n🔧 Checking required APIs for project {project_id}...")
    
    required_apis = [
        "earthengine.googleapis.com",
        "storage-component.googleapis.com", 
        "bigquery.googleapis.com",
        "cloudfunctions.googleapis.com",
        "cloudbuild.googleapis.com"
    ]
    
    enabled_apis = []
    disabled_apis = []
    
    for api in required_apis:
        result = run_command(f"gcloud services list --enabled --filter=name:{api} --format=value(name)")
        if result and api in result:
            enabled_apis.append(api)
            print(f"✅ {api}")
        else:
            disabled_apis.append(api)
            print(f"❌ {api}")
    
    if disabled_apis:
        print(f"\n⚠️  {len(disabled_apis)} APIs need to be enabled:")
        for api in disabled_apis:
            print(f"   - {api}")
        
        enable = input("\nEnable required APIs? (Y/n): ").strip().lower()
        if enable != 'n':
            print("🔧 Enabling APIs...")
            for api in disabled_apis:
                print(f"   Enabling {api}...")
                result = run_command(f"gcloud services enable {api}", capture_output=False)
                if result:
                    print(f"   ✅ {api} enabled")
                else:
                    print(f"   ❌ Failed to enable {api}")
    
    print(f"\n✅ API Status: {len(enabled_apis)}/{len(required_apis)} enabled")

def setup_application_default_credentials():
    """Set up application default credentials"""
    print("\n🔐 Setting up Application Default Credentials...")
    
    # Check if ADC is already set up
    try:
        creds_path = os.path.expanduser("~/.config/gcloud/application_default_credentials.json")
        if os.path.exists(creds_path):
            print("✅ Application Default Credentials already configured")
            return True
    except:
        pass
    
    print("Setting up Application Default Credentials...")
    result = run_command("gcloud auth application-default login", capture_output=False)
    if result:
        print("✅ Application Default Credentials configured")
        return True
    else:
        print("❌ Failed to configure Application Default Credentials")
        return False

def main():
    """Main configuration function"""
    print("🚀 SEPAL Agricultural Intelligence - Auto GCP Configuration")
    print("=" * 60)
    
    # 1. Get gcloud configuration
    config = get_gcloud_config()
    if not config:
        print("\n❌ Please configure gcloud first:")
        print("   gcloud auth login")
        print("   gcloud config set project YOUR_PROJECT_ID")
        return False
    
    # 2. Set up Application Default Credentials
    if not setup_application_default_credentials():
        print("⚠️  Continuing without ADC - some features may require manual authentication")
    
    # 3. Check Earth Engine authentication
    earth_engine_ready = check_earth_engine_auth()
    if not earth_engine_ready:
        print("\n⚠️  Please authenticate Earth Engine:")
        print("   earthengine authenticate")
        print("   earthengine set_project", config['project_id'])
    
    # 4. Verify APIs
    verify_apis_enabled(config['project_id'])
    
    # 5. Create .env file
    env_path = create_env_file(config)
    
    # 6. Summary
    print("\n" + "=" * 60)
    print("🎉 Auto-configuration completed!")
    print("=" * 60)
    print(f"Project: {config['project_id']}")
    print(f"Region: {config['region']}")
    print(f"Config: {env_path.absolute()}")
    
    if earth_engine_ready:
        print("Earth Engine: ✅ Ready")
    else:
        print("Earth Engine: ⚠️  Needs authentication")
    
    print("\nNext steps:")
    if not earth_engine_ready:
        print("1. Authenticate Earth Engine:")
        print(f"   earthengine authenticate")
        print(f"   earthengine set_project {config['project_id']}")
    
    print("2. Test the configuration:")
    print("   python test_gcp_gee.py")
    
    print("3. Deploy Cloud Functions:")
    print("   ./deploy_cloud_functions.sh")
    
    return True

if __name__ == "__main__":
    try:
        success = main()
        exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n❌ Configuration cancelled by user")
        exit(1)
    except Exception as e:
        print(f"\n❌ Configuration failed: {e}")
        exit(1)