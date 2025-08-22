#!/bin/bash

# Google Cloud Platform and Earth Engine Setup Script
# This script sets up GCP and GEE authentication using CLI tools

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}[✓]${NC} $1"
}

print_error() {
    echo -e "${RED}[✗]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[!]${NC} $1"
}

print_info() {
    echo -e "${BLUE}[i]${NC} $1"
}

# Check if running on macOS or Linux
if [[ "$OSTYPE" == "darwin"* ]]; then
    OS="macos"
else
    OS="linux"
fi

echo "=========================================="
echo "Google Cloud Platform & Earth Engine Setup"
echo "=========================================="
echo ""

# Step 1: Check for Google Cloud CLI
print_info "Checking for Google Cloud CLI..."
if ! command -v gcloud &> /dev/null; then
    print_error "Google Cloud CLI not found!"
    echo ""
    echo "Please install Google Cloud CLI first:"
    if [[ "$OS" == "macos" ]]; then
        echo "  brew install google-cloud-sdk"
    else
        echo "  curl https://sdk.cloud.google.com | bash"
    fi
    echo ""
    exit 1
else
    print_status "Google Cloud CLI found: $(gcloud version | head -n 1)"
fi

# Step 2: Check for Earth Engine CLI
print_info "Checking for Earth Engine CLI..."
if ! command -v earthengine &> /dev/null; then
    print_warning "Earth Engine CLI not found. Installing..."
    pip install earthengine-api
    if [ $? -eq 0 ]; then
        print_status "Earth Engine CLI installed successfully"
    else
        print_error "Failed to install Earth Engine CLI"
        exit 1
    fi
else
    print_status "Earth Engine CLI found"
fi

# Step 3: Check gcloud authentication
print_info "Checking Google Cloud authentication..."
ACCOUNT=$(gcloud auth list --filter=status:ACTIVE --format="value(account)" 2>/dev/null)
if [ -z "$ACCOUNT" ]; then
    print_warning "No active Google Cloud account found"
    echo ""
    echo "Please authenticate with Google Cloud:"
    gcloud auth login
    
    # Also do application default credentials
    echo ""
    echo "Setting up Application Default Credentials..."
    gcloud auth application-default login
else
    print_status "Authenticated as: $ACCOUNT"
    
    # Check for application default credentials
    if [ ! -f "$HOME/.config/gcloud/application_default_credentials.json" ]; then
        print_warning "Application Default Credentials not found"
        echo "Setting up Application Default Credentials..."
        gcloud auth application-default login
    else
        print_status "Application Default Credentials found"
    fi
fi

# Step 4: Get or set project ID
print_info "Checking Google Cloud project..."
CURRENT_PROJECT=$(gcloud config get-value project 2>/dev/null)
if [ -z "$CURRENT_PROJECT" ]; then
    print_warning "No project set"
    echo ""
    echo "Available projects:"
    gcloud projects list --format="table(projectId,name,projectNumber)"
    echo ""
    read -p "Enter your project ID: " PROJECT_ID
    gcloud config set project "$PROJECT_ID"
    CURRENT_PROJECT="$PROJECT_ID"
else
    print_status "Current project: $CURRENT_PROJECT"
    read -p "Use this project? (Y/n): " USE_CURRENT
    if [[ "$USE_CURRENT" =~ ^[Nn]$ ]]; then
        echo "Available projects:"
        gcloud projects list --format="table(projectId,name,projectNumber)"
        echo ""
        read -p "Enter your project ID: " PROJECT_ID
        gcloud config set project "$PROJECT_ID"
        CURRENT_PROJECT="$PROJECT_ID"
    fi
fi

# Step 5: Enable required APIs
print_info "Enabling required Google Cloud APIs..."
APIS=(
    "earthengine.googleapis.com"
    "storage-component.googleapis.com"
    "bigquery.googleapis.com"
    "cloudfunctions.googleapis.com"
    "compute.googleapis.com"
)

for API in "${APIS[@]}"; do
    echo -n "  Enabling $API... "
    if gcloud services enable "$API" --project="$CURRENT_PROJECT" 2>/dev/null; then
        echo "✓"
    else
        echo "✗ (may already be enabled)"
    fi
done
print_status "APIs enabled"

# Step 6: Create service account (optional)
print_info "Service Account Setup"
read -p "Create a service account for the application? (y/N): " CREATE_SA
if [[ "$CREATE_SA" =~ ^[Yy]$ ]]; then
    SA_NAME="sepal-agricultural-ai"
    SA_EMAIL="${SA_NAME}@${CURRENT_PROJECT}.iam.gserviceaccount.com"
    
    # Check if service account already exists
    if gcloud iam service-accounts describe "$SA_EMAIL" --project="$CURRENT_PROJECT" &>/dev/null; then
        print_warning "Service account already exists: $SA_EMAIL"
    else
        print_info "Creating service account..."
        gcloud iam service-accounts create "$SA_NAME" \
            --display-name="SEPAL Agricultural Intelligence" \
            --project="$CURRENT_PROJECT"
        print_status "Service account created: $SA_EMAIL"
    fi
    
    # Grant necessary roles
    print_info "Granting roles to service account..."
    ROLES=(
        "roles/earthengine.viewer"
        "roles/storage.objectAdmin"
        "roles/bigquery.dataEditor"
        "roles/bigquery.jobUser"
    )
    
    for ROLE in "${ROLES[@]}"; do
        echo -n "  Granting $ROLE... "
        gcloud projects add-iam-policy-binding "$CURRENT_PROJECT" \
            --member="serviceAccount:$SA_EMAIL" \
            --role="$ROLE" \
            --quiet &>/dev/null
        echo "✓"
    done
    
    # Create and download key
    KEY_FILE="./service-account-key.json"
    if [ -f "$KEY_FILE" ]; then
        print_warning "Service account key already exists at $KEY_FILE"
    else
        print_info "Creating service account key..."
        gcloud iam service-accounts keys create "$KEY_FILE" \
            --iam-account="$SA_EMAIL" \
            --project="$CURRENT_PROJECT"
        print_status "Service account key saved to: $KEY_FILE"
    fi
fi

# Step 7: Authenticate Earth Engine
print_info "Checking Earth Engine authentication..."
if earthengine authenticate --quiet --check 2>/dev/null; then
    print_status "Earth Engine already authenticated"
else
    print_warning "Earth Engine not authenticated"
    echo ""
    echo "Authenticating Earth Engine..."
    earthengine authenticate
fi

# Step 8: Link Earth Engine to Cloud Project
print_info "Linking Earth Engine to Cloud Project..."
earthengine set_project "$CURRENT_PROJECT" 2>/dev/null || true
print_status "Earth Engine linked to project: $CURRENT_PROJECT"

# Step 9: Create storage buckets
print_info "Setting up Cloud Storage buckets..."
BUCKETS=(
    "${CURRENT_PROJECT}-agricultural-data"
    "${CURRENT_PROJECT}-analysis-results"
    "${CURRENT_PROJECT}-cache"
)

for BUCKET in "${BUCKETS[@]}"; do
    echo -n "  Checking bucket gs://$BUCKET... "
    if gsutil ls -b "gs://$BUCKET" &>/dev/null; then
        echo "exists ✓"
    else
        echo -n "creating... "
        if gsutil mb -p "$CURRENT_PROJECT" -l "us-central1" "gs://$BUCKET" 2>/dev/null; then
            echo "✓"
        else
            echo "✗"
        fi
    fi
done

# Step 10: Create BigQuery dataset
print_info "Setting up BigQuery dataset..."
DATASET="agricultural_intelligence"
echo -n "  Checking dataset $DATASET... "
if bq show --project_id="$CURRENT_PROJECT" "$DATASET" &>/dev/null; then
    echo "exists ✓"
else
    echo -n "creating... "
    if bq mk --project_id="$CURRENT_PROJECT" --location=US "$DATASET" 2>/dev/null; then
        echo "✓"
    else
        echo "✗"
    fi
fi

# Step 11: Create .env file
print_info "Creating environment configuration..."
ENV_FILE=".env"
cat > "$ENV_FILE" << EOF
# Google Cloud Platform Configuration
GCP_PROJECT_ID=$CURRENT_PROJECT
GCP_REGION=us-central1
GCP_ZONE=us-central1-a

# Earth Engine Configuration
EE_PROJECT=$CURRENT_PROJECT

# Storage Configuration
GCP_STORAGE_BUCKET=${CURRENT_PROJECT}-agricultural-data
GCP_RESULTS_BUCKET=${CURRENT_PROJECT}-analysis-results
GCP_CACHE_BUCKET=${CURRENT_PROJECT}-cache

# BigQuery Configuration
BIGQUERY_DATASET=agricultural_intelligence
WEATHER_TABLE=weather_data
SATELLITE_TABLE=satellite_data
YIELD_TABLE=yield_predictions
CARBON_TABLE=carbon_analysis

# Service Account (if created)
EOF

if [ -f "./service-account-key.json" ]; then
    echo "GOOGLE_APPLICATION_CREDENTIALS=./service-account-key.json" >> "$ENV_FILE"
    echo "GCP_SERVICE_ACCOUNT_EMAIL=$SA_EMAIL" >> "$ENV_FILE"
    echo "EE_SERVICE_ACCOUNT_KEY=./service-account-key.json" >> "$ENV_FILE"
fi

print_status "Environment configuration saved to .env"

# Step 12: Test Earth Engine connection
print_info "Testing Earth Engine connection..."
python3 << EOF
import ee
try:
    ee.Initialize(project='$CURRENT_PROJECT')
    image = ee.Image('LANDSAT/LC08/C02/T1_L2/LC08_044034_20140318')
    info = image.getInfo()
    print("✓ Earth Engine connection successful!")
except Exception as e:
    print(f"✗ Earth Engine connection failed: {e}")
EOF

echo ""
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
print_status "Google Cloud Project: $CURRENT_PROJECT"
print_status "Configuration saved to: .env"
if [ -f "./service-account-key.json" ]; then
    print_status "Service account key: ./service-account-key.json"
fi
echo ""
echo "Next steps:"
echo "1. Review the .env file and adjust settings if needed"
echo "2. Run the Python test script: python test_gcp_gee.py"
echo "3. Start using the CrewAI agricultural intelligence system!"
echo ""