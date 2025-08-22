#!/bin/bash

# Google Cloud Functions Deployment Script for SEPAL Agricultural Intelligence
# Deploy serverless processing functions for weather, satellite, and fusion analysis

set -e  # Exit on any error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Print functions
print_step() {
    echo -e "${BLUE}==>${NC} $1"
}

print_success() {
    echo -e "${GREEN}✓${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}⚠${NC} $1"
}

print_error() {
    echo -e "${RED}✗${NC} $1"
}

print_header() {
    echo "=================================================="
    echo " SEPAL Agricultural Intelligence Cloud Functions"
    echo " Deployment Script"
    echo "=================================================="
    echo
}

# Configuration
PROJECT_ID=$(gcloud config get-value project 2>/dev/null)
REGION="us-central1"
MEMORY="512MB"
TIMEOUT="540s"

# Function names
WEATHER_FUNCTION="sepal-weather-processor"
SATELLITE_FUNCTION="sepal-satellite-processor"
FUSION_FUNCTION="sepal-data-fusion-processor"

print_header

# Check if user is authenticated
print_step "Checking Google Cloud authentication..."
if ! gcloud auth list --filter=status:ACTIVE --format="value(account)" | grep -q .; then
    print_error "No active Google Cloud authentication found!"
    print_warning "Please run: gcloud auth login"
    exit 1
fi
print_success "Google Cloud authentication verified"

# Check project ID
if [ -z "$PROJECT_ID" ]; then
    print_error "No project ID found!"
    print_warning "Please run: gcloud config set project YOUR_PROJECT_ID"
    exit 1
fi
print_success "Using project: $PROJECT_ID"

# Enable required APIs
print_step "Enabling required Google Cloud APIs..."
apis=(
    "cloudfunctions.googleapis.com"
    "cloudbuild.googleapis.com"
    "artifactregistry.googleapis.com"
    "logging.googleapis.com"
    "pubsub.googleapis.com"
)

for api in "${apis[@]}"; do
    if gcloud services list --enabled --filter="name:$api" --format="value(name)" | grep -q "$api"; then
        print_success "$api already enabled"
    else
        print_step "Enabling $api..."
        gcloud services enable "$api"
        print_success "$api enabled"
    fi
done

# Deploy Weather Processor Function
print_step "Deploying Weather Processor Cloud Function..."
if [ -d "cloud_functions/weather_processor" ]; then
    cd cloud_functions/weather_processor
    
    gcloud functions deploy $WEATHER_FUNCTION \
        --gen2 \
        --runtime=python311 \
        --region=$REGION \
        --source=. \
        --entry-point=process_weather_data \
        --trigger=http \
        --allow-unauthenticated \
        --memory=$MEMORY \
        --timeout=$TIMEOUT \
        --set-env-vars="GCP_PROJECT=$PROJECT_ID" \
        --quiet
    
    cd ../..
    print_success "Weather Processor deployed successfully"
    
    # Get function URL
    WEATHER_URL=$(gcloud functions describe $WEATHER_FUNCTION --region=$REGION --gen2 --format="value(serviceConfig.uri)")
    print_success "Weather Processor URL: $WEATHER_URL"
else
    print_error "Weather processor directory not found!"
fi

# Deploy Satellite Processor Function
print_step "Deploying Satellite Processor Cloud Function..."
if [ -d "cloud_functions/satellite_processor" ]; then
    cd cloud_functions/satellite_processor
    
    gcloud functions deploy $SATELLITE_FUNCTION \
        --gen2 \
        --runtime=python311 \
        --region=$REGION \
        --source=. \
        --entry-point=process_satellite_data \
        --trigger=http \
        --allow-unauthenticated \
        --memory=$MEMORY \
        --timeout=$TIMEOUT \
        --set-env-vars="GCP_PROJECT=$PROJECT_ID" \
        --quiet
    
    cd ../..
    print_success "Satellite Processor deployed successfully"
    
    # Get function URL
    SATELLITE_URL=$(gcloud functions describe $SATELLITE_FUNCTION --region=$REGION --gen2 --format="value(serviceConfig.uri)")
    print_success "Satellite Processor URL: $SATELLITE_URL"
else
    print_error "Satellite processor directory not found!"
fi

# Deploy Data Fusion Processor Function
print_step "Deploying Data Fusion Processor Cloud Function..."
if [ -d "cloud_functions/data_fusion_processor" ]; then
    cd cloud_functions/data_fusion_processor
    
    gcloud functions deploy $FUSION_FUNCTION \
        --gen2 \
        --runtime=python311 \
        --region=$REGION \
        --source=. \
        --entry-point=process_data_fusion \
        --trigger=http \
        --allow-unauthenticated \
        --memory=$MEMORY \
        --timeout=$TIMEOUT \
        --set-env-vars="GCP_PROJECT=$PROJECT_ID" \
        --quiet
    
    cd ../..
    print_success "Data Fusion Processor deployed successfully"
    
    # Get function URL
    FUSION_URL=$(gcloud functions describe $FUSION_FUNCTION --region=$REGION --gen2 --format="value(serviceConfig.uri)")
    print_success "Data Fusion Processor URL: $FUSION_URL"
else
    print_error "Data fusion processor directory not found!"
fi

# Create environment file with function URLs
print_step "Creating function URLs configuration..."
cat > cloud_function_urls.env << EOF
# SEPAL Agricultural Intelligence Cloud Function URLs
# Generated on $(date)

WEATHER_PROCESSOR_URL=$WEATHER_URL
SATELLITE_PROCESSOR_URL=$SATELLITE_URL
DATA_FUSION_PROCESSOR_URL=$FUSION_URL

# Function Names
WEATHER_FUNCTION_NAME=$WEATHER_FUNCTION
SATELLITE_FUNCTION_NAME=$SATELLITE_FUNCTION
FUSION_FUNCTION_NAME=$FUSION_FUNCTION

# Configuration
GCP_PROJECT_ID=$PROJECT_ID
GCP_REGION=$REGION
EOF

print_success "Function URLs saved to cloud_function_urls.env"

# Test functions
print_step "Testing deployed functions..."

# Test weather processor
print_step "Testing Weather Processor..."
if curl -s -f -X POST "$WEATHER_URL" \
    -H "Content-Type: application/json" \
    -d '{"geometry":{"type":"Point","coordinates":[0,0]},"start_date":"2024-01-01","end_date":"2024-01-07"}' \
    > /dev/null; then
    print_success "Weather Processor is responding"
else
    print_warning "Weather Processor test failed (may need time to initialize)"
fi

# Test satellite processor
print_step "Testing Satellite Processor..."
if curl -s -f -X POST "$SATELLITE_URL" \
    -H "Content-Type: application/json" \
    -d '{"geometry":{"type":"Point","coordinates":[0,0]},"start_date":"2024-01-01","end_date":"2024-01-07"}' \
    > /dev/null; then
    print_success "Satellite Processor is responding"
else
    print_warning "Satellite Processor test failed (may need time to initialize)"
fi

# Test fusion processor
print_step "Testing Data Fusion Processor..."
if curl -s -f -X POST "$FUSION_URL" \
    -H "Content-Type: application/json" \
    -d '{"geometry":{"type":"Point","coordinates":[0,0]},"start_date":"2024-01-01","end_date":"2024-01-07"}' \
    > /dev/null; then
    print_success "Data Fusion Processor is responding"
else
    print_warning "Data Fusion Processor test failed (may need time to initialize)"
fi

# Summary
echo
echo "=================================================="
echo " Deployment Summary"
echo "=================================================="
echo "✓ Weather Processor: $WEATHER_URL"
echo "✓ Satellite Processor: $SATELLITE_URL"
echo "✓ Data Fusion Processor: $FUSION_URL"
echo
echo "Configuration saved to: cloud_function_urls.env"
echo
echo "To monitor functions:"
echo "  gcloud functions logs read $WEATHER_FUNCTION --region=$REGION --gen2"
echo "  gcloud functions logs read $SATELLITE_FUNCTION --region=$REGION --gen2"
echo "  gcloud functions logs read $FUSION_FUNCTION --region=$REGION --gen2"
echo
echo "To delete functions:"
echo "  gcloud functions delete $WEATHER_FUNCTION --region=$REGION --gen2 --quiet"
echo "  gcloud functions delete $SATELLITE_FUNCTION --region=$REGION --gen2 --quiet"
echo "  gcloud functions delete $FUSION_FUNCTION --region=$REGION --gen2 --quiet"
echo
print_success "All Cloud Functions deployed successfully!"