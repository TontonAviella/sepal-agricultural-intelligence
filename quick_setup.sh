#!/bin/bash

# Quick Setup Script - Uses your existing Google Cloud CLI configuration
# No manual credential entry required!

set -e

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo "🚀 SEPAL Agricultural Intelligence - Quick Setup"
echo "Using your existing Google Cloud CLI configuration"
echo "=================================================="

# Check if gcloud is installed and authenticated
if ! command -v gcloud &> /dev/null; then
    echo -e "${RED}❌ Google Cloud CLI not found!${NC}"
    echo "Please install: https://cloud.google.com/sdk/docs/install"
    exit 1
fi

# Get current project from gcloud
PROJECT_ID=$(gcloud config get-value project 2>/dev/null)
ACCOUNT=$(gcloud config get-value account 2>/dev/null)
REGION=$(gcloud config get-value compute/region 2>/dev/null || echo "us-central1")

if [ -z "$PROJECT_ID" ]; then
    echo -e "${RED}❌ No project configured in gcloud${NC}"
    echo "Please run: gcloud config set project YOUR_PROJECT_ID"
    exit 1
fi

if [ -z "$ACCOUNT" ]; then
    echo -e "${RED}❌ Not authenticated with gcloud${NC}"
    echo "Please run: gcloud auth login"
    exit 1
fi

echo -e "${GREEN}✅ Project:${NC} $PROJECT_ID"
echo -e "${GREEN}✅ Account:${NC} $ACCOUNT"
echo -e "${GREEN}✅ Region:${NC} $REGION"

# Run the Python auto-configuration
echo -e "\n${BLUE}🔧 Auto-configuring with detected settings...${NC}"
python3 auto_configure_gcp.py

echo -e "\n${GREEN}🎉 Setup complete!${NC}"
echo -e "\n${YELLOW}Next steps:${NC}"
echo "1. Test the setup: python test_gcp_gee.py"
echo "2. Deploy functions: ./deploy_cloud_functions.sh"
echo "3. Start using the agricultural intelligence system!"