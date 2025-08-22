# Google Cloud Platform & Earth Engine Setup Guide

This guide will help you set up Google Cloud Platform (GCP) and Google Earth Engine (GEE) integration for the SEPAL CrewAI multi-agent agricultural intelligence system.

## Prerequisites

1. **Google Cloud Account**: You need a Google Cloud account with billing enabled
2. **Project ID**: Have your Google Cloud project ID ready
3. **Command Line Access**: Terminal or command prompt access

## Quick Setup (Recommended)

Since you have confirmed your Google Cloud account and project ID, use our automated setup script:

### Step 1: Run the Setup Script

```bash
cd /Users/macbook/ntabukiraniro/sepal/modules/crew-ai-agents
./setup_gcp_gee.sh
```

The script will:
- ✅ Check for Google Cloud CLI (install if needed)
- ✅ Check for Earth Engine CLI (install if needed)
- ✅ Authenticate with your Google Cloud account
- ✅ Set up your project
- ✅ Enable required APIs
- ✅ Create service account (optional)
- ✅ Authenticate Earth Engine
- ✅ Create storage buckets
- ✅ Set up BigQuery dataset
- ✅ Create environment configuration (.env file)
- ✅ Test the connection

### Step 2: Test the Setup

```bash
python test_gcp_gee.py
```

This will verify that everything is working correctly.

## Manual Setup (Alternative)

If you prefer to set things up manually or the script doesn't work:

### 1. Install Google Cloud CLI

**macOS:**
```bash
brew install google-cloud-sdk
```

**Linux:**
```bash
curl https://sdk.cloud.google.com | bash
exec -l $SHELL
```

### 2. Install Earth Engine CLI

```bash
pip install earthengine-api
```

### 3. Authenticate

```bash
# Authenticate with Google Cloud
gcloud auth login
gcloud auth application-default login

# Set your project
gcloud config set project YOUR_PROJECT_ID

# Authenticate Earth Engine
earthengine authenticate
earthengine set_project YOUR_PROJECT_ID
```

### 4. Enable APIs

```bash
gcloud services enable earthengine.googleapis.com
gcloud services enable storage-component.googleapis.com
gcloud services enable bigquery.googleapis.com
gcloud services enable cloudfunctions.googleapis.com
```

### 5. Create Storage Buckets

```bash
gsutil mb -p YOUR_PROJECT_ID -l us-central1 gs://YOUR_PROJECT_ID-agricultural-data
gsutil mb -p YOUR_PROJECT_ID -l us-central1 gs://YOUR_PROJECT_ID-analysis-results
gsutil mb -p YOUR_PROJECT_ID -l us-central1 gs://YOUR_PROJECT_ID-cache
```

### 6. Create BigQuery Dataset

```bash
bq mk --project_id=YOUR_PROJECT_ID --location=US agricultural_intelligence
```

### 7. Create Environment File

Copy `env_example` to `.env` and update with your project details:

```bash
cp env_example .env
# Edit .env with your project ID and settings
```

## Configuration Files

After setup, you'll have:

- **`.env`**: Environment variables for the application
- **`service-account-key.json`**: Service account credentials (if created)
- **Google Cloud CLI**: Authenticated and configured
- **Earth Engine**: Authenticated and linked to your project

## Testing Your Setup

Run the test script to verify everything works:

```bash
python test_gcp_gee.py
```

Expected output:
```
==================================================
 Google Cloud Platform & Earth Engine Test Suite
==================================================

✓ GCP authentication successful
✓ Storage client initialized
✓ BigQuery client initialized
✓ Earth Engine initialized successfully
✓ Vegetation indices calculated successfully

Total: 5/5 tests passed
✓ All tests passed! Your GCP and Earth Engine setup is ready.
```

## Troubleshooting

### Common Issues

1. **"gcloud command not found"**
   - Install Google Cloud CLI using the instructions above

2. **"Permission denied" errors**
   - Make sure your account has the necessary permissions
   - Check that billing is enabled on your project

3. **Earth Engine authentication fails**
   - Run `earthengine authenticate` manually
   - Make sure your account has Earth Engine access

4. **API not enabled errors**
   - Run the script again, it will enable missing APIs
   - Or manually enable APIs in the Google Cloud Console

5. **Bucket creation fails**
   - Check that bucket names are globally unique
   - Verify you have Storage Admin permissions

### Getting Help

If you encounter issues:

1. Check the error messages in the terminal
2. Run `gcloud auth list` to verify authentication
3. Run `earthengine authenticate --check` to verify Earth Engine
4. Check the Google Cloud Console for your project status

## Next Steps

Once setup is complete:

1. **Update requirements**: Add the GCP dependencies to your Python environment
2. **Configure agents**: The CrewAI agents will now use GCP/GEE services
3. **Test agricultural analysis**: Run the full agricultural intelligence pipeline
4. **Monitor usage**: Check your Google Cloud Console for resource usage

## Security Notes

- **Service Account Keys**: Keep the `service-account-key.json` file secure and never commit it to version control
- **Environment Files**: The `.env` file contains sensitive information - add it to `.gitignore`
- **Permissions**: Only grant necessary permissions to service accounts
- **Billing**: Monitor your Google Cloud billing to avoid unexpected charges

## Cost Considerations

- **Earth Engine**: Free tier available, charges apply for large-scale processing
- **Cloud Storage**: Pay per GB stored and requests
- **BigQuery**: Pay per query and storage
- **Compute**: Pay for actual usage

Monitor your usage in the Google Cloud Console billing section.