# SEPAL Agricultural Intelligence - Gitpod Setup

## 🚀 Quick Start with Gitpod

### Option 1: Use This Repository
1. **Push to GitHub**: Push this entire `/crew-ai-agents` folder to a GitHub repository
2. **Open in Gitpod**: Go to `gitpod.io/#YOUR_GITHUB_REPO_URL`
3. **Automatic Setup**: Gitpod will automatically install dependencies and start services

### Option 2: Integration with Open WebUI Spatial
1. **Fork Open WebUI**: Fork the [open-webui repository](https://github.com/open-webui/open-webui)
2. **Add SEPAL Backend**: Copy our backend code to the forked repository
3. **Configure Integration**: Modify the frontend to connect to our agricultural intelligence API

## 🌐 What Gitpod Provides

### Automatic Services
- **Port 3000**: Spatial Analysis Frontend (Interactive maps, NDVI visualization)
- **Port 8000**: SEPAL FastAPI Backend (Agricultural intelligence API)
- **Port 8080**: Reserved for Ollama/LLM services

### Pre-installed Dependencies
- Python libraries: `fastapi`, `earthengine-api`, `crewai`, `google-cloud-*`
- Geospatial tools: `gdal`, `geopandas`, `rasterio`, `folium`
- Machine learning: `scikit-learn`, `tensorflow`, `xgboost`

## 🗺️ Spatial Analysis Features

### Interactive Map Interface
- **Drawing Tools**: Select areas of interest with polygon/rectangle tools
- **Base Layers**: OpenStreetMap and satellite imagery
- **Real-time Analysis**: Direct connection to SEPAL agricultural intelligence

### Agricultural Intelligence Workflows
- **🌱 NDVI Analysis**: Vegetation health assessment
- **🚜 Crop Monitoring**: Growth stage and health tracking
- **📈 Yield Prediction**: ML-based harvest forecasting
- **🌍 Carbon Analysis**: Sequestration potential assessment
- **🌦️ Weather Intelligence**: Climate impact analysis

## 🔧 Development Workflow

### Local Development in Gitpod
```bash
# Everything starts automatically, but you can also:
./start-development.sh

# Or manually:
python3 main.py --mode server --port 8000    # Backend
cd spatial-ui && python3 -m http.server 3000  # Frontend
```

### File Structure
```
crew-ai-agents/
├── .gitpod.yml              # Gitpod configuration
├── .gitpod.Dockerfile       # Custom environment
├── spatial-ui/              # Spatial analysis frontend
│   ├── spatial-interface.html
│   └── spatial-analysis.js
├── main.py                  # SEPAL FastAPI backend
├── agents/                  # CrewAI agricultural agents
├── tools/                   # GCP/Earth Engine tools
└── workflows/               # Analysis workflows
```

## 🎯 Key Benefits

### Gitpod Advantages
- **No Local Docker**: Avoid downloading large images locally
- **Pre-configured Environment**: Everything ready to use
- **Cloud Resources**: Handle intensive Earth Engine processing
- **Instant Sharing**: Share development environment via URL

### Agricultural Intelligence Features
- **Real Satellite Data**: Live Earth Engine integration
- **Multi-Agent Analysis**: CrewAI orchestrated workflows  
- **GCP Scalability**: Cloud-native processing pipeline
- **Interactive Visualization**: Map-based analysis interface

## 🚀 Getting Started

### 1. Repository Setup
```bash
# If using this repository directly
git add .
git commit -m "Add Gitpod configuration for SEPAL agricultural intelligence"
git push origin main
```

### 2. Open in Gitpod
Simply prefix your GitHub URL with `gitpod.io/#`:
```
gitpod.io/#https://github.com/YOUR_USERNAME/YOUR_REPO
```

### 3. Start Analyzing
1. Wait for automatic setup (2-3 minutes)
2. Open the spatial interface (port 3000)
3. Draw an area on the map
4. Run agricultural analysis workflows
5. View real-time satellite and AI results

## 🔑 Authentication Setup

### Google Cloud Platform
Add your GCP service account key in Gitpod:
```bash
# In Gitpod terminal
export GOOGLE_APPLICATION_CREDENTIALS="/workspace/path/to/service-account.json"
```

### Earth Engine
Authenticate with Earth Engine:
```bash
earthengine authenticate
```

## 📊 API Endpoints

### Available Analysis Endpoints
- `POST /analyze/crop-monitoring` - NDVI and crop health analysis
- `POST /analyze/yield-prediction` - ML-based yield forecasting
- `POST /analyze/carbon-sequestration` - Carbon potential assessment
- `POST /analyze/comprehensive` - Full multi-agent analysis

### Health Checks
- `GET /health` - System health status
- `GET /status` - Detailed system metrics
- `GET /workflows` - Available analysis workflows

## 🌍 Sample Analysis

Test the system with this sample geometry:
```json
{
  "geometry": {
    "type": "Polygon",
    "coordinates": [[
      [-100.0, 40.0], [-100.0, 40.1], 
      [-99.9, 40.1], [-99.9, 40.0], 
      [-100.0, 40.0]
    ]]
  },
  "start_date": "2024-06-01",
  "end_date": "2024-08-01",
  "crop_type": "corn"
}
```

## 🔗 Integration Points

### Open WebUI Integration
The spatial analysis frontend can be integrated into Open WebUI as:
- Custom component for agricultural analysis
- Specialized tool for satellite data visualization
- Geographic context for AI conversations

### SEPAL Integration
- Replace/extend existing SEPAL frontend
- Maintain compatibility with SEPAL workflows
- Leverage existing user authentication and data

---

**Ready to revolutionize agricultural intelligence with cloud-based spatial analysis!** 🌱🛰️