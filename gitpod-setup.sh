#!/bin/bash

# Gitpod Setup Script for SEPAL Agricultural Intelligence
# Automatically configures the development environment

set -e

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${BLUE}🚀 SEPAL Agricultural Intelligence - Gitpod Setup${NC}"
echo "=================================================="

# Check if we're in Gitpod
if [ -z "$GITPOD_WORKSPACE_ID" ]; then
    echo -e "${YELLOW}⚠️  Not running in Gitpod environment${NC}"
    echo "This script is optimized for Gitpod. Continuing anyway..."
fi

# Create directory structure
echo -e "${BLUE}📁 Creating workspace structure...${NC}"
mkdir -p spatial-ui
mkdir -p data/sample
mkdir -p logs

# Create spatial visualization component
echo -e "${BLUE}🗺️  Creating spatial visualization components...${NC}"

cat > spatial-ui/spatial-interface.html << 'EOF'
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>SEPAL Agricultural Intelligence - Spatial Analysis</title>
    <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
    <link rel="stylesheet" href="https://unpkg.com/leaflet-draw@1.0.4/dist/leaflet.draw.css" />
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }
        
        .header {
            background: linear-gradient(135deg, #2ecc71, #27ae60);
            color: white;
            padding: 1rem;
            text-align: center;
        }
        
        .container {
            display: flex;
            height: calc(100vh - 80px);
        }
        
        .sidebar {
            width: 300px;
            background: #f8f9fa;
            padding: 1rem;
            overflow-y: auto;
            border-right: 1px solid #dee2e6;
        }
        
        .map-container {
            flex: 1;
            position: relative;
        }
        
        #map {
            width: 100%;
            height: 100%;
        }
        
        .control-group {
            margin-bottom: 1.5rem;
            padding: 1rem;
            background: white;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        
        .control-group h3 {
            margin-bottom: 0.5rem;
            color: #2c3e50;
        }
        
        .btn {
            padding: 0.5rem 1rem;
            border: none;
            border-radius: 4px;
            cursor: pointer;
            margin: 0.25rem;
            font-size: 0.9rem;
        }
        
        .btn-primary { background: #3498db; color: white; }
        .btn-success { background: #27ae60; color: white; }
        .btn-warning { background: #f39c12; color: white; }
        
        .results-panel {
            position: absolute;
            bottom: 20px;
            left: 20px;
            right: 20px;
            background: white;
            padding: 1rem;
            border-radius: 8px;
            box-shadow: 0 4px 8px rgba(0,0,0,0.15);
            max-height: 200px;
            overflow-y: auto;
            display: none;
        }
        
        .loading {
            display: none;
            text-align: center;
            padding: 2rem;
        }
        
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #3498db;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto 1rem;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
    </style>
</head>
<body>
    <div class="header">
        <h1>🌱 SEPAL Agricultural Intelligence</h1>
        <p>Spatial Analysis & Satellite Data Visualization</p>
    </div>
    
    <div class="container">
        <div class="sidebar">
            <div class="control-group">
                <h3>📍 Area Selection</h3>
                <p>Draw a polygon on the map to select your area of interest</p>
                <button class="btn btn-primary" onclick="enableDrawing()">Draw Area</button>
                <button class="btn btn-warning" onclick="clearDrawing()">Clear</button>
            </div>
            
            <div class="control-group">
                <h3>🛰️ Satellite Analysis</h3>
                <button class="btn btn-success" onclick="analyzeNDVI()">NDVI Analysis</button>
                <button class="btn btn-success" onclick="analyzeCropHealth()">Crop Health</button>
                <button class="btn btn-success" onclick="analyzeYield()">Yield Prediction</button>
            </div>
            
            <div class="control-group">
                <h3>🌦️ Weather Intelligence</h3>
                <button class="btn btn-primary" onclick="getWeatherData()">Current Weather</button>
                <button class="btn btn-primary" onclick="getClimateData()">Climate Analysis</button>
            </div>
            
            <div class="control-group">
                <h3>🌍 Carbon Analysis</h3>
                <button class="btn btn-success" onclick="analyzeCarbonSequestration()">Carbon Potential</button>
            </div>
            
            <div class="control-group">
                <h3>📊 Comprehensive</h3>
                <button class="btn btn-warning" onclick="runComprehensiveAnalysis()">Full Analysis</button>
            </div>
        </div>
        
        <div class="map-container">
            <div id="map"></div>
            
            <div class="results-panel" id="resultsPanel">
                <h4>Analysis Results</h4>
                <div id="resultsContent"></div>
            </div>
            
            <div class="loading" id="loadingPanel">
                <div class="spinner"></div>
                <p>Running agricultural intelligence analysis...</p>
            </div>
        </div>
    </div>

    <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
    <script src="https://unpkg.com/leaflet-draw@1.0.4/dist/leaflet.draw.js"></script>
    <script src="spatial-analysis.js"></script>
</body>
</html>
EOF

cat > spatial-ui/spatial-analysis.js << 'EOF'
// SEPAL Agricultural Intelligence - Spatial Analysis Interface
const SEPAL_API_BASE = 'http://localhost:8000';

// Initialize map
const map = L.map('map').setView([40.0, -100.0], 4);

// Add base layers
const osmLayer = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
    attribution: '© OpenStreetMap contributors'
});

const satelliteLayer = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', {
    attribution: '© Esri'
});

// Add layers to map
osmLayer.addTo(map);

// Layer control
const baseLayers = {
    "OpenStreetMap": osmLayer,
    "Satellite": satelliteLayer
};

L.control.layers(baseLayers).addTo(map);

// Drawing controls
let drawingEnabled = false;
let currentPolygon = null;
let drawnItems = new L.FeatureGroup();
map.addLayer(drawnItems);

const drawControl = new L.Control.Draw({
    edit: {
        featureGroup: drawnItems
    },
    draw: {
        polygon: true,
        rectangle: true,
        circle: false,
        marker: false,
        polyline: false,
        circlemarker: false
    }
});

// Drawing event handlers
map.on(L.Draw.Event.CREATED, function(e) {
    const layer = e.layer;
    drawnItems.addLayer(layer);
    currentPolygon = layer.toGeoJSON();
    console.log('Area selected:', currentPolygon);
});

function enableDrawing() {
    if (!drawingEnabled) {
        map.addControl(drawControl);
        drawingEnabled = true;
    }
}

function clearDrawing() {
    drawnItems.clearLayers();
    currentPolygon = null;
    hideResults();
}

function showLoading() {
    document.getElementById('loadingPanel').style.display = 'block';
    hideResults();
}

function hideLoading() {
    document.getElementById('loadingPanel').style.display = 'none';
}

function showResults(data) {
    const panel = document.getElementById('resultsPanel');
    const content = document.getElementById('resultsContent');
    
    content.innerHTML = JSON.stringify(data, null, 2);
    panel.style.display = 'block';
    hideLoading();
}

function hideResults() {
    document.getElementById('resultsPanel').style.display = 'none';
}

async function makeAPICall(endpoint, data) {
    if (!currentPolygon) {
        alert('Please select an area on the map first');
        return;
    }
    
    showLoading();
    
    try {
        const response = await fetch(`${SEPAL_API_BASE}${endpoint}`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(data)
        });
        
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }
        
        const result = await response.json();
        showResults(result);
        
    } catch (error) {
        console.error('API call failed:', error);
        hideLoading();
        alert(`Analysis failed: ${error.message}`);
    }
}

// Analysis functions
async function analyzeNDVI() {
    const data = {
        geometry: currentPolygon.geometry,
        start_date: "2024-06-01",
        end_date: "2024-08-01",
        crop_type: "corn",
        user_id: "gitpod_user"
    };
    
    await makeAPICall('/analyze/crop-monitoring', data);
}

async function analyzeCropHealth() {
    const data = {
        geometry: currentPolygon.geometry,
        start_date: "2024-06-01",
        end_date: "2024-08-01",
        crop_type: "corn",
        planting_date: "2024-05-01",
        user_id: "gitpod_user"
    };
    
    await makeAPICall('/analyze/crop-monitoring', data);
}

async function analyzeYield() {
    const data = {
        geometry: currentPolygon.geometry,
        start_date: "2024-01-01",
        end_date: "2024-08-01",
        crop_type: "corn",
        planting_date: "2024-05-01",
        expected_harvest_date: "2024-10-01",
        user_id: "gitpod_user"
    };
    
    await makeAPICall('/analyze/yield-prediction', data);
}

async function getWeatherData() {
    // This would integrate with weather intelligence agent
    console.log('Weather data analysis not yet implemented');
    alert('Weather intelligence integration coming soon!');
}

async function getClimateData() {
    console.log('Climate data analysis not yet implemented');
    alert('Climate analysis integration coming soon!');
}

async function analyzeCarbonSequestration() {
    const data = {
        geometry: currentPolygon.geometry,
        start_date: "2024-01-01",
        end_date: "2024-08-01",
        land_use_type: "cropland",
        management_practice: "conventional",
        user_id: "gitpod_user"
    };
    
    await makeAPICall('/analyze/carbon-sequestration', data);
}

async function runComprehensiveAnalysis() {
    const data = {
        geometry: currentPolygon.geometry,
        start_date: "2024-01-01",
        end_date: "2024-08-01",
        user_id: "gitpod_user"
    };
    
    await makeAPICall('/analyze/comprehensive', data);
}

// Initialize
console.log('SEPAL Spatial Analysis Interface loaded');
EOF

echo -e "${GREEN}✅ Spatial UI components created${NC}"

# Create sample data
echo -e "${BLUE}📊 Creating sample test data...${NC}"

cat > data/sample/test-geometry.json << 'EOF'
{
  "type": "Polygon",
  "coordinates": [[
    [-100.0, 40.0],
    [-100.0, 40.1],
    [-99.9, 40.1],
    [-99.9, 40.0],
    [-100.0, 40.0]
  ]]
}
EOF

# Create startup script
cat > start-development.sh << 'EOF'
#!/bin/bash

echo "🚀 Starting SEPAL Agricultural Intelligence Development Environment"

# Start SEPAL backend
echo "Starting SEPAL FastAPI backend..."
python3 main.py --mode server --host 0.0.0.0 --port 8000 &

# Start simple HTTP server for spatial UI
echo "Starting Spatial UI..."
cd spatial-ui
python3 -m http.server 3000 &

echo "✅ Development environment started!"
echo "🌐 Spatial UI: http://localhost:3000"
echo "🔧 SEPAL API: http://localhost:8000"
echo "📚 API Docs: http://localhost:8000/docs"
EOF

chmod +x start-development.sh

echo -e "${GREEN}✅ Gitpod setup complete!${NC}"
echo ""
echo -e "${YELLOW}📋 Next steps:${NC}"
echo "1. 🚀 Push this to GitHub repository"
echo "2. 🌐 Open in Gitpod: gitpod.io/#YOUR_GITHUB_REPO_URL"
echo "3. 🔧 Run: ./start-development.sh"
echo "4. 🗺️ Access spatial interface at port 3000"
echo ""
echo -e "${BLUE}🔗 Gitpod will automatically:${NC}"
echo "   • Install all dependencies"
echo "   • Start SEPAL backend (port 8000)" 
echo "   • Start spatial UI (port 3000)"
echo "   • Configure development environment"