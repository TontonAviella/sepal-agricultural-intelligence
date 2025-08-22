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
