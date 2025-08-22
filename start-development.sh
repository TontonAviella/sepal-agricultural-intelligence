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
