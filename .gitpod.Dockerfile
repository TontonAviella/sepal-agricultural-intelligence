# Custom Gitpod Docker image for SEPAL + Open WebUI Spatial
FROM gitpod/workspace-full:latest

# Install system dependencies
RUN sudo apt-get update && \
    sudo apt-get install -y \
    gdal-bin \
    libgdal-dev \
    libspatialindex-dev \
    postgresql-client \
    && sudo rm -rf /var/lib/apt/lists/*

# Install Python geospatial dependencies
RUN pip3 install --user \
    geopandas \
    rasterio \
    folium \
    plotly \
    dash \
    leafmap \
    geemap

# Install Earth Engine CLI
RUN pip3 install --user earthengine-api

# Pre-install common ML libraries
RUN pip3 install --user \
    scikit-learn \
    tensorflow \
    torch \
    xgboost

# Create workspace structure
RUN mkdir -p /workspace/sepal-spatial && \
    mkdir -p /workspace/sepal-spatial/frontend && \
    mkdir -p /workspace/sepal-spatial/backend

# Set working directory
WORKDIR /workspace