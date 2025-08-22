"""
Google Cloud Function for Satellite Data Processing
Serverless processing of satellite imagery for agricultural analysis
"""

import functions_framework
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Any

# Import Google Cloud libraries
from google.cloud import storage, bigquery
import ee

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@functions_framework.http
def process_satellite_data(request):
    """
    HTTP Cloud Function to process satellite imagery
    
    Args:
        request: HTTP request containing satellite processing parameters
        
    Returns:
        JSON response with processing results
    """
    
    # Set CORS headers for cross-origin requests
    headers = {
        'Access-Control-Allow-Origin': '*',
        'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
        'Access-Control-Allow-Headers': 'Content-Type'
    }
    
    # Handle preflight OPTIONS request
    if request.method == 'OPTIONS':
        return ('', 204, headers)
    
    try:
        # Parse request
        if request.method == 'POST':
            request_json = request.get_json(silent=True)
        else:
            request_json = {}
        
        if not request_json:
            return json.dumps({
                'status': 'error',
                'message': 'No request data provided'
            }), 400, headers
        
        # Extract parameters
        geometry = request_json.get('geometry', {})
        start_date = request_json.get('start_date', (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d'))
        end_date = request_json.get('end_date', datetime.now().strftime('%Y-%m-%d'))
        satellite = request_json.get('satellite', 'sentinel2')
        indices = request_json.get('indices', ['NDVI', 'EVI', 'NDWI', 'SAVI'])
        cloud_threshold = request_json.get('cloud_threshold', 20.0)
        
        logger.info(f"Processing satellite data for period {start_date} to {end_date}")
        
        # Initialize Earth Engine
        try:
            ee.Initialize()
        except Exception as e:
            logger.error(f"Failed to initialize Earth Engine: {str(e)}")
            return json.dumps({
                'status': 'error',
                'message': f'Earth Engine initialization failed: {str(e)}'
            }), 500, headers
        
        # Map satellite names to collections
        satellite_collections = {
            'sentinel2': 'COPERNICUS/S2_SR_HARMONIZED',
            'landsat8': 'LANDSAT/LC08/C02/T1_L2',
            'landsat9': 'LANDSAT/LC09/C02/T1_L2'
        }
        
        collection_id = satellite_collections.get(satellite, 'COPERNICUS/S2_SR_HARMONIZED')
        
        # Process satellite data
        result = process_satellite_collection(
            collection_id, geometry, start_date, end_date, indices, cloud_threshold
        )
        
        # Store results in BigQuery
        if result.get('status') == 'success':
            store_result = store_satellite_data_bigquery(result, satellite)
            logger.info(f"BigQuery storage result: {store_result}")
        
        # Create response
        response = {
            'status': 'success',
            'message': 'Satellite data processed successfully',
            'processing_timestamp': datetime.now().isoformat(),
            'request_parameters': {
                'geometry': geometry,
                'start_date': start_date,
                'end_date': end_date,
                'satellite': satellite,
                'indices': indices,
                'cloud_threshold': cloud_threshold
            },
            'results': result
        }
        
        logger.info("Satellite data processing completed successfully")
        return json.dumps(response), 200, headers
        
    except Exception as e:
        logger.error(f"Satellite processing function failed: {str(e)}")
        error_response = {
            'status': 'error',
            'message': f'Satellite processing failed: {str(e)}',
            'timestamp': datetime.now().isoformat()
        }
        return json.dumps(error_response), 500, headers


def process_satellite_collection(collection_id: str, geometry: Dict, start_date: str, 
                                end_date: str, indices: List[str], cloud_threshold: float) -> Dict[str, Any]:
    """
    Process satellite imagery from Earth Engine collection
    
    Args:
        collection_id: Earth Engine collection ID
        geometry: GeoJSON geometry
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        indices: List of vegetation indices to calculate
        cloud_threshold: Maximum cloud coverage percentage
        
    Returns:
        Dictionary with processed satellite data
    """
    
    try:
        # Convert geometry to Earth Engine geometry
        if geometry.get('type') == 'Polygon':
            coords = geometry['coordinates'][0]
            ee_geometry = ee.Geometry.Polygon(coords)
        elif geometry.get('type') == 'Point':
            coords = geometry['coordinates']
            ee_geometry = ee.Geometry.Point(coords)
        else:
            # Default geometry for testing
            ee_geometry = ee.Geometry.Rectangle([-1, -1, 1, 1])
        
        # Get image collection
        collection = ee.ImageCollection(collection_id)
        
        # Filter collection
        filtered_collection = (collection
                             .filterBounds(ee_geometry)
                             .filterDate(start_date, end_date)
                             .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', cloud_threshold)))
        
        # Check if collection has data
        size = filtered_collection.size().getInfo()
        if size == 0:
            return {
                'status': 'warning',
                'message': f'No clear images found for specified criteria',
                'images_found': 0
            }
        
        # Calculate vegetation indices
        vegetation_indices = {}
        
        for index in indices:
            try:
                if index == 'NDVI':
                    index_collection = filtered_collection.map(calculate_ndvi)
                elif index == 'EVI':
                    index_collection = filtered_collection.map(calculate_evi)
                elif index == 'NDWI':
                    index_collection = filtered_collection.map(calculate_ndwi)
                elif index == 'SAVI':
                    index_collection = filtered_collection.map(calculate_savi)
                elif index == 'NDMI':
                    index_collection = filtered_collection.map(calculate_ndmi)
                else:
                    continue
                
                # Calculate statistics
                mean_image = index_collection.mean()
                
                stats = mean_image.reduceRegion(
                    reducer=ee.Reducer.mean().combine(
                        ee.Reducer.minMax(), 
                        sharedInputs=True
                    ),
                    geometry=ee_geometry,
                    scale=10,  # 10m resolution for Sentinel-2
                    maxPixels=1e9
                )
                
                stats_dict = stats.getInfo()
                
                vegetation_indices[index] = {
                    'mean': stats_dict.get(f'{index}_mean'),
                    'min': stats_dict.get(f'{index}_min'),
                    'max': stats_dict.get(f'{index}_max'),
                    'images_used': size
                }
                
            except Exception as e:
                logger.warning(f"Failed to process index {index}: {str(e)}")
                vegetation_indices[index] = {
                    'error': str(e)
                }
        
        return {
            'status': 'success',
            'collection_id': collection_id,
            'images_found': size,
            'date_range': {'start': start_date, 'end': end_date},
            'cloud_threshold': cloud_threshold,
            'vegetation_indices': vegetation_indices,
            'geometry_area_sqkm': ee_geometry.area().divide(1e6).getInfo(),
            'processing_timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Failed to process satellite collection: {str(e)}")
        return {
            'status': 'error',
            'collection_id': collection_id,
            'message': str(e),
            'processing_timestamp': datetime.now().isoformat()
        }


def calculate_ndvi(image):
    """Calculate NDVI (Normalized Difference Vegetation Index)"""
    if 'COPERNICUS/S2' in image.get('system:id').getInfo():
        # Sentinel-2 bands
        nir = image.select('B8')
        red = image.select('B4')
    else:
        # Landsat bands
        nir = image.select('SR_B5')
        red = image.select('SR_B4')
    
    ndvi = nir.subtract(red).divide(nir.add(red)).rename('NDVI')
    return image.addBands(ndvi)


def calculate_evi(image):
    """Calculate EVI (Enhanced Vegetation Index)"""
    if 'COPERNICUS/S2' in image.get('system:id').getInfo():
        # Sentinel-2 bands
        nir = image.select('B8')
        red = image.select('B4')
        blue = image.select('B2')
    else:
        # Landsat bands
        nir = image.select('SR_B5')
        red = image.select('SR_B4')
        blue = image.select('SR_B2')
    
    evi = image.expression(
        '2.5 * ((NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1))',
        {
            'NIR': nir,
            'RED': red,
            'BLUE': blue
        }
    ).rename('EVI')
    
    return image.addBands(evi)


def calculate_ndwi(image):
    """Calculate NDWI (Normalized Difference Water Index)"""
    if 'COPERNICUS/S2' in image.get('system:id').getInfo():
        # Sentinel-2 bands
        green = image.select('B3')
        nir = image.select('B8')
    else:
        # Landsat bands
        green = image.select('SR_B3')
        nir = image.select('SR_B5')
    
    ndwi = green.subtract(nir).divide(green.add(nir)).rename('NDWI')
    return image.addBands(ndwi)


def calculate_savi(image):
    """Calculate SAVI (Soil Adjusted Vegetation Index)"""
    if 'COPERNICUS/S2' in image.get('system:id').getInfo():
        # Sentinel-2 bands
        nir = image.select('B8')
        red = image.select('B4')
    else:
        # Landsat bands
        nir = image.select('SR_B5')
        red = image.select('SR_B4')
    
    L = 0.5  # Soil brightness correction factor
    savi = image.expression(
        '((NIR - RED) / (NIR + RED + L)) * (1 + L)',
        {
            'NIR': nir,
            'RED': red,
            'L': L
        }
    ).rename('SAVI')
    
    return image.addBands(savi)


def calculate_ndmi(image):
    """Calculate NDMI (Normalized Difference Moisture Index)"""
    if 'COPERNICUS/S2' in image.get('system:id').getInfo():
        # Sentinel-2 bands
        nir = image.select('B8')
        swir = image.select('B11')
    else:
        # Landsat bands
        nir = image.select('SR_B5')
        swir = image.select('SR_B6')
    
    ndmi = nir.subtract(swir).divide(nir.add(swir)).rename('NDMI')
    return image.addBands(ndmi)


def store_satellite_data_bigquery(satellite_data: Dict, satellite: str) -> Dict[str, Any]:
    """
    Store satellite data results in BigQuery
    
    Args:
        satellite_data: Processed satellite data
        satellite: Satellite type
        
    Returns:
        Dictionary with storage result
    """
    
    try:
        # Initialize BigQuery client
        client = bigquery.Client()
        
        # Prepare data for BigQuery
        if satellite_data.get('status') == 'success':
            row_data = {
                'timestamp': datetime.now().isoformat(),
                'satellite': satellite,
                'collection_id': satellite_data.get('collection_id'),
                'images_found': satellite_data.get('images_found', 0),
                'date_range_start': satellite_data.get('date_range', {}).get('start'),
                'date_range_end': satellite_data.get('date_range', {}).get('end'),
                'cloud_threshold': satellite_data.get('cloud_threshold', 0),
                'vegetation_indices': json.dumps(satellite_data.get('vegetation_indices', {})),
                'geometry_area_sqkm': satellite_data.get('geometry_area_sqkm', 0),
                'processing_timestamp': satellite_data.get('processing_timestamp'),
                'status': satellite_data.get('status')
            }
            
            # Insert into BigQuery
            table_id = 'agricultural_intelligence.satellite_processing_results'
            errors = client.insert_rows_json(
                client.get_table(table_id), 
                [row_data]
            )
            
            if errors:
                return {
                    'status': 'error',
                    'message': f'BigQuery insert failed: {errors}'
                }
            else:
                return {
                    'status': 'success',
                    'message': 'Data stored in BigQuery successfully',
                    'table': table_id
                }
        else:
            return {
                'status': 'skipped',
                'message': 'No valid data to store'
            }
            
    except Exception as e:
        logger.error(f"Failed to store data in BigQuery: {str(e)}")
        return {
            'status': 'error',
            'message': f'BigQuery storage failed: {str(e)}'
        }