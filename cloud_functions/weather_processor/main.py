"""
Google Cloud Function for Weather Data Processing
Serverless processing of weather data for agricultural analysis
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
def process_weather_data(request):
    """
    HTTP Cloud Function to process weather data
    
    Args:
        request: HTTP request containing weather processing parameters
        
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
        weather_sources = request_json.get('sources', ['era5'])
        variables = request_json.get('variables', ['temperature_2m', 'total_precipitation'])
        
        logger.info(f"Processing weather data for period {start_date} to {end_date}")
        
        # Initialize Earth Engine
        try:
            ee.Initialize()
        except Exception as e:
            logger.error(f"Failed to initialize Earth Engine: {str(e)}")
            return json.dumps({
                'status': 'error',
                'message': f'Earth Engine initialization failed: {str(e)}'
            }), 500, headers
        
        # Process weather data
        results = {}
        
        for source in weather_sources:
            try:
                source_result = process_weather_source(
                    source, geometry, start_date, end_date, variables
                )
                results[source] = source_result
                
                # Store results in BigQuery
                store_result = store_weather_data_bigquery(source_result, source)
                logger.info(f"BigQuery storage result for {source}: {store_result}")
                
            except Exception as e:
                logger.error(f"Failed to process {source}: {str(e)}")
                results[source] = {
                    'status': 'error',
                    'message': str(e)
                }
        
        # Create response
        response = {
            'status': 'success',
            'message': 'Weather data processed successfully',
            'processing_timestamp': datetime.now().isoformat(),
            'request_parameters': {
                'geometry': geometry,
                'start_date': start_date,
                'end_date': end_date,
                'sources': weather_sources,
                'variables': variables
            },
            'results': results,
            'summary': {
                'sources_processed': len([r for r in results.values() if r.get('status') == 'success']),
                'total_sources': len(weather_sources),
                'processing_time_seconds': 0  # Would calculate actual processing time
            }
        }
        
        logger.info("Weather data processing completed successfully")
        return json.dumps(response), 200, headers
        
    except Exception as e:
        logger.error(f"Weather processing function failed: {str(e)}")
        error_response = {
            'status': 'error',
            'message': f'Weather processing failed: {str(e)}',
            'timestamp': datetime.now().isoformat()
        }
        return json.dumps(error_response), 500, headers


def process_weather_source(source: str, geometry: Dict, start_date: str, 
                          end_date: str, variables: List[str]) -> Dict[str, Any]:
    """
    Process weather data from a specific source
    
    Args:
        source: Weather data source (era5, chirps, etc.)
        geometry: GeoJSON geometry
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        variables: List of variables to extract
        
    Returns:
        Dictionary with processed weather data
    """
    
    # Map sources to Earth Engine collections
    source_collections = {
        'era5': 'ECMWF/ERA5_LAND/DAILY_AGGR',
        'chirps': 'UCSB-CHG/CHIRPS/DAILY',
        'terraclimate': 'IDAHO_EPSCOR/TERRACLIMATE',
        'gridmet': 'IDAHO_EPSCOR/GRIDMET'
    }
    
    collection_id = source_collections.get(source, 'ECMWF/ERA5_LAND/DAILY_AGGR')
    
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
        filtered_collection = collection.filterBounds(ee_geometry).filterDate(start_date, end_date)
        
        # Check if collection has data
        size = filtered_collection.size().getInfo()
        if size == 0:
            return {
                'status': 'warning',
                'message': f'No data available for {source} in specified time period',
                'images_found': 0
            }
        
        # Extract weather statistics
        weather_stats = {}
        
        # Get available bands
        sample_image = filtered_collection.first()
        available_bands = sample_image.bandNames().getInfo()
        
        # Select variables or use available bands
        if variables:
            selected_bands = [band for band in variables if band in available_bands]
            if not selected_bands:
                selected_bands = available_bands[:5]  # Use first 5 bands if none match
        else:
            selected_bands = available_bands[:5]
        
        # Calculate statistics for each variable
        for band in selected_bands:
            try:
                band_collection = filtered_collection.select([band])
                
                # Calculate temporal statistics
                temporal_mean = band_collection.mean().reduceRegion(
                    reducer=ee.Reducer.mean(),
                    geometry=ee_geometry,
                    scale=1000,  # 1km resolution
                    maxPixels=1e9
                ).get(band)
                
                temporal_min = band_collection.min().reduceRegion(
                    reducer=ee.Reducer.mean(),
                    geometry=ee_geometry,
                    scale=1000,
                    maxPixels=1e9
                ).get(band)
                
                temporal_max = band_collection.max().reduceRegion(
                    reducer=ee.Reducer.mean(),
                    geometry=ee_geometry,
                    scale=1000,
                    maxPixels=1e9
                ).get(band)
                
                weather_stats[band] = {
                    'temporal_mean': temporal_mean.getInfo() if temporal_mean else None,
                    'temporal_min': temporal_min.getInfo() if temporal_min else None,
                    'temporal_max': temporal_max.getInfo() if temporal_max else None,
                    'unit': get_variable_unit(band)
                }
                
            except Exception as e:
                logger.warning(f"Failed to process band {band}: {str(e)}")
                weather_stats[band] = {
                    'error': str(e)
                }
        
        return {
            'status': 'success',
            'source': source,
            'collection_id': collection_id,
            'images_found': size,
            'date_range': {'start': start_date, 'end': end_date},
            'variables_processed': list(weather_stats.keys()),
            'weather_statistics': weather_stats,
            'geometry_area_sqkm': ee_geometry.area().divide(1e6).getInfo(),
            'processing_timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Failed to process weather source {source}: {str(e)}")
        return {
            'status': 'error',
            'source': source,
            'message': str(e),
            'processing_timestamp': datetime.now().isoformat()
        }


def get_variable_unit(variable_name: str) -> str:
    """Get unit for weather variable"""
    
    units = {
        'temperature_2m': '°C',
        'total_precipitation': 'mm',
        'surface_pressure': 'Pa',
        'u_component_of_wind_10m': 'm/s',
        'v_component_of_wind_10m': 'm/s',
        'relative_humidity': '%',
        'solar_radiation': 'W/m²'
    }
    
    return units.get(variable_name, 'unknown')


def store_weather_data_bigquery(weather_data: Dict, source: str) -> Dict[str, Any]:
    """
    Store weather data results in BigQuery
    
    Args:
        weather_data: Processed weather data
        source: Weather data source
        
    Returns:
        Dictionary with storage result
    """
    
    try:
        # Initialize BigQuery client
        client = bigquery.Client()
        
        # Prepare data for BigQuery
        if weather_data.get('status') == 'success':
            row_data = {
                'timestamp': datetime.now().isoformat(),
                'source': source,
                'collection_id': weather_data.get('collection_id'),
                'images_found': weather_data.get('images_found', 0),
                'date_range_start': weather_data.get('date_range', {}).get('start'),
                'date_range_end': weather_data.get('date_range', {}).get('end'),
                'variables_processed': weather_data.get('variables_processed', []),
                'weather_statistics': json.dumps(weather_data.get('weather_statistics', {})),
                'geometry_area_sqkm': weather_data.get('geometry_area_sqkm', 0),
                'processing_timestamp': weather_data.get('processing_timestamp'),
                'status': weather_data.get('status')
            }
            
            # Insert into BigQuery
            table_id = 'agricultural_intelligence.weather_processing_results'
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