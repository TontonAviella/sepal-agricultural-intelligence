"""
Google Cloud Function for Multi-Modal Data Fusion
Serverless processing for combining satellite and weather data
"""

import functions_framework
import json
import logging
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any
from scipy import stats

# Import Google Cloud libraries
from google.cloud import storage, bigquery
import ee

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@functions_framework.http
def process_data_fusion(request):
    """
    HTTP Cloud Function to process multi-modal data fusion
    
    Args:
        request: HTTP request containing fusion parameters
        
    Returns:
        JSON response with fusion results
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
        fusion_method = request_json.get('fusion_method', 'correlation')
        crop_type = request_json.get('crop_type', 'general')
        
        logger.info(f"Processing data fusion for period {start_date} to {end_date}")
        
        # Initialize Earth Engine
        try:
            ee.Initialize()
        except Exception as e:
            logger.error(f"Failed to initialize Earth Engine: {str(e)}")
            return json.dumps({
                'status': 'error',
                'message': f'Earth Engine initialization failed: {str(e)}'
            }), 500, headers
        
        # Get satellite data
        satellite_data = get_satellite_data(geometry, start_date, end_date)
        
        # Get weather data
        weather_data = get_weather_data(geometry, start_date, end_date)
        
        # Perform data fusion
        fusion_result = perform_data_fusion(
            satellite_data, weather_data, fusion_method, crop_type
        )
        
        # Store results in BigQuery
        if fusion_result.get('status') == 'success':
            store_result = store_fusion_data_bigquery(fusion_result, fusion_method)
            logger.info(f"BigQuery storage result: {store_result}")
        
        # Create response
        response = {
            'status': 'success',
            'message': 'Data fusion processed successfully',
            'processing_timestamp': datetime.now().isoformat(),
            'request_parameters': {
                'geometry': geometry,
                'start_date': start_date,
                'end_date': end_date,
                'fusion_method': fusion_method,
                'crop_type': crop_type
            },
            'results': fusion_result
        }
        
        logger.info("Data fusion processing completed successfully")
        return json.dumps(response), 200, headers
        
    except Exception as e:
        logger.error(f"Data fusion function failed: {str(e)}")
        error_response = {
            'status': 'error',
            'message': f'Data fusion failed: {str(e)}',
            'timestamp': datetime.now().isoformat()
        }
        return json.dumps(error_response), 500, headers


def get_satellite_data(geometry: Dict, start_date: str, end_date: str) -> Dict[str, Any]:
    """Get satellite imagery data from Earth Engine"""
    
    try:
        # Convert geometry to Earth Engine geometry
        if geometry.get('type') == 'Polygon':
            coords = geometry['coordinates'][0]
            ee_geometry = ee.Geometry.Polygon(coords)
        elif geometry.get('type') == 'Point':
            coords = geometry['coordinates']
            ee_geometry = ee.Geometry.Point(coords)
        else:
            ee_geometry = ee.Geometry.Rectangle([-1, -1, 1, 1])
        
        # Get Sentinel-2 collection
        collection = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
                     .filterBounds(ee_geometry)
                     .filterDate(start_date, end_date)
                     .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20)))
        
        size = collection.size().getInfo()
        if size == 0:
            return {'status': 'error', 'message': 'No satellite images found'}
        
        # Calculate vegetation indices
        def calculate_indices(image):
            ndvi = image.normalizedDifference(['B8', 'B4']).rename('NDVI')
            evi = image.expression(
                '2.5 * ((NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1))',
                {
                    'NIR': image.select('B8'),
                    'RED': image.select('B4'),
                    'BLUE': image.select('B2')
                }
            ).rename('EVI')
            
            return image.addBands([ndvi, evi])
        
        # Apply calculations
        indexed_collection = collection.map(calculate_indices)
        
        # Get time series data
        time_series = []
        for i in range(size):
            try:
                image = ee.Image(indexed_collection.toList(size).get(i))
                
                # Get image date
                date = ee.Date(image.get('system:time_start')).format('YYYY-MM-dd').getInfo()
                
                # Calculate statistics
                stats = image.select(['NDVI', 'EVI']).reduceRegion(
                    reducer=ee.Reducer.mean(),
                    geometry=ee_geometry,
                    scale=10,
                    maxPixels=1e9
                )
                
                stats_dict = stats.getInfo()
                
                time_series.append({
                    'date': date,
                    'ndvi': stats_dict.get('NDVI'),
                    'evi': stats_dict.get('EVI')
                })
                
            except Exception as e:
                logger.warning(f"Failed to process image {i}: {str(e)}")
                continue
        
        return {
            'status': 'success',
            'images_found': size,
            'time_series': sorted(time_series, key=lambda x: x['date'])
        }
        
    except Exception as e:
        logger.error(f"Failed to get satellite data: {str(e)}")
        return {'status': 'error', 'message': str(e)}


def get_weather_data(geometry: Dict, start_date: str, end_date: str) -> Dict[str, Any]:
    """Get weather data from Earth Engine"""
    
    try:
        # Convert geometry to Earth Engine geometry
        if geometry.get('type') == 'Polygon':
            coords = geometry['coordinates'][0]
            ee_geometry = ee.Geometry.Polygon(coords)
        elif geometry.get('type') == 'Point':
            coords = geometry['coordinates']
            ee_geometry = ee.Geometry.Point(coords)
        else:
            ee_geometry = ee.Geometry.Rectangle([-1, -1, 1, 1])
        
        # Get ERA5 weather data
        collection = (ee.ImageCollection('ECMWF/ERA5_LAND/DAILY_AGGR')
                     .filterBounds(ee_geometry)
                     .filterDate(start_date, end_date))
        
        size = collection.size().getInfo()
        if size == 0:
            return {'status': 'error', 'message': 'No weather data found'}
        
        # Get time series data
        time_series = []
        for i in range(size):
            try:
                image = ee.Image(collection.toList(size).get(i))
                
                # Get image date
                date = ee.Date(image.get('system:time_start')).format('YYYY-MM-dd').getInfo()
                
                # Calculate statistics
                stats = image.select([
                    'temperature_2m', 'total_precipitation', 'relative_humidity'
                ]).reduceRegion(
                    reducer=ee.Reducer.mean(),
                    geometry=ee_geometry,
                    scale=1000,
                    maxPixels=1e9
                )
                
                stats_dict = stats.getInfo()
                
                time_series.append({
                    'date': date,
                    'temperature': stats_dict.get('temperature_2m'),
                    'precipitation': stats_dict.get('total_precipitation'),
                    'humidity': stats_dict.get('relative_humidity')
                })
                
            except Exception as e:
                logger.warning(f"Failed to process weather image {i}: {str(e)}")
                continue
        
        return {
            'status': 'success',
            'images_found': size,
            'time_series': sorted(time_series, key=lambda x: x['date'])
        }
        
    except Exception as e:
        logger.error(f"Failed to get weather data: {str(e)}")
        return {'status': 'error', 'message': str(e)}


def perform_data_fusion(satellite_data: Dict, weather_data: Dict, 
                       fusion_method: str, crop_type: str) -> Dict[str, Any]:
    """Perform multi-modal data fusion"""
    
    try:
        if (satellite_data.get('status') != 'success' or 
            weather_data.get('status') != 'success'):
            return {
                'status': 'error',
                'message': 'Invalid input data for fusion'
            }
        
        sat_ts = satellite_data['time_series']
        weather_ts = weather_data['time_series']
        
        if not sat_ts or not weather_ts:
            return {
                'status': 'error',
                'message': 'Empty time series data'
            }
        
        # Align time series by date
        aligned_data = align_time_series(sat_ts, weather_ts)
        
        if len(aligned_data) < 3:
            return {
                'status': 'error',
                'message': 'Insufficient aligned data points for analysis'
            }
        
        # Perform correlation analysis
        correlations = calculate_correlations(aligned_data)
        
        # Calculate enhanced indices
        enhanced_indices = calculate_enhanced_indices(aligned_data, correlations)
        
        # Detect anomalies
        anomalies = detect_anomalies(aligned_data)
        
        # Generate insights
        insights = generate_fusion_insights(correlations, enhanced_indices, anomalies, crop_type)
        
        return {
            'status': 'success',
            'fusion_method': fusion_method,
            'crop_type': crop_type,
            'data_points': len(aligned_data),
            'correlations': correlations,
            'enhanced_indices': enhanced_indices,
            'anomalies': anomalies,
            'insights': insights,
            'processing_timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Data fusion failed: {str(e)}")
        return {
            'status': 'error',
            'message': f'Fusion processing failed: {str(e)}'
        }


def align_time_series(sat_ts: List[Dict], weather_ts: List[Dict]) -> List[Dict]:
    """Align satellite and weather time series by date"""
    
    # Create date-indexed dictionaries
    sat_by_date = {item['date']: item for item in sat_ts}
    weather_by_date = {item['date']: item for item in weather_ts}
    
    # Find common dates
    common_dates = set(sat_by_date.keys()) & set(weather_by_date.keys())
    
    # Create aligned data
    aligned_data = []
    for date in sorted(common_dates):
        sat_item = sat_by_date[date]
        weather_item = weather_by_date[date]
        
        # Check for valid data
        if (sat_item.get('ndvi') is not None and 
            weather_item.get('temperature') is not None):
            
            aligned_data.append({
                'date': date,
                'ndvi': sat_item['ndvi'],
                'evi': sat_item.get('evi'),
                'temperature': weather_item['temperature'],
                'precipitation': weather_item.get('precipitation', 0),
                'humidity': weather_item.get('humidity')
            })
    
    return aligned_data


def calculate_correlations(aligned_data: List[Dict]) -> Dict[str, float]:
    """Calculate correlations between satellite and weather variables"""
    
    # Extract data arrays
    ndvi_values = [item['ndvi'] for item in aligned_data if item['ndvi'] is not None]
    temp_values = [item['temperature'] for item in aligned_data if item['temperature'] is not None]
    precip_values = [item['precipitation'] for item in aligned_data if item['precipitation'] is not None]
    
    correlations = {}
    
    try:
        # NDVI-Temperature correlation
        if len(ndvi_values) == len(temp_values) and len(ndvi_values) > 2:
            corr, p_value = stats.pearsonr(ndvi_values, temp_values)
            correlations['ndvi_temperature'] = {
                'correlation': round(corr, 4),
                'p_value': round(p_value, 4),
                'significance': 'significant' if p_value < 0.05 else 'not_significant'
            }
        
        # NDVI-Precipitation correlation
        if len(ndvi_values) == len(precip_values) and len(ndvi_values) > 2:
            corr, p_value = stats.pearsonr(ndvi_values, precip_values)
            correlations['ndvi_precipitation'] = {
                'correlation': round(corr, 4),
                'p_value': round(p_value, 4),
                'significance': 'significant' if p_value < 0.05 else 'not_significant'
            }
            
    except Exception as e:
        logger.warning(f"Correlation calculation failed: {str(e)}")
    
    return correlations


def calculate_enhanced_indices(aligned_data: List[Dict], correlations: Dict) -> Dict[str, Any]:
    """Calculate enhanced agricultural indices using fusion data"""
    
    indices = {}
    
    try:
        # Temperature-adjusted NDVI (accounts for temperature stress)
        temp_adj_ndvi = []
        for item in aligned_data:
            if item['ndvi'] is not None and item['temperature'] is not None:
                # Adjust NDVI based on temperature stress
                temp = item['temperature']
                stress_factor = 1.0
                
                if temp > 35:  # Heat stress
                    stress_factor = 0.8
                elif temp < 5:  # Cold stress
                    stress_factor = 0.9
                
                adj_ndvi = item['ndvi'] * stress_factor
                temp_adj_ndvi.append(adj_ndvi)
        
        if temp_adj_ndvi:
            indices['temperature_adjusted_ndvi'] = {
                'mean': round(np.mean(temp_adj_ndvi), 4),
                'std': round(np.std(temp_adj_ndvi), 4),
                'trend': 'stable'  # Simplified trend analysis
            }
        
        # Water stress index (combines NDVI with precipitation)
        water_stress = []
        for item in aligned_data:
            if (item['ndvi'] is not None and 
                item['precipitation'] is not None):
                
                # Simple water stress calculation
                precip = item['precipitation']
                ndvi = item['ndvi']
                
                if precip < 1:  # Low precipitation
                    stress = max(0, 1 - ndvi)  # Higher stress for lower NDVI
                else:
                    stress = max(0, 0.5 - ndvi)  # Lower baseline stress
                
                water_stress.append(stress)
        
        if water_stress:
            indices['water_stress_index'] = {
                'mean': round(np.mean(water_stress), 4),
                'max': round(np.max(water_stress), 4),
                'days_stressed': sum(1 for s in water_stress if s > 0.3)
            }
            
    except Exception as e:
        logger.warning(f"Enhanced indices calculation failed: {str(e)}")
    
    return indices


def detect_anomalies(aligned_data: List[Dict]) -> Dict[str, Any]:
    """Detect anomalies in the fused data"""
    
    anomalies = {
        'ndvi_anomalies': [],
        'temperature_anomalies': [],
        'precipitation_anomalies': []
    }
    
    try:
        # Extract values
        ndvi_values = [item['ndvi'] for item in aligned_data if item['ndvi'] is not None]
        temp_values = [item['temperature'] for item in aligned_data if item['temperature'] is not None]
        precip_values = [item['precipitation'] for item in aligned_data if item['precipitation'] is not None]
        
        # NDVI anomalies (using z-score)
        if len(ndvi_values) > 5:
            ndvi_mean = np.mean(ndvi_values)
            ndvi_std = np.std(ndvi_values)
            
            for i, item in enumerate(aligned_data):
                if item['ndvi'] is not None:
                    z_score = abs((item['ndvi'] - ndvi_mean) / ndvi_std) if ndvi_std > 0 else 0
                    if z_score > 2:  # 2 standard deviations
                        anomalies['ndvi_anomalies'].append({
                            'date': item['date'],
                            'value': item['ndvi'],
                            'z_score': round(z_score, 2),
                            'type': 'low' if item['ndvi'] < ndvi_mean else 'high'
                        })
        
        # Temperature anomalies
        if len(temp_values) > 5:
            temp_mean = np.mean(temp_values)
            temp_std = np.std(temp_values)
            
            for item in aligned_data:
                if item['temperature'] is not None:
                    z_score = abs((item['temperature'] - temp_mean) / temp_std) if temp_std > 0 else 0
                    if z_score > 2:
                        anomalies['temperature_anomalies'].append({
                            'date': item['date'],
                            'value': item['temperature'],
                            'z_score': round(z_score, 2),
                            'type': 'low' if item['temperature'] < temp_mean else 'high'
                        })
            
    except Exception as e:
        logger.warning(f"Anomaly detection failed: {str(e)}")
    
    return anomalies


def generate_fusion_insights(correlations: Dict, enhanced_indices: Dict, 
                           anomalies: Dict, crop_type: str) -> List[str]:
    """Generate insights from fusion analysis"""
    
    insights = []
    
    try:
        # Correlation insights
        ndvi_temp_corr = correlations.get('ndvi_temperature', {})
        if ndvi_temp_corr.get('correlation'):
            corr_val = ndvi_temp_corr['correlation']
            if abs(corr_val) > 0.6:
                direction = "positive" if corr_val > 0 else "negative"
                insights.append(f"Strong {direction} correlation ({corr_val:.2f}) between vegetation health and temperature")
        
        # Water stress insights
        water_stress = enhanced_indices.get('water_stress_index', {})
        if water_stress.get('days_stressed', 0) > 0:
            days = water_stress['days_stressed']
            insights.append(f"Water stress detected on {days} days during the analysis period")
        
        # Anomaly insights
        ndvi_anomalies = len(anomalies.get('ndvi_anomalies', []))
        if ndvi_anomalies > 0:
            insights.append(f"{ndvi_anomalies} vegetation anomalies detected - investigate potential stress factors")
        
        # Temperature anomaly insights
        temp_anomalies = len(anomalies.get('temperature_anomalies', []))
        if temp_anomalies > 0:
            insights.append(f"{temp_anomalies} temperature anomalies detected - may impact crop development")
        
        # Crop-specific insights
        if crop_type and crop_type != 'general':
            insights.append(f"Analysis tailored for {crop_type} - monitor seasonal patterns and stress responses")
        
        if not insights:
            insights.append("Environmental conditions appear stable with no significant anomalies detected")
            
    except Exception as e:
        logger.warning(f"Insight generation failed: {str(e)}")
        insights.append("Analysis completed - review detailed metrics for specific findings")
    
    return insights


def store_fusion_data_bigquery(fusion_data: Dict, fusion_method: str) -> Dict[str, Any]:
    """Store fusion results in BigQuery"""
    
    try:
        # Initialize BigQuery client
        client = bigquery.Client()
        
        # Prepare data for BigQuery
        row_data = {
            'timestamp': datetime.now().isoformat(),
            'fusion_method': fusion_method,
            'crop_type': fusion_data.get('crop_type'),
            'data_points': fusion_data.get('data_points', 0),
            'correlations': json.dumps(fusion_data.get('correlations', {})),
            'enhanced_indices': json.dumps(fusion_data.get('enhanced_indices', {})),
            'anomalies_detected': len(fusion_data.get('anomalies', {}).get('ndvi_anomalies', [])),
            'insights_count': len(fusion_data.get('insights', [])),
            'processing_timestamp': fusion_data.get('processing_timestamp'),
            'status': fusion_data.get('status')
        }
        
        # Insert into BigQuery
        table_id = 'agricultural_intelligence.fusion_processing_results'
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
                'message': 'Fusion data stored in BigQuery successfully',
                'table': table_id
            }
            
    except Exception as e:
        logger.error(f"Failed to store fusion data in BigQuery: {str(e)}")
        return {
            'status': 'error',
            'message': f'BigQuery storage failed: {str(e)}'
        }