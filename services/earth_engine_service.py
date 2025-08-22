"""
Google Earth Engine Service - Satellite Data Access and Processing
Advanced Earth Engine integration for satellite imagery, climate data, and geospatial analysis
"""

import ee
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple, Union
import numpy as np
from dataclasses import dataclass

from gcp_config import EarthEngineConfig

@dataclass
class ImageCollectionQuery:
    """Parameters for Earth Engine image collection queries"""
    collection: str
    start_date: str
    end_date: str
    geometry: Dict[str, Any]
    cloud_threshold: float = 20.0
    filters: Dict[str, Any] = None
    bands: List[str] = None

@dataclass
class VegetationIndex:
    """Vegetation index calculation configuration"""
    name: str
    formula: str
    bands_required: List[str]
    description: str
    valid_range: Tuple[float, float]

class EarthEngineService:
    """
    Comprehensive Earth Engine service for agricultural remote sensing
    Provides satellite data access, vegetation indices, and temporal analysis
    """
    
    def __init__(self, ee_config: EarthEngineConfig):
        self.ee_config = ee_config
        self.logger = logging.getLogger(__name__)
        
        if not ee_config.initialized:
            raise RuntimeError("Earth Engine not initialized")
        
        # Vegetation indices definitions
        self.vegetation_indices = {
            'NDVI': VegetationIndex(
                name='NDVI',
                formula='(NIR - RED) / (NIR + RED)',
                bands_required=['B8', 'B4'],  # Sentinel-2
                description='Normalized Difference Vegetation Index',
                valid_range=(-1.0, 1.0)
            ),
            'EVI': VegetationIndex(
                name='EVI',
                formula='2.5 * ((NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1))',
                bands_required=['B8', 'B4', 'B2'],
                description='Enhanced Vegetation Index',
                valid_range=(-1.0, 1.0)
            ),
            'SAVI': VegetationIndex(
                name='SAVI',
                formula='((NIR - RED) / (NIR + RED + L)) * (1 + L)',
                bands_required=['B8', 'B4'],
                description='Soil-Adjusted Vegetation Index',
                valid_range=(-1.0, 1.0)
            ),
            'MSAVI': VegetationIndex(
                name='MSAVI',
                formula='(2 * NIR + 1 - sqrt((2 * NIR + 1)^2 - 8 * (NIR - RED))) / 2',
                bands_required=['B8', 'B4'],
                description='Modified Soil-Adjusted Vegetation Index',
                valid_range=(-1.0, 1.0)
            ),
            'NDWI': VegetationIndex(
                name='NDWI',
                formula='(GREEN - NIR) / (GREEN + NIR)',
                bands_required=['B3', 'B8'],
                description='Normalized Difference Water Index',
                valid_range=(-1.0, 1.0)
            ),
            'NDMI': VegetationIndex(
                name='NDMI',
                formula='(NIR - SWIR1) / (NIR + SWIR1)',
                bands_required=['B8', 'B11'],
                description='Normalized Difference Moisture Index',
                valid_range=(-1.0, 1.0)
            )
        }
        
        # Band mappings for different satellites
        self.band_mappings = {
            'COPERNICUS/S2_SR_HARMONIZED': {
                'BLUE': 'B2', 'GREEN': 'B3', 'RED': 'B4', 'NIR': 'B8',
                'SWIR1': 'B11', 'SWIR2': 'B12', 'RED_EDGE': 'B5'
            },
            'LANDSAT/LC08/C02/T1_L2': {
                'BLUE': 'SR_B2', 'GREEN': 'SR_B3', 'RED': 'SR_B4', 'NIR': 'SR_B5',
                'SWIR1': 'SR_B6', 'SWIR2': 'SR_B7'
            },
            'LANDSAT/LC09/C02/T1_L2': {
                'BLUE': 'SR_B2', 'GREEN': 'SR_B3', 'RED': 'SR_B4', 'NIR': 'SR_B5',
                'SWIR1': 'SR_B6', 'SWIR2': 'SR_B7'
            }
        }
        
        # Quality band mappings
        self.quality_bands = {
            'COPERNICUS/S2_SR_HARMONIZED': 'QA60',
            'LANDSAT/LC08/C02/T1_L2': 'QA_PIXEL',
            'LANDSAT/LC09/C02/T1_L2': 'QA_PIXEL'
        }
    
    async def get_satellite_imagery(self, query: ImageCollectionQuery) -> Dict[str, Any]:
        """
        Get satellite imagery collection based on query parameters
        
        Args:
            query: ImageCollectionQuery with parameters
            
        Returns:
            Dictionary with collection info and processed results
        """
        try:
            self.logger.info(f"Querying satellite collection: {query.collection}")
            
            # Convert geometry to Earth Engine geometry
            ee_geometry = self._dict_to_ee_geometry(query.geometry)
            
            # Get image collection
            collection = ee.ImageCollection(query.collection)
            
            # Apply filters
            filtered_collection = collection.filterBounds(ee_geometry).filterDate(
                query.start_date, query.end_date
            )
            
            # Apply cloud filtering if applicable
            if self._has_cloud_masking(query.collection):
                filtered_collection = self._apply_cloud_mask(
                    filtered_collection, query.collection, query.cloud_threshold
                )
            
            # Apply additional filters
            if query.filters:
                for filter_name, filter_value in query.filters.items():
                    if filter_name == 'orbit':
                        filtered_collection = filtered_collection.filter(
                            ee.Filter.eq('SENSING_ORBIT_NUMBER', filter_value)
                        )
                    elif filter_name == 'tile':
                        filtered_collection = filtered_collection.filter(
                            ee.Filter.eq('MGRS_TILE', filter_value)
                        )
            
            # Get collection information
            collection_info = await self._get_collection_info(filtered_collection, ee_geometry)
            
            # Calculate vegetation indices if requested
            if query.bands and any(band in self.vegetation_indices for band in query.bands):
                indices_collection = self._calculate_vegetation_indices(
                    filtered_collection, query.collection, query.bands
                )
                collection_info['vegetation_indices'] = await self._extract_indices_data(
                    indices_collection, ee_geometry
                )
            
            return {
                'status': 'success',
                'collection_id': query.collection,
                'query_parameters': {
                    'start_date': query.start_date,
                    'end_date': query.end_date,
                    'cloud_threshold': query.cloud_threshold,
                    'geometry': query.geometry
                },
                'collection_info': collection_info,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"Failed to get satellite imagery: {str(e)}")
            return {
                'status': 'error',
                'message': f'Satellite data query failed: {str(e)}',
                'timestamp': datetime.now().isoformat()
            }
    
    async def calculate_vegetation_indices(self, collection_id: str, geometry: Dict[str, Any],
                                         start_date: str, end_date: str,
                                         indices: List[str] = None) -> Dict[str, Any]:
        """
        Calculate vegetation indices for specified area and time period
        
        Args:
            collection_id: Earth Engine collection ID
            geometry: GeoJSON geometry
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            indices: List of indices to calculate
            
        Returns:
            Dictionary with calculated indices and statistics
        """
        try:
            # Default indices if none specified
            if indices is None:
                indices = ['NDVI', 'EVI', 'NDWI', 'SAVI']
            
            # Validate indices
            valid_indices = [idx for idx in indices if idx in self.vegetation_indices]
            if not valid_indices:
                raise ValueError(f"No valid indices specified. Available: {list(self.vegetation_indices.keys())}")
            
            # Convert geometry
            ee_geometry = self._dict_to_ee_geometry(geometry)
            
            # Get and filter collection
            collection = ee.ImageCollection(collection_id)
            filtered_collection = collection.filterBounds(ee_geometry).filterDate(start_date, end_date)
            
            # Apply cloud masking if applicable
            if self._has_cloud_masking(collection_id):
                filtered_collection = self._apply_cloud_mask(filtered_collection, collection_id, 20.0)
            
            # Calculate indices
            indices_collection = self._calculate_vegetation_indices(
                filtered_collection, collection_id, valid_indices
            )
            
            # Extract temporal statistics
            temporal_stats = await self._calculate_temporal_statistics(
                indices_collection, ee_geometry, valid_indices
            )
            
            # Calculate spatial statistics
            spatial_stats = await self._calculate_spatial_statistics(
                indices_collection, ee_geometry, valid_indices
            )
            
            return {
                'status': 'success',
                'indices_calculated': valid_indices,
                'temporal_statistics': temporal_stats,
                'spatial_statistics': spatial_stats,
                'collection_info': {
                    'total_images': filtered_collection.size().getInfo(),
                    'date_range': {'start': start_date, 'end': end_date}
                },
                'geometry_area_ha': ee_geometry.area().divide(10000).getInfo(),
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"Failed to calculate vegetation indices: {str(e)}")
            return {
                'status': 'error',
                'message': f'Vegetation indices calculation failed: {str(e)}',
                'timestamp': datetime.now().isoformat()
            }
    
    async def get_climate_data(self, collection_id: str, geometry: Dict[str, Any],
                             start_date: str, end_date: str,
                             variables: List[str] = None) -> Dict[str, Any]:
        """
        Get climate data from Earth Engine climate collections
        
        Args:
            collection_id: Climate collection ID (e.g., 'ECMWF/ERA5_LAND/DAILY_AGGR')
            geometry: GeoJSON geometry
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            variables: List of climate variables to extract
            
        Returns:
            Dictionary with climate data and statistics
        """
        try:
            # Convert geometry
            ee_geometry = self._dict_to_ee_geometry(geometry)
            
            # Get climate collection
            collection = ee.ImageCollection(collection_id)
            filtered_collection = collection.filterBounds(ee_geometry).filterDate(start_date, end_date)
            
            # Get available bands
            sample_image = filtered_collection.first()
            available_bands = sample_image.bandNames().getInfo()
            
            # Select variables or use all available
            if variables:
                selected_bands = [band for band in variables if band in available_bands]
                if selected_bands:
                    filtered_collection = filtered_collection.select(selected_bands)
            else:
                selected_bands = available_bands
            
            # Calculate statistics
            climate_stats = {}
            for band in selected_bands:
                band_collection = filtered_collection.select([band])
                
                # Temporal statistics
                temporal_mean = band_collection.mean().reduceRegion(
                    reducer=ee.Reducer.mean(),
                    geometry=ee_geometry,
                    scale=1000,  # 1km resolution
                    maxPixels=1e9
                ).get(band)
                
                temporal_sum = band_collection.sum().reduceRegion(
                    reducer=ee.Reducer.mean(),
                    geometry=ee_geometry,
                    scale=1000,
                    maxPixels=1e9
                ).get(band)
                
                # Min/Max values
                min_value = band_collection.min().reduceRegion(
                    reducer=ee.Reducer.mean(),
                    geometry=ee_geometry,
                    scale=1000,
                    maxPixels=1e9
                ).get(band)
                
                max_value = band_collection.max().reduceRegion(
                    reducer=ee.Reducer.mean(),
                    geometry=ee_geometry,
                    scale=1000,
                    maxPixels=1e9
                ).get(band)
                
                climate_stats[band] = {
                    'temporal_mean': temporal_mean.getInfo() if temporal_mean else None,
                    'temporal_sum': temporal_sum.getInfo() if temporal_sum else None,
                    'min_value': min_value.getInfo() if min_value else None,
                    'max_value': max_value.getInfo() if max_value else None
                }
            
            return {
                'status': 'success',
                'collection_id': collection_id,
                'variables_extracted': selected_bands,
                'climate_statistics': climate_stats,
                'temporal_coverage': {
                    'start_date': start_date,
                    'end_date': end_date,
                    'total_images': filtered_collection.size().getInfo()
                },
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"Failed to get climate data: {str(e)}")
            return {
                'status': 'error',
                'message': f'Climate data extraction failed: {str(e)}',
                'timestamp': datetime.now().isoformat()
            }
    
    async def perform_change_detection(self, collection_id: str, geometry: Dict[str, Any],
                                     baseline_start: str, baseline_end: str,
                                     comparison_start: str, comparison_end: str,
                                     index: str = 'NDVI') -> Dict[str, Any]:
        """
        Perform change detection analysis between two time periods
        
        Args:
            collection_id: Satellite collection ID
            geometry: GeoJSON geometry
            baseline_start: Baseline period start date
            baseline_end: Baseline period end date
            comparison_start: Comparison period start date
            comparison_end: Comparison period end date
            index: Vegetation index for change detection
            
        Returns:
            Dictionary with change detection results
        """
        try:
            # Convert geometry
            ee_geometry = self._dict_to_ee_geometry(geometry)
            
            # Get collections for both periods
            collection = ee.ImageCollection(collection_id)
            
            baseline_collection = collection.filterBounds(ee_geometry).filterDate(
                baseline_start, baseline_end
            )
            comparison_collection = collection.filterBounds(ee_geometry).filterDate(
                comparison_start, comparison_end
            )
            
            # Apply cloud masking
            if self._has_cloud_masking(collection_id):
                baseline_collection = self._apply_cloud_mask(baseline_collection, collection_id, 20.0)
                comparison_collection = self._apply_cloud_mask(comparison_collection, collection_id, 20.0)
            
            # Calculate vegetation index for both periods
            baseline_index = self._calculate_vegetation_indices(
                baseline_collection, collection_id, [index]
            ).select([index])
            
            comparison_index = self._calculate_vegetation_indices(
                comparison_collection, collection_id, [index]
            ).select([index])
            
            # Calculate temporal means
            baseline_mean = baseline_index.mean()
            comparison_mean = comparison_index.mean()
            
            # Calculate change
            change_image = comparison_mean.subtract(baseline_mean)
            
            # Calculate statistics
            change_stats = change_image.reduceRegion(
                reducer=ee.Reducer.minMax().combine(
                    ee.Reducer.mean(), sharedInputs=True
                ).combine(
                    ee.Reducer.stdDev(), sharedInputs=True
                ),
                geometry=ee_geometry,
                scale=30,  # 30m resolution
                maxPixels=1e9
            ).getInfo()
            
            # Classify change magnitude
            change_threshold = 0.1  # 10% change threshold
            increase_area = change_image.gt(change_threshold)
            decrease_area = change_image.lt(-change_threshold)
            stable_area = change_image.abs().lte(change_threshold)
            
            # Calculate area statistics
            pixel_area = ee.Image.pixelArea()
            total_area = pixel_area.reduceRegion(
                reducer=ee.Reducer.sum(),
                geometry=ee_geometry,
                scale=30,
                maxPixels=1e9
            ).get('area')
            
            increase_area_sum = increase_area.multiply(pixel_area).reduceRegion(
                reducer=ee.Reducer.sum(),
                geometry=ee_geometry,
                scale=30,
                maxPixels=1e9
            ).get(index)
            
            decrease_area_sum = decrease_area.multiply(pixel_area).reduceRegion(
                reducer=ee.Reducer.sum(),
                geometry=ee_geometry,
                scale=30,
                maxPixels=1e9
            ).get(index)
            
            return {
                'status': 'success',
                'index_used': index,
                'periods': {
                    'baseline': {'start': baseline_start, 'end': baseline_end},
                    'comparison': {'start': comparison_start, 'end': comparison_end}
                },
                'change_statistics': {
                    'mean_change': change_stats.get(f'{index}_mean', 0),
                    'min_change': change_stats.get(f'{index}_min', 0),
                    'max_change': change_stats.get(f'{index}_max', 0),
                    'std_change': change_stats.get(f'{index}_stdDev', 0)
                },
                'area_analysis': {
                    'total_area_ha': total_area.getInfo() / 10000 if total_area else 0,
                    'increase_area_ha': increase_area_sum.getInfo() / 10000 if increase_area_sum else 0,
                    'decrease_area_ha': decrease_area_sum.getInfo() / 10000 if decrease_area_sum else 0,
                    'change_threshold': change_threshold
                },
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"Failed to perform change detection: {str(e)}")
            return {
                'status': 'error',
                'message': f'Change detection failed: {str(e)}',
                'timestamp': datetime.now().isoformat()
            }
    
    def _dict_to_ee_geometry(self, geometry_dict: Dict[str, Any]) -> ee.Geometry:
        """Convert GeoJSON geometry dictionary to Earth Engine geometry"""
        try:
            if geometry_dict.get('type') == 'Polygon':
                coords = geometry_dict['coordinates'][0]  # Exterior ring
                return ee.Geometry.Polygon(coords)
            elif geometry_dict.get('type') == 'Point':
                coords = geometry_dict['coordinates']
                return ee.Geometry.Point(coords)
            elif geometry_dict.get('type') == 'MultiPolygon':
                # Take first polygon for simplicity
                coords = geometry_dict['coordinates'][0][0]
                return ee.Geometry.Polygon(coords)
            else:
                # Default to a small rectangle if geometry is invalid
                return ee.Geometry.Rectangle([-1, -1, 1, 1])
        except Exception as e:
            self.logger.warning(f"Invalid geometry, using default: {str(e)}")
            return ee.Geometry.Rectangle([-1, -1, 1, 1])
    
    def _has_cloud_masking(self, collection_id: str) -> bool:
        """Check if collection supports cloud masking"""
        return collection_id in self.quality_bands
    
    def _apply_cloud_mask(self, collection: ee.ImageCollection, 
                         collection_id: str, cloud_threshold: float) -> ee.ImageCollection:
        """Apply cloud masking to image collection"""
        quality_band = self.quality_bands.get(collection_id)
        if not quality_band:
            return collection
        
        def mask_clouds(image):
            if 'S2' in collection_id:
                # Sentinel-2 cloud masking
                qa = image.select(quality_band)
                cloud_bit_mask = 1 << 10
                cirrus_bit_mask = 1 << 11
                mask = qa.bitwiseAnd(cloud_bit_mask).eq(0).And(
                    qa.bitwiseAnd(cirrus_bit_mask).eq(0)
                )
                return image.updateMask(mask)
            else:
                # Landsat cloud masking
                qa = image.select(quality_band)
                cloud_mask = qa.bitwiseAnd(1 << 3).eq(0)  # Cloud bit
                cloud_shadow_mask = qa.bitwiseAnd(1 << 4).eq(0)  # Cloud shadow bit
                mask = cloud_mask.And(cloud_shadow_mask)
                return image.updateMask(mask)
        
        return collection.map(mask_clouds)
    
    def _calculate_vegetation_indices(self, collection: ee.ImageCollection,
                                    collection_id: str, indices: List[str]) -> ee.ImageCollection:
        """Calculate vegetation indices for image collection"""
        band_mapping = self.band_mappings.get(collection_id, {})
        
        def add_indices(image):
            result_image = image
            
            for index_name in indices:
                if index_name not in self.vegetation_indices:
                    continue
                
                index_def = self.vegetation_indices[index_name]
                
                if index_name == 'NDVI':
                    nir = image.select(band_mapping.get('NIR', 'B8'))
                    red = image.select(band_mapping.get('RED', 'B4'))
                    ndvi = nir.subtract(red).divide(nir.add(red)).rename('NDVI')
                    result_image = result_image.addBands(ndvi)
                
                elif index_name == 'EVI':
                    nir = image.select(band_mapping.get('NIR', 'B8'))
                    red = image.select(band_mapping.get('RED', 'B4'))
                    blue = image.select(band_mapping.get('BLUE', 'B2'))
                    evi = nir.subtract(red).divide(
                        nir.add(red.multiply(6)).subtract(blue.multiply(7.5)).add(1)
                    ).multiply(2.5).rename('EVI')
                    result_image = result_image.addBands(evi)
                
                elif index_name == 'NDWI':
                    green = image.select(band_mapping.get('GREEN', 'B3'))
                    nir = image.select(band_mapping.get('NIR', 'B8'))
                    ndwi = green.subtract(nir).divide(green.add(nir)).rename('NDWI')
                    result_image = result_image.addBands(ndwi)
                
                elif index_name == 'SAVI':
                    nir = image.select(band_mapping.get('NIR', 'B8'))
                    red = image.select(band_mapping.get('RED', 'B4'))
                    L = 0.5  # Soil brightness correction factor
                    savi = nir.subtract(red).divide(
                        nir.add(red).add(L)
                    ).multiply(1 + L).rename('SAVI')
                    result_image = result_image.addBands(savi)
                
                elif index_name == 'NDMI':
                    nir = image.select(band_mapping.get('NIR', 'B8'))
                    swir1 = image.select(band_mapping.get('SWIR1', 'B11'))
                    ndmi = nir.subtract(swir1).divide(nir.add(swir1)).rename('NDMI')
                    result_image = result_image.addBands(ndmi)
            
            return result_image
        
        return collection.map(add_indices)
    
    async def _get_collection_info(self, collection: ee.ImageCollection,
                                 geometry: ee.Geometry) -> Dict[str, Any]:
        """Get information about image collection"""
        try:
            size = collection.size().getInfo()
            
            if size == 0:
                return {
                    'total_images': 0,
                    'cloud_coverage': None,
                    'date_range': None
                }
            
            # Get date range
            dates = collection.aggregate_array('system:time_start')
            first_date = ee.Date(dates.reduce(ee.Reducer.min()))
            last_date = ee.Date(dates.reduce(ee.Reducer.max()))
            
            # Calculate cloud coverage if available
            cloud_coverage = None
            try:
                if collection.first().propertyNames().contains('CLOUDY_PIXEL_PERCENTAGE').getInfo():
                    cloud_coverage = collection.aggregate_mean('CLOUDY_PIXEL_PERCENTAGE').getInfo()
                elif collection.first().propertyNames().contains('CLOUD_COVER').getInfo():
                    cloud_coverage = collection.aggregate_mean('CLOUD_COVER').getInfo()
            except:
                pass
            
            return {
                'total_images': size,
                'date_range': {
                    'start': first_date.format('YYYY-MM-dd').getInfo(),
                    'end': last_date.format('YYYY-MM-dd').getInfo()
                },
                'cloud_coverage_percent': cloud_coverage
            }
            
        except Exception as e:
            self.logger.error(f"Failed to get collection info: {str(e)}")
            return {'error': str(e)}
    
    async def _calculate_temporal_statistics(self, collection: ee.ImageCollection,
                                           geometry: ee.Geometry,
                                           indices: List[str]) -> Dict[str, Any]:
        """Calculate temporal statistics for vegetation indices"""
        stats = {}
        
        for index in indices:
            try:
                index_collection = collection.select([index])
                
                # Mean temporal profile
                temporal_mean = index_collection.mean().reduceRegion(
                    reducer=ee.Reducer.mean(),
                    geometry=geometry,
                    scale=30,
                    maxPixels=1e9
                ).get(index)
                
                # Standard deviation
                temporal_std = index_collection.reduce(ee.Reducer.stdDev()).reduceRegion(
                    reducer=ee.Reducer.mean(),
                    geometry=geometry,
                    scale=30,
                    maxPixels=1e9
                ).get(f'{index}_stdDev')
                
                # Min/Max
                temporal_min = index_collection.min().reduceRegion(
                    reducer=ee.Reducer.mean(),
                    geometry=geometry,
                    scale=30,
                    maxPixels=1e9
                ).get(index)
                
                temporal_max = index_collection.max().reduceRegion(
                    reducer=ee.Reducer.mean(),
                    geometry=geometry,
                    scale=30,
                    maxPixels=1e9
                ).get(index)
                
                stats[index] = {
                    'temporal_mean': temporal_mean.getInfo() if temporal_mean else None,
                    'temporal_std': temporal_std.getInfo() if temporal_std else None,
                    'temporal_min': temporal_min.getInfo() if temporal_min else None,
                    'temporal_max': temporal_max.getInfo() if temporal_max else None
                }
                
            except Exception as e:
                self.logger.error(f"Failed to calculate temporal stats for {index}: {str(e)}")
                stats[index] = {'error': str(e)}
        
        return stats
    
    async def _calculate_spatial_statistics(self, collection: ee.ImageCollection,
                                          geometry: ee.Geometry,
                                          indices: List[str]) -> Dict[str, Any]:
        """Calculate spatial statistics for vegetation indices"""
        stats = {}
        
        # Use temporal mean for spatial analysis
        mean_image = collection.mean()
        
        for index in indices:
            try:
                index_band = mean_image.select([index])
                
                # Spatial statistics
                spatial_stats = index_band.reduceRegion(
                    reducer=ee.Reducer.minMax().combine(
                        ee.Reducer.mean(), sharedInputs=True
                    ).combine(
                        ee.Reducer.stdDev(), sharedInputs=True
                    ).combine(
                        ee.Reducer.percentile([25, 75]), sharedInputs=True
                    ),
                    geometry=geometry,
                    scale=30,
                    maxPixels=1e9
                ).getInfo()
                
                stats[index] = {
                    'spatial_mean': spatial_stats.get(f'{index}_mean'),
                    'spatial_min': spatial_stats.get(f'{index}_min'),
                    'spatial_max': spatial_stats.get(f'{index}_max'),
                    'spatial_std': spatial_stats.get(f'{index}_stdDev'),
                    'spatial_p25': spatial_stats.get(f'{index}_p25'),
                    'spatial_p75': spatial_stats.get(f'{index}_p75')
                }
                
            except Exception as e:
                self.logger.error(f"Failed to calculate spatial stats for {index}: {str(e)}")
                stats[index] = {'error': str(e)}
        
        return stats
    
    async def _extract_indices_data(self, collection: ee.ImageCollection,
                                  geometry: ee.Geometry) -> Dict[str, Any]:
        """Extract vegetation indices data from collection"""
        try:
            # Get available bands (indices)
            sample_image = collection.first()
            band_names = sample_image.bandNames().getInfo()
            
            # Filter to vegetation indices only
            index_bands = [band for band in band_names if band in self.vegetation_indices]
            
            if not index_bands:
                return {'error': 'No vegetation indices found in collection'}
            
            # Calculate statistics for each index
            indices_data = {}
            for index in index_bands:
                index_collection = collection.select([index])
                
                # Basic statistics
                stats = index_collection.reduce(
                    ee.Reducer.mean().combine(ee.Reducer.stdDev(), sharedInputs=True)
                ).reduceRegion(
                    reducer=ee.Reducer.mean(),
                    geometry=geometry,
                    scale=30,
                    maxPixels=1e9
                ).getInfo()
                
                indices_data[index] = {
                    'mean': stats.get(f'{index}_mean'),
                    'std': stats.get(f'{index}_stdDev'),
                    'valid_range': self.vegetation_indices[index].valid_range,
                    'description': self.vegetation_indices[index].description
                }
            
            return indices_data
            
        except Exception as e:
            self.logger.error(f"Failed to extract indices data: {str(e)}")
            return {'error': str(e)}
    
    def get_service_status(self) -> Dict[str, Any]:
        """Get service status and capabilities"""
        return {
            'earth_engine_initialized': self.ee_config.initialized,
            'available_collections': self.ee_config.get_available_collections(),
            'vegetation_indices': list(self.vegetation_indices.keys()),
            'supported_satellites': list(self.band_mappings.keys()),
            'climate_collections': list(self.ee_config.climate_collections.keys())
        }