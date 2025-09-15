import os
from typing import Optional, List, Dict, Any

import serpapi
from langchain.pydantic_v1 import BaseModel, Field
from langchain_core.tools import tool


class TopRestaurantsInput(BaseModel):
    location: str = Field(description='Location/city name to find top restaurants (e.g. "Paris", "Tokyo", "New York")')
    language: Optional[str] = Field('en', description='Language for the search results (e.g. "en" for English)')
    country: Optional[str] = Field('us', description='Country code for the search (e.g. "us", "fr", "jp")')


class TopRestaurantsInputSchema(BaseModel):
    params: TopRestaurantsInput


@tool(args_schema=TopRestaurantsInputSchema)
def top_restaurants_finder(params: TopRestaurantsInput):
    '''
    Find top rated restaurants in a specific city using Google search.

    Returns:
        dict: Top rated restaurants in the specified location.
    '''

    params_dict = {
        'api_key': os.environ.get('SERPAPI_API_KEY'),
        'engine': 'google_maps',
        'q': f'restaurants in {params.location}',
        'hl': params.language,
        'gl': params.country,
        'type': 'search'
    }

    try:
        search = serpapi.search(params_dict)
        
        if 'local_results' in search.data and len(search.data['local_results']) > 0:
            # 直接使用SerpApi返回的结构化餐厅数据
            results = search.data['local_results']
            formatted_restaurants = []
            
            for restaurant in results[:5]:  # 只取前5个结果
                restaurant_info = {
                    'name': restaurant.get('title', ''),
                    'address': restaurant.get('address', ''),
                    'rating': restaurant.get('rating', ''),
                    'reviews': restaurant.get('reviews', ''),
                    'price': restaurant.get('price', ''),
                    'type': restaurant.get('type', ''),
                    'website': restaurant.get('website', ''),
                    'phone': restaurant.get('phone', ''),
                    'open_state': restaurant.get('open_state', ''),
                    'thumbnail': restaurant.get('thumbnail', '')
                }
                formatted_restaurants.append(restaurant_info)
            
            return formatted_restaurants
        else:
            return {"error": "No local results found in the search response"}
    except Exception as e:
        return {"error": f"An error occurred while searching for restaurants: {str(e)}"}


def _get_place_details(place_id: str) -> Dict[str, Any]:
    """Get more details about a place using its place_id"""
    params_dict = {
        'api_key': os.environ.get('SERPAPI_API_KEY'),
        'engine': 'google_maps',
        'place_id': place_id,
        'hl': 'en',
        'gl': 'us',
        'type': 'place'
    }
    
    try:
        search = serpapi.search(params_dict)
        print(f"Place details response: {search.data}")  # Debug print
        
        if 'place_results' in search.data:
            place_data = search.data['place_results']
            
            # Extract key information
            result = {
                'name': place_data.get('title', ''),
                'address': place_data.get('address', ''),
                'phone': place_data.get('phone', ''),
                'website': place_data.get('website', ''),
                'hours': place_data.get('working_hours', ''),
                'price_level': place_data.get('price_level', ''),
                'cuisine': place_data.get('type', ''),
                'description': place_data.get('description', ''),
                'image': place_data.get('photos', [{}])[0].get('image', '') if place_data.get('photos') else ''
            }
            
            return result
        else:
            print("No place results found")  # Debug print
            return {}
    except Exception as e:
        print(f"Error getting place details: {str(e)}")  # Debug print
        return {} 