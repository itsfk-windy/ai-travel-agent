import os
from typing import Optional

import serpapi
from langchain.pydantic_v1 import BaseModel, Field
from langchain_core.tools import tool


class MichelinRestaurantsInput(BaseModel):
    location: str = Field(description='Location/city name to find Michelin restaurants (e.g. "Paris", "Tokyo", "New York")')
    language: Optional[str] = Field('en', description='Language for the search results (e.g. "en" for English)')
    country: Optional[str] = Field('us', description='Country code for the search (e.g. "us", "fr", "jp")')


class MichelinRestaurantsInputSchema(BaseModel):
    params: MichelinRestaurantsInput


@tool(args_schema=MichelinRestaurantsInputSchema)
def michelin_restaurants_finder(params: MichelinRestaurantsInput):
    '''
    Find Michelin-starred restaurants in a specific city using Google search.

    Returns:
        dict: Michelin-starred restaurants in the specified location.
    '''

    params_dict = {
        'api_key': os.environ.get('SERPAPI_API_KEY'),
        'engine': 'google',
        'q': f'Michelin restaurants in {params.location}',
        'hl': 'en',
        'gl': 'us',
    }

    try:
        search = serpapi.search(params_dict)
        if 'organic_results' in search.data:
            results = search.data['organic_results']
            # Format restaurants to include more details
            formatted_restaurants = []
            for result in results:
                # Extract restaurant information from the search results
                formatted_restaurant = {
                    'name': result.get('title', ''),
                    'description': result.get('snippet', ''),
                    'link': result.get('link', ''),
                    'position': result.get('position', 0)
                }
                formatted_restaurants.append(formatted_restaurant)
            return formatted_restaurants[:10]  # Return top 10 results
        else:
            return {"error": "No Michelin restaurants found for this location"}
    except Exception as e:
        return {"error": str(e)} 