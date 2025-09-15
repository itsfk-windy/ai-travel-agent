import os
from typing import Optional

import serpapi
from langchain.pydantic_v1 import BaseModel, Field
from langchain_core.tools import tool


class AttractionsInput(BaseModel):
    location: str = Field(description='Location/city name to find attractions (e.g. "Paris", "Tokyo", "New York")')
    language: Optional[str] = Field('en', description='Language for the search results (e.g. "en" for English)')
    country: Optional[str] = Field('us', description='Country code for the search (e.g. "us", "fr", "jp")')


class AttractionsInputSchema(BaseModel):
    params: AttractionsInput


@tool(args_schema=AttractionsInputSchema)
def attractions_finder(params: AttractionsInput):
    '''
    Find top attractions and sights in a specific city using Google search.

    Returns:
        dict: Top sights and attractions in the specified location.
    '''

    params_dict = {
        'api_key': os.environ.get('SERPAPI_API_KEY'),
        'engine': 'google',
        'q': f'Top sights in {params.location}',
        'hl': 'en',
        'gl': 'us',
    }

    try:
        search = serpapi.search(params_dict)
        if 'top_sights' in search.data:
            attractions = search.data['top_sights']['sights']
            # Format attractions to include more details and preserve all original data
            formatted_attractions = []
            for attraction in attractions:
                # Keep all original properties and ensure thumbnail is preserved
                formatted_attraction = {
                    'name': attraction.get('title', ''),
                    'description': attraction.get('description', ''),
                    'rating': attraction.get('rating', 'Not rated'),
                    'reviews': attraction.get('reviews', 'No reviews'),
                    'price': attraction.get('price', 'Price not available'),
                    'extracted_price': attraction.get('extracted_price', None),
                    'thumbnail': attraction.get('thumbnail', ''),  # Keep the thumbnail URL
                    'image': attraction.get('thumbnail', '')  # Add image field for consistency
                }
                formatted_attractions.append(formatted_attraction)
            return formatted_attractions[:10]  # Return top 10 attractions
        else:
            return {"error": "No attractions found for this location"}
    except Exception as e:
        return {"error": str(e)} 