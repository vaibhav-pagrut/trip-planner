import requests
import json
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from django.conf import settings
import os

def initialize_groq():
    """Initialize the Groq AI client configuration."""
    return {
        "api_key": getattr(settings, 'GROQ_API_KEY', None) or os.environ.get('GROQ_API_KEY') or os.environ.get('OPENAI_API_KEY'),
        "model": getattr(settings, 'GROQ_MODEL_NAME', None) or os.environ.get('GROQ_MODEL_NAME') or getattr(settings, 'OPENAI_MODEL', None) or os.environ.get('OPENAI_MODEL'),
        "url": getattr(settings, 'GROQ_API_URL', None) or os.environ.get('GROQ_API_URL') or os.environ.get('GROQ_API_URL'),
        # Also include OpenAI defaults (used when key looks like an OpenAI key)
        "openai_url": getattr(settings, 'OPENAI_API_URL', None) or os.environ.get('OPENAI_API_URL', 'https://api.openai.com/v1/chat/completions'),
        "openai_model": getattr(settings, 'OPENAI_MODEL', None) or os.environ.get('OPENAI_MODEL')
    }

def generate_trip_plan(destination, duration, activities, companions, start_date, origin_location=None, transportation_mode=None):
    """Generate a personalized trip plan using Groq AI."""
    config = initialize_groq()
    
    # Format date for display
    from datetime import datetime, timedelta
    start = datetime.strptime(start_date, '%Y-%m-%d')
    end = start + timedelta(days=duration-1)
    end_date = end.strftime('%Y-%m-%d')
    
    # Add travel information to prompt if provided
    travel_info = ""
    if origin_location and transportation_mode:
        travel_info = f"""
        Travel Information:
        - Starting from: {origin_location}
        - Transportation mode: {transportation_mode}
        """
    
    # Create a detailed prompt for Groq
    prompt = f"""
    Create a personalized {duration}-day trip itinerary for {destination} from {start_date} to {end_date}.
    This is for a {companions} trip focusing on these activities: {activities}.
    
    {travel_info}
    
    Please include:
    1. A brief introduction to {destination} highlighting why it's perfect for this type of trip
    2. A day-by-day itinerary with clear Morning, Afternoon, and Evening sections for each day
    3. At least 3 specific attraction recommendations with brief descriptions
    4. 2-3 restaurant recommendations that match the traveler's interests
    5. 1-2 insider tips that most tourists might not know about
    
    COST ESTIMATION SECTION:
    {f"6. Detailed travel cost from {origin_location} to {destination} via {transportation_mode}, including:" if origin_location and transportation_mode else ""}
       {f"- Ticket prices for {transportation_mode} (round trip)" if origin_location and transportation_mode else ""}
       {f"- Any additional transportation costs (airport transfers, taxis, etc.)" if origin_location and transportation_mode else ""}
    
    7. Estimated daily expenses breakdown:
       - Accommodations (options for budget, mid-range, and luxury)
       - Food (average cost per meal and daily total)
       - Activities and attractions (entrance fees, tours, etc.)
       - Local transportation
       - Miscellaneous expenses
    
    8. Total estimated budget range for the entire trip
    
    Format the response in HTML with the following structure:
    - Use <h1> for the main title
    - Use <h2> for day headers like "Day 1" and section headers
    - Use <h3> for subsections
    - Use <p> for paragraphs
    - Use <ul> or <ol> for lists
    - Each day should have clear Morning, Afternoon, and Evening sections
    - Format restaurant names in bold
    - Prefix insider tips with "Tip: " for easy identification
    - Include a "Cost Estimation" section with detailed breakdown of expenses
    - Use <div class="cost-estimation"> to wrap the cost estimation section
    
    IMPORTANT: Make sure the content is detailed, specific to {destination}, and matches the travel preferences.
    If origin location and transportation mode are provided, include realistic cost estimations for travel between {origin_location} and {destination}.
    """
    
    # Prepare the request payload for Groq API
    headers = {
        "Authorization": f"Bearer {config['api_key']}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": config['model'],
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "max_tokens": 4000,
        "temperature": 0.7
    }
    
    # Generate content with timeout handling using ThreadPoolExecutor
    def call_api():
        try:
            # Validate API key presence
            if not config.get('api_key'):
                raise Exception('Groq API key not configured. Set GROQ_API_KEY in settings or environment.')

            # Determine provider: if key looks like an OpenAI key (starts with sk-), use OpenAI endpoint
            provider = 'groq'
            api_url = config.get('url')
            if config.get('api_key', '').startswith('sk-'):
                provider = 'openai'
                api_url = config.get('openai_url')
                # If an explicit openai model is set, use it
                if config.get('openai_model'):
                    payload['model'] = config.get('openai_model')

            response = requests.post(
                api_url,
                headers=headers,
                json=payload,
                timeout=40
            )
            # Provide clearer errors for unauthorized access
            if response.status_code == 401:
                # include response text for debugging but keep message concise
                raise Exception('Unauthorized: AI API key is invalid or has insufficient permissions for the configured provider.')

            try:
                response.raise_for_status()
            except requests.exceptions.HTTPError as http_err:
                # Surface API error details
                body = ''
                try:
                    body = response.text
                except Exception:
                    pass
                raise Exception(f'Groq API request failed: {response.status_code} {body}') from http_err

            result = response.json()
            # Responses from both Groq and OpenAI follow the chat completions structure
            if isinstance(result, dict) and 'choices' in result and len(result['choices']) > 0:
                # Support both OpenAI and Groq message structure
                choice = result['choices'][0]
                if 'message' in choice and isinstance(choice['message'], dict) and 'content' in choice['message']:
                    return choice['message']['content']
                # Some providers may return 'text' or 'delta' structures
                if 'text' in choice:
                    return choice['text']
                # Fallback: stringify the choice
                return json.dumps(choice)
            else:
                raise Exception("No response content received from Groq API")
                
        except requests.exceptions.RequestException as e:
            print(f"Error calling Groq API: {str(e)}")
            raise
        except Exception as e:
            print(f"Error processing Groq API response: {str(e)}")
            raise
    # Set a timeout for API call - 40 seconds. Provide a robust fallback when API fails.
    def _fallback_response():
        # Minimal HTML fallback itinerary so the app continues working without AI
        days = max(1, int(duration))
        intro = f"<h1>Your {days}-day trip to {destination}</h1><p>Fallback itinerary generated locally because the AI service is unavailable.</p>"
        body = ""
        for d in range(1, days + 1):
            body += f"<h2>Day {d}</h2>"
            body += "<h3>Morning</h3><p>Explore local attractions and enjoy a leisurely breakfast.</p>"
            body += "<h3>Afternoon</h3><p>Visit a museum or popular landmark.</p>"
            body += "<h3>Evening</h3><p>Try a recommended local restaurant and relax.</p>"

        cost_section = "<div class=\"cost-estimation\"><h2>Cost Estimation</h2><ul><li>Accommodation: Budget/Mid/Luxury estimates vary</li><li>Food: Approx. $20-60 per day</li><li>Transport: Variable</li></ul></div>"
        return intro + body + cost_section

    with ThreadPoolExecutor() as executor:
        try:
            future = executor.submit(call_api)
            return future.result(timeout=45)
        except TimeoutError:
            print("Groq API call timed out after 45 seconds")
            return _fallback_response()
        except Exception as e:
            print(f"Error in generate_trip_plan: {str(e)}")
            # Return fallback instead of raising so the frontend shows a usable itinerary
            return _fallback_response()