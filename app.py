import os
from flask import Flask, request, jsonify, Response
from flask_cors import CORS
from geopy.geocoders import Nominatim
from geopy.distance import geodesic
import google.generativeai as genai
import requests
import re
import time

app = Flask(__name__)
CORS(app)

# --- Knowledge Base ---
CITY_DATA = {
    "mumbai": { "coords": (19.0760, 72.8777), "rules": { "cardboard": "Dry Waste. Must be clean, dry, and flattened.", "paper": "Dry Waste. Newspapers, books, and clean paper go into the dry waste bin.", "glass": "Dry Waste. Rinse glass bottles and jars.", "plastic": "Dry Waste. Only rigid plastics are recycled. Rinse and dry.", "metal": "Dry Waste. Rinse clean all food and drink cans.", "trash": "Reject/Inert Waste. E-waste requires special disposal." }},
    "chennai": { "coords": (13.0827, 80.2707), "rules": { "cardboard": "Dry Waste (Non-Biodegradable). Place in the Blue Bin.", "paper": "Dry Waste (Non-Biodegradable). Place clean paper in the Blue Bin.", "glass": "Dry Waste (Non-Biodegradable). Rinse glass items before placing in the Blue Bin.", "plastic": "Dry Waste (Non-Biodegradable). Rinse plastic bottles (#1, #2, #5) and place in the Blue Bin.", "metal": "Dry Waste (Non-Biodegradable). Rinse metal items before placing in the Blue Bin.", "trash": "This is Reject Waste. E-waste must be given to a designated e-waste handler." }},
    "kolkata": { "coords": (22.5726, 88.3639), "rules": { "cardboard": "Dry Waste. Place in the Blue Bin (Non-Biodegradable).", "paper": "Dry Waste. Place clean paper in the Blue Bin.", "glass": "Dry Waste. Place rinsed glass items in the Blue Bin.", "plastic": "Dry Waste. Rinse plastic bottles and containers.", "metal": "Dry Waste. Rinse metal items in the Blue Bin.", "trash": "Non-recyclable waste. E-waste and hazardous items must be disposed of separately." }},
    "pune": { "coords": (18.5204, 73.8567), "rules": { "cardboard": "Dry Waste. Segregate clean, dry, and flattened cardboard.", "paper": "Dry Waste. Segregate clean paper.", "glass": "Dry Waste. Segregate rinsed glass.", "plastic": "Dry Waste. Rinse plastic bottles and hard containers.", "metal": "Dry Waste. Segregate rinsed metals.", "trash": "Reject Waste. Sanitary waste must be wrapped and marked. E-waste has separate collection channels." }},
    "hyderabad": { "coords": (17.3850, 78.4867), "rules": { "cardboard": "Dry Waste. Please flatten boxes and place in your Blue Bin.", "paper": "Dry Waste. All clean and dry paper goes into the Blue Bin.", "glass": "Dry Waste. Rinse glass bottles/jars and place in the Blue Bin.", "plastic": "Dry Waste. Rinse and dry plastic bottles and hard containers.", "metal": "Dry Waste. Rinse clean all metal cans and place in the Blue Bin.", "trash": "Non-recyclable. E-waste must go to a collection center." }},
    "bengaluru": { "coords": (12.9716, 77.5946), "rules": { "cardboard": "Recyclable Dry Waste. Please flatten and keep dry.", "paper": "Recyclable Dry Waste.", "glass": "Recyclable Dry Waste. Rinse.", "plastic": "Recyclable Dry Waste. BBMP accepts clean and dry plastics including bags and wrappers.", "metal": "Recyclable Dry Waste. Rinse.", "trash": "Reject Waste. Must be disposed of in your Sanitary or Reject Waste bag/bin." }},
    "delhi": { "coords": (28.7041, 77.1025), "rules": { "cardboard": "Recyclable Dry Waste. Place in the Blue Bin.", "paper": "Recyclable Dry Waste. Place in the Blue Bin.", "glass": "Recyclable Dry Waste. Place in the Blue Bin.", "plastic": "Recyclable Dry Waste. Place rinsed plastic bottles in the Blue Bin.", "metal": "Recyclable Dry Waste. Place in the Blue Bin.", "trash": "Domestic Hazardous/Non-recyclable Waste. Must be placed in the Black Bin." }}
}
HAZARDOUS_INFO = { "metal": "Safety Warning: Be careful with sharp edges. If the metal item contains batteries or is electronic waste, it requires special disposal.", "glass": "Safety Warning: Broken glass is a physical hazard. Handle it carefully with gloves.", "plastic": "General Warning: Avoid burning any plastic as it can release toxic fumes.", "trash": "Safety Warning: This category can include hazardous items. Batteries and electronics must be disposed of at designated e-waste collection centers.", "cardboard": "Safety Warning: Clean cardboard is recyclable. However, cardboard contaminated with chemicals, grease, or food is considered hazardous or trash and cannot be recycled.", "paper": "No specific safety concerns. Keep it dry and clean before disposal." }
CLARIFICATION_QUESTIONS = { "plastic": { "question": "What type of plastic item is this?", "options": ["Bottle/Container", "Plastic Bag", "Food Packaging", "Disposable Cup/Plate"] }, "metal": { "question": "The classifier detected 'Metal', but I'm not very confident. To be sure, is this item a battery or e-waste?", "options": ["Yes, it's a battery/e-waste", "No, it's a regular metal item"] }, "glass": { "question": "What type of glass item is this?", "options": ["Bottle", "Jar", "Drinking Glass", "Window/Mirror Glass"] }, "trash": { "question": "The classifier detected 'Trash', but I'm not very confident. To be sure, is this item a battery or e-waste?", "options": ["Yes, it's a battery/e-waste", "No, it's regular trash"] }, "paper": {"question": "The classifier detected 'Paper', but I'm not very confident. Could this item actually be a battery or other e-waste?", "options": ["Yes, it's a battery/e-waste", "No, it's a regular paper item"]} }
KNOWLEDGE_BASE = f"City Rules: {str(CITY_DATA)}\nHazard Info: {str(HAZARDOUS_INFO)}"

# Configure Gemini AI
genai.configure(api_key="YOUR_GEMINI_API_KEY")
model = genai.GenerativeModel('gemma-3-4b-it')

# --- Tool Functions ---
def hazardous_waste_lookup(category: str) -> str:
    return HAZARDOUS_INFO.get(category.lower(), f"No specific safety info for '{category}'. Follow general safety.")

def get_closest_city_rules(user_coords):
    closest_city = None
    min_distance = float('inf')
    for city_name, city_data in CITY_DATA.items():
        distance = geodesic(user_coords, city_data["coords"]).km
        if distance < min_distance:
            min_distance = distance
            closest_city = city_name
    return closest_city, CITY_DATA[closest_city]["rules"] if closest_city else ({}, None)

def get_city_from_coordinates(latitude, longitude):
    try:
        geolocator = Nominatim(user_agent="waste_management_app", timeout=10)
        location = geolocator.reverse((latitude, longitude), exactly_one=True, language="en")
        if location and location.raw.get('address'):
            address = location.raw['address']
            city_name = address.get('city') or address.get('town') or address.get('village') or address.get('suburb')
            return city_name.lower() if city_name else "unknown"
    except Exception as e:
        print(f"Geocoding error: {e}")
    return "unknown"

def should_ask_clarification(category, confidence):
    if category.lower() in CLARIFICATION_QUESTIONS:
        if confidence < 0.8 or category.lower() in ["plastic", "metal", "trash", "paper"]:
            return True
    return False

# --- GEOLOCATION TOOL with 100km Radius ---
OVERPASS_URL = "https://overpass-api.de/api/interpreter"

def find_nearby_recycling_centers_osm(latitude, longitude, item_category):
    """
    Finds nearby recycling facilities using OSM Overpass API.
    Radius set to 100km with adjusted timeouts.
    """
    radius_meters = 70000  # 70km radius

    user_coords = (latitude, longitude)
    item_category_lower = item_category.lower()

    # Build optimized query based on item type (server timeout now 45s)
    if any(term in item_category_lower for term in ["trash", "battery", "electronic", "e-waste"]):
        query = f"""
[out:json][timeout:45];
(
  node(around:{radius_meters},{latitude},{longitude})[amenity=recycling][recycling:batteries=yes];
  node(around:{radius_meters},{latitude},{longitude})[amenity=recycling][recycling:electronics=yes];
  node(around:{radius_meters},{latitude},{longitude})["waste"="electronics"];
  node(around:{radius_meters},{latitude},{longitude})["waste"="batteries"];
  node(around:{radius_meters},{latitude},{longitude})["waste"="hazardous"];
  way(around:{radius_meters},{latitude},{longitude})[amenity=recycling][recycling:batteries=yes];
  way(around:{radius_meters},{latitude},{longitude})[amenity=recycling][recycling:electronics=yes];
);
out center;
"""
    else:
        query = f"""
[out:json][timeout:45];
(
  node(around:{radius_meters},{latitude},{longitude})[amenity=recycling];
  node(around:{radius_meters},{latitude},{longitude})[recycling_type=centre];
  node(around:{radius_meters},{latitude},{longitude})[amenity=waste_disposal];
  node(around:{radius_meters},{latitude},{longitude})[amenity=waste_transfer_station];
  way(around:{radius_meters},{latitude},{longitude})[amenity=recycling];
  way(around:{radius_meters},{latitude},{longitude})[recycling_type=centre];
);
out center;
"""

    headers = {
        'User-Agent': 'WasteManagementApp/2.2 (100km Radius Search)', # Updated User-Agent
        'Accept': 'application/json',
        'Accept-Encoding': 'gzip, deflate'
    }

    try:
        print(f"🌍 Querying Overpass API for '{item_category}' near ({latitude:.4f}, {longitude:.4f}) within {int(radius_meters/1000)}km...")

        response = requests.post(
            OVERPASS_URL,
            data=query.encode('utf-8'),
            headers=headers,
            timeout=50 # Client waits up to 50 seconds
        )

        if response.status_code == 429:
            print("⚠️ Rate limited by Overpass API")
            return f"\n📍 **Nearby Facilities (within {int(radius_meters/1000)}km):**\n\n⚠️ The mapping service is busy. Please try again in a moment.\n\n**Tip:** Search online for 'recycling centers near me' or contact your local municipal corporation."

        if response.status_code == 504:
            print("⚠️ Overpass API server timeout")
            return f"\n📍 **Nearby Facilities (within {int(radius_meters/1000)}km):**\n\n⚠️ The search took too long on the server (over 45s). Try searching a smaller area or try again later.\n\n**Tip:** Contact your local waste management department for facility locations."

        response.raise_for_status()
        data = response.json()
        elements = data.get('elements', [])
        print(f"✅ Found {len(elements)} potential facilities in {int(radius_meters/1000)}km radius")

        places = {}
        for element in elements:
            tags = element.get('tags', {})
            name = tags.get('name') or tags.get('operator') or 'Recycling/Waste Facility'
            if element['type'] == 'node':
                place_coords = (element['lat'], element['lon'])
            elif 'center' in element:
                place_coords = (element['center']['lat'], element['center']['lon'])
            else: continue
            distance = round(geodesic(user_coords, place_coords).km, 1)

            key = f"{place_coords[0]:.5f},{place_coords[1]:.5f}"
            if key not in places or places[key]['distance_km'] > distance:
                 places[key] = {"name": name, "distance_km": distance, "lat": place_coords[0], "lon": place_coords[1]}

        if not places:
            print(f"❌ No facilities found in OSM data within {int(radius_meters/1000)}km")
            city_name = get_city_from_coordinates(latitude, longitude)
            
            # --- *** THIS IS THE CORRECTED FALLBACK LINK *** ---
            search_query = f"{item_category} recycling near me"
            google_maps_search_link = f"https://www.google.com/maps?q={latitude},{longitude}&q={search_query.replace(' ', '+')}"

            return (
                f"\n📍 **Nearby Facilities (within {int(radius_meters/1000)}km):**\n\n"
                f"⚠️ No specific facilities were found in our OpenStreetMap database for {city_name.title()}.\n\n"
                f"Don't worry! You can search Google Maps directly for '{search_query}' using this link:\n\n"
                f"[📱 **Search Google Maps for '{search_query}'**]({google_maps_search_link})"
            )

        sorted_places = sorted(places.values(), key=lambda p: p['distance_km'])
        output_lines = [f"\n📍 **Nearby Recycling Facilities ({len(sorted_places)} found within {int(radius_meters/1000)}km):**\n"]
        for i, place in enumerate(sorted_places[:5], 1):
            
            # --- *** THIS IS THE CORRECTED MAIN LINK *** ---
            map_link = f"https://www.google.com/maps?q={place['lat']},{place['lon']}"
            
            output_lines.append(f"{i}. **{place['name']}**")
            output_lines.append(f"   📏 Distance: ~{place['distance_km']} km")
            output_lines.append(f"   [📱 Open in Maps]({map_link})\n")
        output_lines.append("\n💡 **Tip:** Call ahead to confirm they accept your specific item type.")
        result = "\n".join(output_lines)
        print(f"✅ Successfully formatted {len(sorted_places)} facilities")
        return result

    except requests.exceptions.Timeout:
        print("❌ Request timeout (client-side)")
        return f"\n📍 **Nearby Facilities (within {int(radius_meters/1000)}km):**\n\n⚠️ Connection timeout. The mapping service took too long to respond (over 50s).\n\n**Try:** Searching 'recycling centers near me' on Google Maps"
    except requests.exceptions.RequestException as e:
        print(f"❌ Request error: {str(e)[:100]}")
        return f"\n📍 **Nearby Facilities (within {int(radius_meters/1000)}km):**\n\n⚠️ Could not connect to the mapping service.\n\n**Try:** Check your internet connection or search online for local recycling centers"
    except Exception as e:
        print(f"❌ Unexpected error: {str(e)[:100]}")
        return f"\n📍 **Nearby Facilities (within {int(radius_meters/1000)}km):**\n\n⚠️ An error occurred while searching for facilities.\n\n**Tip:** Contact your local municipal corporation for recycling center locations"


# --- AI Generation Functions ---
def stream_ai_guidance(prompt):
    try:
        response = model.generate_content(prompt, stream=True)
        for chunk in response:
            if chunk.parts:
                yield chunk.text
            else:
                # Chunk has no parts, but not an error, just skip it
                pass
    except Exception as e:
        print(f"AI streaming error: {e}")
        if "safety" in str(e).lower() or "blocked" in str(e).lower():
            yield " [My apologies, I cannot provide guidance on that specific item.]"
        else:
            yield " [Sorry, an error occurred while generating the response.] "

# --- Context Extraction for Chat ---
def extract_context_from_first_message(first_message):
    match_image = re.search(r"My item is a (.*)\. Its classification confidence is (.*)%\. My location is at latitude (.*) and longitude (.*)\.", first_message)
    if match_image:
        category, confidence, lat, lon = match_image.groups()
        user_coords = (float(lat), float(lon))
        city_name, local_rules = get_closest_city_rules(user_coords)
        hazard_info = HAZARDOUS_INFO.get(category.lower(), "No specific safety concerns.")
        local_rule = local_rules.get(category.lower(), f"General {category} disposal guidelines.")
        return { "type": "image", "category": category, "confidence": confidence, "city": city_name, "hazard_info": hazard_info, "local_rule": local_rule, "latitude": lat, "longitude": lon }

    match_text = re.search(r"My query is about (.*)\. My location is at latitude (.*) and longitude (.*)\.", first_message)
    if match_text:
        category, lat, lon = match_text.groups()
        user_coords = (float(lat), float(lon))
        city_name, local_rules = get_closest_city_rules(user_coords)
        query_lower = category.lower()
        inferred_cat = "trash"
        for cat_name in HAZARDOUS_INFO.keys():
            if cat_name in query_lower:
                inferred_cat = cat_name; break
        hazard_info = HAZARDOUS_INFO.get(inferred_cat, "No specific safety concerns.")
        local_rule = local_rules.get(inferred_cat, f"General disposal guidelines.")
        return { "type": "text", "category": category, "confidence": "100", "city": city_name, "hazard_info": hazard_info, "local_rule": local_rule, "latitude": lat, "longitude": lon }
    return None

# --- API Endpoints ---
@app.route('/get-guidance', methods=['POST'])
def get_guidance():
    try:
        data = request.json
        category = data.get('category', '').lower()
        confidence = float(data.get('confidence', 0))
        latitude = float(data.get('latitude'))
        longitude = float(data.get('longitude'))
        user_coords = (latitude, longitude)

        # --- MODIFIED LOGIC ---
        # 1. Check for clarification first. This is the only JSON response.
        if should_ask_clarification(category, confidence):
            if category in CLARIFICATION_QUESTIONS:
                   return jsonify({ "status": "clarification_needed", **CLARIFICATION_QUESTIONS[category] })

        # 2. If no clarification, build the prompt and STREAM the response
        rule_city, local_rules = get_closest_city_rules(user_coords)
        hazard_info = hazardous_waste_lookup(category)
        local_rule = local_rules.get(category, f"General {category} disposal guidelines.")

        print(f"🔍 Finding facilities for {category} near {latitude:.4f}, {longitude:.4f}")
        nearby_centers = find_nearby_recycling_centers_osm(latitude, longitude, category)
        print(f"📋 Facilities result length: {len(nearby_centers)} chars")

        prompt = f"""
        A user has an item classified as '{category}'.
        CONTEXT:
        - Safety Info: "{hazard_info}"
        - Local Rule for {rule_city.title()}: "{local_rule}"
        - Nearby Facilities: "{nearby_centers}"

        INSTRUCTIONS:
        Synthesize a helpful, friendly paragraph of guidance.
        1. Start with the local disposal rule and safety information.
        2. Then include the "Nearby Facilities" section exactly as provided, preserving all formatting and links. If facilities were found, celebrate that. If not, acknowledge it and include the tips provided.
        3. Keep your tone helpful and encouraging.

        Provide ONLY the final guidance text.
        """
        # Return a streaming response instead of JSON
        return Response(stream_ai_guidance(prompt), mimetype='text/plain')
    
    except Exception as e:
        print(f"Error in /get-guidance: {e}")
        # Send error as JSON so frontend can parse it
        return jsonify({ "status": "error", "message": "Failed to generate guidance" }), 500

@app.route('/get-final-guidance', methods=['POST'])
def get_final_guidance():
    try:
        data = request.json
        original_category = data.get('original_category', '').lower()
        clarification = data.get('clarification', '')
        latitude = float(data.get('latitude'))
        longitude = float(data.get('longitude'))
        user_coords = (latitude, longitude)

        final_category = original_category
        if "battery" in clarification.lower() or "e-waste" in clarification.lower() or "electronic" in clarification.lower(): final_category = "trash"
        elif "bottle" in clarification.lower() or "container" in clarification.lower(): final_category = "plastic"

        rule_city, local_rules = get_closest_city_rules(user_coords)
        hazard_info = hazardous_waste_lookup(final_category)
        local_rule = local_rules.get(final_category, f"General {final_category} disposal guidelines.")
        nearby_centers = find_nearby_recycling_centers_osm(latitude, longitude, final_category)

        prompt = f"""
        A user has clarified their item is '{clarification}'. The final category is '{final_category}'.
        CONTEXT:
        - Safety Info: "{hazard_info}"
        - Local Rule for {rule_city.title()}: "{local_rule}"
        - Nearby Facilities: "{nearby_centers}"

        INSTRUCTIONS:
        Synthesize a helpful, safety-focused paragraph.
        1. Address their specific item type based on the clarification.
        2. Include the local rule and safety information.
        3. Then include the "Nearby Facilities" section exactly as provided, preserving all formatting and links. If facilities were found, celebrate that. If not, acknowledge it and include the tips provided.

        Provide ONLY the final guidance text.
        """
        # Return a streaming response instead of JSON
        return Response(stream_ai_guidance(prompt), mimetype='text/plain')
    
    except Exception as e:
        print(f"Error in /get-final-guidance: {e}")
        # Send error as JSON. Frontend streaming handler will catch this as a non-stream
        return jsonify({ "status": "error", "message": "Failed to generate final guidance" }), 500

@app.route('/get-guidance-from-text', methods=['POST'])
def get_guidance_from_text():
    try:
        data = request.json
        query = data.get('query')
        lat = data.get('latitude')
        lon = data.get('longitude')
        if not query or not lat or not lon: return Response("Missing query or location data.", status=400)
        user_coords = (lat, lon)
        rule_city, _ = get_closest_city_rules(user_coords)
        query_lower = query.lower()
        temp_category = "trash"
        if "paper" in query_lower or "cardboard" in query_lower: temp_category = "paper"
        elif "glass" in query_lower: temp_category = "glass"
        elif "plastic" in query_lower: temp_category = "plastic"
        elif "metal" in query_lower: temp_category = "metal"
        nearby_centers = find_nearby_recycling_centers_osm(lat, lon, temp_category)
        final_prompt = f"""
        You are an expert waste management assistant. Analyze the user's question and provide helpful, accurate guidance.

        USER'S QUESTION: "{query}"
        USER'S LOCATION: {rule_city.title()}
        NEARBY FACILITIES: "{nearby_centers}"
        KNOWLEDGE BASE: {KNOWLEDGE_BASE}

        INSTRUCTIONS:
        1. Identify the waste item and provide relevant disposal guidelines.
        2. Include safety information if applicable.
        3. Reference the local rules for {rule_city.title()}.
        4. Include the "Nearby Facilities" section exactly as provided, preserving all formatting and links. If facilities were found, celebrate that. If not, acknowledge it and include the tips provided.
        5. Keep your response friendly, clear, and actionable.

        Provide ONLY the final guidance text.
        """
        return Response(stream_ai_guidance(final_prompt), mimetype='text/plain')
    except Exception as e:
        print(f"Error in /get-guidance-from-text: {e}")
        return jsonify({ "status": "error", "message": "Failed to generate text guidance" }), 500


@app.route('/chat', methods=['POST'])
def chat():
    try:
        data = request.json
        chat_history = data.get('chat_history', [])
        if not chat_history: return jsonify({ "status": "error", "response": "No chat history provided" }), 400
        conversation = [{'role': 'user' if msg['role'] == 'user' else 'model', 'parts': [msg['content']]} for msg in chat_history]
        context = extract_context_from_first_message(chat_history[0]['content']) if chat_history else None
        system_prompt = "You are an expert AI waste management advisor. Be helpful, friendly, and accurate."
        if context:
            system_prompt = f"""
            You are an expert AI waste management advisor.
            Initial context:
            - Item: {context['category']} | Location: {context['city'].title()} | Rule: {context['local_rule']} | Safety: {context['hazard_info']}
            Use this context to answer follow-up questions accurately and helpfully. Do NOT try to look up facilities again.
            """
        chat_session = model.start_chat(history=conversation[:-1])
        last_user_message = conversation[-1]['parts'][0]
        final_prompt = f"{system_prompt}\n\nUser's message: {last_user_message}"
        response = chat_session.send_message(final_prompt)
        if not response.parts:
            print("Chat Response was empty or blocked.")
            return jsonify({ "status": "error", "response": "Sorry, I cannot respond to that topic." }), 500
        return jsonify({ "status": "success", "response": response.text })
    except Exception as e:
        print(f"Error in chat endpoint: {e}")
        return jsonify({ "status": "error", "response": "Sorry, something went wrong during the chat." }), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)