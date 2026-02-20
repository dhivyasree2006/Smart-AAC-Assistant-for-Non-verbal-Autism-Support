import streamlit as st
import streamlit.components.v1 as components
import cv2
import numpy as np
import time
from collections import Counter
import io
from PIL import Image, ImageDraw, ImageFont
import requests
import os
from dotenv import load_dotenv
import json
import threading
import queue
from ultralytics import YOLO
import hashlib
import sqlite3
from datetime import datetime, timedelta
import re
from io import BytesIO
import random

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="AAC Assistant",
    page_icon="🧑‍🦽",
    layout="wide"
)

# Configuration
CONFIG = {
    'YOLO_MODEL_NAME': 'yolov8n.pt',
    'CONF_THRESHOLD': 0.45,
    'IOU_THRESHOLD': 0.45,
    'GPT_MODEL': 'gpt-4o-mini',
    'GPT_MIN_INTERVAL_SEC': 3.0,
    'MAX_DETECTIONS_DISPLAY': 10,
    'SESSION_TIMEOUT_HOURS': 24,
    'DATABASE_PATH': 'aac_users.db'
}

# Enhanced pictogram mapping
PICTOGRAM_MAP = {
    # People & Family
    "person": "👤", "man": "👨", "woman": "👩", "child": "🧒", "baby": "👶",
    "mother": "👩‍👧‍👦", "father": "👨‍👧‍👦", "family": "👨‍👩‍👧‍👦", "friend": "👫", "teacher": "👩‍🏫",
    "doctor": "👩‍⚕️", "nurse": "👨‍⚕️", "police": "👮", "firefighter": "👩‍🚒",
    
    # Transportation
    "bicycle": "🚲", "car": "🚗", "motorcycle": "🏍️", "airplane": "✈️", "bus": "🚌",
    "train": "🚂", "truck": "🚚", "boat": "⛵", "ship": "🚢", "taxi": "🚕",
    "ambulance": "🚑", "fire truck": "🚒", "police car": "🚓", "traffic light": "🚦",
    
    # Animals
    "bird": "🐦", "cat": "🐱", "dog": "🐕", "horse": "🐴", "sheep": "🐑",
    "cow": "🐄", "elephant": "🐘", "bear": "🐻", "zebra": "🦓", "giraffe": "🦒",
    "lion": "🦁", "tiger": "🐅", "monkey": "🐒", "rabbit": "🐰", "mouse": "🐭",
    "fish": "🐟", "chicken": "🐔", "pig": "🐷", "frog": "🐸", "butterfly": "🦋",
    
    # Food & Drinks
    "bottle": "🍶", "wine glass": "🍷", "cup": "☕", "water": "💧", "milk": "🥛",
    "juice": "🧃", "tea": "🍵", "coffee": "☕", "soda": "🥤", 
    "apple": "🍎", "banana": "🍌", "orange": "🍊", "grapes": "🍇", "strawberry": "🍓",
    "bread": "🍞", "cheese": "🧀", "meat": "🍖", "egg": "🥚", "rice": "🍚",
    "pizza": "🍕", "hamburger": "🍔", "sandwich": "🥪", "cake": "🍰", "cookie": "🍪",
    "ice cream": "🍦", "candy": "🍬", "chocolate": "🍫",
    
    # Kitchen & Dining
    "fork": "🍴", "knife": "🔪", "spoon": "🥄", "bowl": "🍜", "plate": "🍽️",
    "pot": "🫖", "pan": "🍳", "oven": "🔥", "microwave": "📻", "refrigerator": "🧊",
    
    # Household Items
    "chair": "🪑", "couch": "🛋️", "bed": "🛏️", "table": "🏓", "door": "🚪",
    "window": "🪟", "light": "💡", "fan": "🌀", "toilet": "🚽", "shower": "🚿",
    "towel": "🏖️", "soap": "🧼", "toothbrush": "🪥", "mirror": "🪞",
    
    # Technology
    "tv": "📺", "laptop": "💻", "computer": "🖥️", "mouse": "🖱️", "keyboard": "⌨️",
    "cell phone": "📱", "telephone": "☎️", "camera": "📷", "radio": "📻",
    
    # School & Office
    "book": "📚", "pen": "🖊️", "pencil": "✏️", "paper": "📄", "notebook": "📓",
    "bag": "🎒", "backpack": "🎒", "scissors": "✂️", "ruler": "📏", "calculator": "🧮",
    "printer": "🖨️", "stapler": "📎",
    
    # Clothing & Accessories
    "shirt": "👕", "pants": "👖", "dress": "👗", "shoes": "👟", "hat": "👒",
    "coat": "🧥", "gloves": "🧤", "socks": "🧦", "tie": "👔", "belt": "🔗",
    "glasses": "👓", "watch": "⌚", "jewelry": "💎", "handbag": "👜", "suitcase": "🧳",
    "umbrella": "☂️",
    
    # Health & Body
    "medicine": "💊", "thermometer": "🌡️", "bandage": "🩹", "syringe": "💉",
    "wheelchair": "♿", "crutches": "🦽", "hospital": "🏥", "ambulance": "🚑",
    
    # Time & Weather
    "clock": "🕐", "calendar": "📅", "sun": "☀️", "moon": "🌙", "star": "⭐",
    "cloud": "☁️", "rain": "🌧️", "snow": "❄️", "wind": "💨", "rainbow": "🌈",
    
    # Places
    "home": "🏠", "school": "🏫", "hospital": "🏥", "store": "🏪", "park": "🏞️",
    "playground": "🛝", "beach": "🏖️", "mountain": "⛰️", "city": "🏙️",
    
    # Toys & Recreation
    "ball": "⚽", "toy": "🧸", "teddy bear": "🧸", "doll": "🪆", "puzzle": "🧩",
    "game": "🎲", "music": "🎵", "guitar": "🎸", "piano": "🎹",
    
    # Colors & Shapes
    "red": "🔴", "blue": "🔵", "green": "🟢", "yellow": "🟡", "orange": "🟠",
    "purple": "🟣", "black": "⚫", "white": "⚪", "heart": "❤️", "star": "⭐",
    
    # Actions & Emotions
    "happy": "😊", "sad": "😢", "angry": "😠", "love": "❤️", "sleep": "😴",
    "eat": "🍽️", "drink": "🥤", "play": "🎮", "work": "💼", "help": "🆘",
    
    # Nature
    "tree": "🌳", "flower": "🌸", "grass": "🌱", "leaf": "🍃", "rock": "🗿",
    "water": "💧", "fire": "🔥", "earth": "🌍"
}

# Enhanced ARASAAC Categories
ARASAAC_CATEGORIES = {
    "Core Words": ["I", "You", "Me", "We", "They", "Yes", "No", "OK", "More", "Stop", "Finish", "Not"],
    "People": ["Mother", "Father", "Brother", "Sister", "Friend", "Teacher", "Doctor", "Caregiver", "Baby"],
    "Daily Activities": ["Eat", "Drink", "Sleep", "Wash", "Toilet", "Brush teeth", "Dress", "Comb hair", "Cook", "Clean"],
    "Food & Drinks": ["Water", "Milk", "Juice", "Rice", "Bread", "Apple", "Banana", "Orange", "Vegetables", "Meat", "Egg"],
    "School / Work": ["Book", "Pen", "Bag", "Computer", "Write", "Read", "Count", "Learn", "Teacher", "Homework"],
    "Play & Leisure": ["Play", "Run", "Jump", "Ball", "Toy", "Dance", "Sing", "Music", "TV", "Phone", "Game"],
    "Feelings & Emotions": ["Happy", "Sad", "Angry", "Scared", "Tired", "Excited", "Sick", "Bored", "Love", "Don't like"],
    "Health & Care": ["Medicine", "Doctor", "Hospital", "Hurt", "Pain", "Help", "Rest", "Bandage", "Wheelchair"],
    "Household & Places": ["Chair", "Bed", "Table", "Light", "Fan", "Door", "Window", "Car", "Bus", "Park", "School", "Home"],
    "Colors & Describing Words": ["Big", "Small", "Hot", "Cold", "Good", "Bad", "Fast", "Slow", "Red", "Blue", "Green", "Yellow"],
    "Questions & Communication": ["Who", "What", "Where", "When", "Why", "Want", "Need", "Like", "Don't like", "Help", "Wait", "Again"]
}

# Object detection → AAC-friendly sentence templates
OBJECT_TEMPLATES = {
    "person": ["Look, a person is here.", "That's someone.", "I see a person."],
    "dog": ["Look, a dog!", "That's a dog.", "I see a dog."],
    "cat": ["Look, a cat!", "That's a cat.", "I see a cat."],
    "ball": ["I see a ball.", "There's a ball.", "Look, a ball is here."],
    "car": ["That's a car.", "I see a car.", "Look, a car is coming."],
    "book": ["That's a book.", "I see a book.", "Look, a book is here."],
    "bottle": ["That's a bottle.", "I want water.", "Look, a bottle."],
    "apple": ["That's an apple.", "I want apple.", "Look, an apple."],
    "chair": ["That's a chair.", "I want to sit.", "Look, a chair."],
    "tv": ["That's a TV.", "I want to watch.", "Look, the TV."],
    "cup": ["That's a cup.", "I want to drink.", "Look, a cup."],
    "food": ["That's food.", "I want food.", "Look, some food."]
}

# ARASAAC API Configuration
ARASAAC_BASE = "https://api.arasaac.org/api/pictograms/en/search/"
ARASAAC_IMG = "https://static.arasaac.org/pictograms/{id}/{id}_500.png"

# Text-to-Speech Function
def text_to_speech_component(text, auto_play=False):
    """Generate JavaScript for text-to-speech without audio player"""
    if text and text.strip():
        # Clean text for JavaScript (escape quotes and handle special characters)
        clean_text = text.replace('"', '\\"').replace("'", "\\'").replace('\n', ' ')
        
        # Generate unique ID for this component
        unique_id = f"tts_{abs(hash(text)) % 10000}"
        
        auto_play_js = "speakText();" if auto_play else ""
        
        js = f"""
        <div id="{unique_id}" style="text-align: center; margin: 10px;">
            <script>
                function speakText_{unique_id}() {{
                    if ('speechSynthesis' in window) {{
                        // Stop any ongoing speech
                        window.speechSynthesis.cancel();
                        
                        var msg = new SpeechSynthesisUtterance("{clean_text}");
                        msg.rate = 0.8;  // Slightly slower for AAC users
                        msg.pitch = 1.0;
                        msg.volume = 1.0;
                        
                        // Use a clear voice if available
                        var voices = window.speechSynthesis.getVoices();
                        if (voices.length > 0) {{
                            // Try to find a good English voice
                            var englishVoice = voices.find(voice => voice.lang.startsWith('en'));
                            if (englishVoice) {{
                                msg.voice = englishVoice;
                            }}
                        }}
                        
                        // Provide visual feedback
                        var button = document.getElementById('speak_btn_{unique_id}');
                        if (button) {{
                            button.innerHTML = '🔊 Speaking...';
                            button.disabled = true;
                        }}
                        
                        msg.onend = function() {{
                            if (button) {{
                                button.innerHTML = '🔊 Speak';
                                button.disabled = false;
                            }}
                        }};
                        
                        msg.onerror = function() {{
                            if (button) {{
                                button.innerHTML = '🔊 Speak';
                                button.disabled = false;
                            }}
                        }};
                        
                        window.speechSynthesis.speak(msg);
                    }} else {{
                        alert('Text-to-speech is not supported in your browser.');
                    }}
                }}
                
                // Auto-play if requested
                {auto_play_js}
            </script>
            <button id="speak_btn_{unique_id}" onclick="speakText_{unique_id}()" style="
                background: linear-gradient(45deg, #FF5722, #FF7043);
                color: white;
                border: none;
                border-radius: 25px;
                padding: 0.75rem 1.5rem;
                font-size: 1rem;
                font-weight: bold;
                cursor: pointer;
                box-shadow: 0 4px 15px rgba(255, 87, 34, 0.3);
                transition: all 0.3s ease;
                margin: 0.5rem;
            " onmouseover="this.style.transform='translateY(-2px)'" onmouseout="this.style.transform='translateY(0)'">
                🔊 Speak
            </button>
        </div>
        """
        return js
    return ""

# Sentence Reconstruction Functions
def reconstruct_sentence_with_gpt(broken_words):
    """Reconstruct broken words into a full natural sentence using GPT"""
    if not broken_words or not broken_words.strip():
        return "No words provided for reconstruction."
    
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        # Fallback to rule-based reconstruction
        return reconstruct_sentence_fallback(broken_words)
    
    prompt = f"""
    The user has spoken broken words: "{broken_words}".
    
    Your task is to reconstruct these words into a complete, natural, grammatical sentence as if you were a Speech-Language Pathologist helping an AAC user.
    
    Guidelines:
    1. Use "I" as the speaker when appropriate (first person perspective)
    2. Add necessary connecting words (articles, prepositions, etc.)
    3. Ensure proper grammar and sentence structure
    4. Keep the meaning as close as possible to the original intent
    5. Make it sound like natural speech
    6. Keep it concise and practical (under 15 words)
    
    Examples:
    - "eat rice hungry" → "I want to eat rice because I am hungry."
    - "toilet go" → "I need to go to the toilet."
    - "drink water thirsty" → "I want to drink water because I am thirsty."
    - "help me please" → "Please help me."
    - "tired sleep bed" → "I am tired and want to sleep in bed."
    
    Return only the reconstructed sentence, nothing else.
    """
    
    try:
        headers = {
            'Authorization': f'Bearer {openai_api_key}',
            'Content-Type': 'application/json'
        }
        
        data = {
            'model': CONFIG['GPT_MODEL'],
            'messages': [
                {"role": "system", "content": "You are a skilled Speech-Language Pathologist helping AAC users reconstruct broken speech into natural sentences."},
                {"role": "user", "content": prompt}
            ],
            'temperature': 0.3,
            'max_tokens': 60
        }
        
        response = requests.post(
            'https://api.openai.com/v1/chat/completions',
            headers=headers,
            json=data,
            timeout=15
        )
        
        if response.status_code == 200:
            result = response.json()['choices'][0]['message']['content'].strip()
            return result
        else:
            return reconstruct_sentence_fallback(broken_words)
            
    except Exception as e:
        st.error(f"Error with GPT reconstruction: {str(e)}")
        return reconstruct_sentence_fallback(broken_words)

def reconstruct_sentence_fallback(broken_words):
    """Fallback rule-based sentence reconstruction"""
    if not broken_words or not broken_words.strip():
        return "No words provided."
    
    words = broken_words.lower().split()
    
    # Rule-based templates for common patterns
    templates = {
        # Basic needs
        ('eat', 'hungry'): "I want to eat because I am hungry.",
        ('drink', 'thirsty'): "I want to drink because I am thirsty.",
        ('toilet', 'go'): "I need to go to the toilet.",
        ('sleep', 'tired'): "I want to sleep because I am tired.",
        ('help', 'me'): "Please help me.",
        ('help', 'please'): "Please help me.",
        
        # Food and drink
        ('eat', 'rice'): "I want to eat rice.",
        ('drink', 'water'): "I want to drink water.",
        ('eat', 'bread'): "I want to eat bread.",
        ('drink', 'milk'): "I want to drink milk.",
        
        # Activities
        ('play', 'game'): "I want to play a game.",
        ('watch', 'tv'): "I want to watch TV.",
        ('go', 'park'): "I want to go to the park.",
        ('go', 'home'): "I want to go home.",
        
        # Feelings
        ('happy', 'me'): "I am happy.",
        ('sad', 'me'): "I am sad.",
        ('angry', 'me'): "I am angry.",
        ('scared', 'me'): "I am scared.",
    }
    
    # Check for template matches
    for key_words, template in templates.items():
        if all(word in words for word in key_words):
            return template
    
    # Single word patterns
    single_word_templates = {
        'hungry': "I am hungry.",
        'thirsty': "I am thirsty.",
        'tired': "I am tired.",
        'happy': "I am happy.",
        'sad': "I am sad.",
        'help': "I need help.",
        'toilet': "I need to go to the toilet.",
        'eat': "I want to eat.",
        'drink': "I want to drink.",
        'sleep': "I want to sleep.",
    }
    
    if len(words) == 1 and words[0] in single_word_templates:
        return single_word_templates[words[0]]
    
    # General patterns
    if 'want' not in broken_words.lower() and any(word in words for word in ['eat', 'drink', 'play', 'go', 'watch']):
        action_words = [word for word in words if word in ['eat', 'drink', 'play', 'go', 'watch']]
        other_words = [word for word in words if word not in action_words]
        
        if action_words:
            action = action_words[0]
            if other_words:
                return f"I want to {action} {' '.join(other_words)}."
            else:
                return f"I want to {action}."
    
    # If no templates match, create a simple sentence
    if len(words) == 1:
        return f"I want {words[0]}."
    elif 'i' not in broken_words.lower():
        return f"I {broken_words}."
    else:
        return broken_words.capitalize() + "."

class AuthManager:
    """Handle user authentication and database operations"""
    
    def __init__(self, db_path=CONFIG['DATABASE_PATH']):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize SQLite database for user management"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username VARCHAR(50) UNIQUE NOT NULL,
                    email VARCHAR(100) UNIQUE NOT NULL,
                    password_hash VARCHAR(255) NOT NULL,
                    full_name VARCHAR(100),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_login TIMESTAMP,
                    is_active BOOLEAN DEFAULT 1
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS user_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER,
                    session_token VARCHAR(255) UNIQUE,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    expires_at TIMESTAMP,
                    is_active BOOLEAN DEFAULT 1,
                    FOREIGN KEY (user_id) REFERENCES users (id)
                )
            ''')
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            st.error(f"Database initialization error: {str(e)}")
    
    def hash_password(self, password):
        """Hash password using SHA-256"""
        return hashlib.sha256(password.encode()).hexdigest()
    
    def validate_email(self, email):
        """Validate email format"""
        pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        return re.match(pattern, email) is not None
    
    def validate_password(self, password):
        """Validate password strength"""
        if len(password) < 6:
            return False, "Password must be at least 6 characters long"
        if not re.search(r'[A-Za-z]', password):
            return False, "Password must contain at least one letter"
        if not re.search(r'\d', password):
            return False, "Password must contain at least one number"
        return True, "Password is valid"
    
    def register_user(self, username, email, password, full_name):
        """Register a new user"""
        try:
            if not username or len(username) < 3:
                return False, "Username must be at least 3 characters long"
            
            if not self.validate_email(email):
                return False, "Please enter a valid email address"
            
            is_valid, msg = self.validate_password(password)
            if not is_valid:
                return False, msg
            
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute("SELECT id FROM users WHERE username = ? OR email = ?", (username, email))
            if cursor.fetchone():
                conn.close()
                return False, "Username or email already exists"
            
            password_hash = self.hash_password(password)
            cursor.execute('''
                INSERT INTO users (username, email, password_hash, full_name)
                VALUES (?, ?, ?, ?)
            ''', (username, email, password_hash, full_name))
            
            conn.commit()
            conn.close()
            
            return True, "Registration successful!"
            
        except Exception as e:
            return False, f"Registration error: {str(e)}"
    
    def authenticate_user(self, username, password):
        """Authenticate user login"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            password_hash = self.hash_password(password)
            cursor.execute('''
                SELECT id, username, email, full_name, is_active
                FROM users 
                WHERE (username = ? OR email = ?) AND password_hash = ?
            ''', (username, username, password_hash))
            
            user = cursor.fetchone()
            
            if user and user[4]:
                user_id = user[0]
                
                cursor.execute('''
                    UPDATE users SET last_login = CURRENT_TIMESTAMP WHERE id = ?
                ''', (user_id,))
                
                session_token = hashlib.sha256(f"{user_id}{datetime.now()}".encode()).hexdigest()
                expires_at = datetime.now() + timedelta(hours=CONFIG['SESSION_TIMEOUT_HOURS'])
                
                cursor.execute('''
                    INSERT INTO user_sessions (user_id, session_token, expires_at)
                    VALUES (?, ?, ?)
                ''', (user_id, session_token, expires_at))
                
                conn.commit()
                conn.close()
                
                return True, {
                    'user_id': user[0],
                    'username': user[1],
                    'email': user[2],
                    'full_name': user[3],
                    'session_token': session_token
                }
            else:
                conn.close()
                return False, "Invalid credentials or account disabled"
                
        except Exception as e:
            return False, f"Authentication error: {str(e)}"
    
    def validate_session(self, session_token):
        """Validate user session"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT us.user_id, u.username, u.email, u.full_name
                FROM user_sessions us
                JOIN users u ON us.user_id = u.id
                WHERE us.session_token = ? AND us.expires_at > CURRENT_TIMESTAMP AND us.is_active = 1
            ''', (session_token,))
            
            session = cursor.fetchone()
            conn.close()
            
            if session:
                return True, {
                    'user_id': session[0],
                    'username': session[1],
                    'email': session[2],
                    'full_name': session[3]
                }
            else:
                return False, None
                
        except Exception as e:
            return False, None
    
    def logout_user(self, session_token):
        """Logout user by invalidating session"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                UPDATE user_sessions SET is_active = 0 WHERE session_token = ?
            ''', (session_token,))
            
            conn.commit()
            conn.close()
            return True
            
        except Exception as e:
            return False

# Initialize authentication manager
auth_manager = AuthManager()

# Login page CSS function
def apply_login_css():
    st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #e0f2fe 0%, #b3e5fc 50%, #81d4fa 100%);
    }
    
    .centered-container {
        width: 100%;
        display: flex;
        justify-content: center;
        margin-top: 50px;
    }
    .title {
        text-align: center;
        font-size: 28px;
        font-weight: bold;
        color: #1e40af;
        text-shadow: 1px 1px 2px rgba(255,255,255,0.5);
    }
    .subtitle {
        text-align: center;
        font-size: 15px;
        color: #1e3a8a;
        margin-bottom: 25px;
        text-shadow: 1px 1px 2px rgba(255,255,255,0.5);
    }
    </style>
    """, unsafe_allow_html=True)

# Enhanced ARASAAC Helper Functions
def get_pictogram_url(word, lang="en"):
    """Fetch pictogram image URL from ARASAAC"""
    try:
        url = f"{ARASAAC_BASE}{word}"
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            results = response.json()
            if results:
                pid = results[0]["_id"]
                return ARASAAC_IMG.format(id=pid)
    except Exception as e:
        st.error(f"Error fetching pictogram for {word}: {str(e)}")
    return None

def fetch_pictogram_image(word, lang="en"):
    """Fetch pictogram image directly from ARASAAC"""
    try:
        url = f"{ARASAAC_BASE}{word}"
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            results = response.json()
            if results:
                pid = results[0]["_id"]
                img_url = ARASAAC_IMG.format(id=pid)
                img_response = requests.get(img_url, timeout=10)
                if img_response.status_code == 200:
                    return Image.open(BytesIO(img_response.content))
    except Exception as e:
        st.error(f"Error fetching pictogram image for {word}: {str(e)}")
    return None

# Enhanced sentence generation functions
def generate_sentence_from_pictograms(selected_words):
    """Convert selected pictograms into a natural sentence"""
    if not selected_words:
        return ""

    # Enhanced rules for better sentence construction
    if "I" in selected_words and "Want" in selected_words:
        rest = " ".join([w.lower() for w in selected_words if w not in ["I", "Want"]])
        return f"I want {rest}."
    elif "You" in selected_words and "Help" in selected_words:
        return "You help me."
    elif "I" in selected_words and "Need" in selected_words:
        rest = " ".join([w.lower() for w in selected_words if w not in ["I", "Need"]])
        return f"I need {rest}."
    elif "I" in selected_words and any(feeling in selected_words for feeling in ["Happy", "Sad", "Angry", "Tired"]):
        feeling = next(w for w in selected_words if w in ["Happy", "Sad", "Angry", "Tired"])
        return f"I feel {feeling.lower()}."
    else:
        return " ".join(selected_words) + "."

def generate_sentence_from_object(obj_name):
    """Return a natural AAC-friendly sentence when an object is detected"""
    obj_name = obj_name.lower()
    if obj_name in OBJECT_TEMPLATES:
        return random.choice(OBJECT_TEMPLATES[obj_name])
    else:
        return f"I see a {obj_name}."

def generate_slp_sentence(pictogram_labels, user_context="self"):
    """Generate SLP-style natural sentence from pictogram labels"""
    if not pictogram_labels:
        return "No words selected yet."
    
    # First try the simple pictogram rules
    simple_sentence = generate_sentence_from_pictograms(pictogram_labels)
    if simple_sentence and simple_sentence != " ".join(pictogram_labels) + ".":
        return simple_sentence
    
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        return simple_sentence or "OpenAI API key not configured."
    
    if user_context == "self":
        pictogram_labels = ["I" if word.lower() == "person" else word for word in pictogram_labels]
    
    labels_text = ", ".join(pictogram_labels)
    
    prompt = f"""
    You are a skilled Speech-Language Pathologist (SLP) supporting an AAC user.
    The user communicates by selecting pictograms, which represent words or ideas.
    Your role is to expand those pictograms into a short, natural-sounding sentence 
    that the user could speak in everyday life.

    Pictogram input: {labels_text}

    Guidelines for generating the sentence:
    1. Perspective: If 'person' or 'self' is in the input and the context is the speaker, 
       replace it with "I". Use third person appropriately for others.
    2. Verb Form: Conjugate verbs into the correct tense and form. Prefer present tense.
    3. Naturalness: Expand simple word strings into smooth, grammatical sentences.
       Add small connecting words if needed. Keep it short and functional (under 12 words).
    4. SLP Style: Prioritize clear, meaningful, and practical communication.

    Return only the final natural sentence, nothing else.
    """
    
    try:
        headers = {
            'Authorization': f'Bearer {openai_api_key}',
            'Content-Type': 'application/json'
        }
        
        data = {
            'model': CONFIG['GPT_MODEL'],
            'messages': [
                {"role": "system", "content": "You are a skilled Speech-Language Pathologist (SLP) supporting AAC users."},
                {"role": "user", "content": prompt}
            ],
            'temperature': 0.4,
            'max_tokens': 50
        }
        
        response = requests.post(
            'https://api.openai.com/v1/chat/completions',
            headers=headers,
            json=data,
            timeout=15
        )
        
        if response.status_code == 200:
            return response.json()['choices'][0]['message']['content'].strip()
        else:
            return simple_sentence or f"API Error: {response.status_code}"
            
    except Exception as e:
        return simple_sentence or f"Error generating SLP sentence: {str(e)}"

# Initialize session state
def init_session_state():
    """Initialize session state variables"""
    if 'model' not in st.session_state:
        st.session_state.model = None
    if 'model_loaded' not in st.session_state:
        st.session_state.model_loaded = False
    if 'current_sentence' not in st.session_state:
        st.session_state.current_sentence = "Hello! I want to communicate."
    if 'last_detections' not in st.session_state:
        st.session_state.last_detections = []
    if 'last_gpt_time' not in st.session_state:
        st.session_state.last_gpt_time = 0.0
    if 'detection_history' not in st.session_state:
        st.session_state.detection_history = []
    
    # Authentication session state
    if 'authenticated' not in st.session_state:
        st.session_state.authenticated = False
    if 'user_info' not in st.session_state:
        st.session_state.user_info = None
    if 'session_token' not in st.session_state:
        st.session_state.session_token = None
    if 'auth_mode' not in st.session_state:
        st.session_state.auth_mode = 'login'
    
    # Enhanced sentence builder session state
    if 'sentence_words' not in st.session_state:
        st.session_state.sentence_words = []
    if 'selected_category' not in st.session_state:
        st.session_state.selected_category = "Core Words"
    if 'final_sentence' not in st.session_state:
        st.session_state.final_sentence = ""
    
    # Speech-to-text session state
    if 'stt_result' not in st.session_state:
        st.session_state.stt_result = ""
    if 'reconstructed_sentence' not in st.session_state:
        st.session_state.reconstructed_sentence = ""
    if 'stt_history' not in st.session_state:
        st.session_state.stt_history = []
    if 'last_manual_input' not in st.session_state:
        st.session_state.last_manual_input = ""

def show_login_page():
    """Show login page with tabs"""
    apply_login_css()
    
    st.markdown("<div class='centered-container'><div class='card'>", unsafe_allow_html=True)
    
    st.markdown("<div class='title'>AAC Assistant</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Please login or create an account to continue</div>", unsafe_allow_html=True)
    
    tab = st.radio("", ["🔑 Login", "📝 Sign Up"], horizontal=True)
    
    if tab == "🔑 Login":
        username = st.text_input("👤 Username or Email")
        password = st.text_input("🔒 Password", type="password")
        
        if st.button("🚀 Login", use_container_width=True):
            if username and password:
                with st.spinner("Authenticating..."):
                    success, result = auth_manager.authenticate_user(username, password)
                
                if success:
                    st.session_state.authenticated = True
                    st.session_state.user_info = result
                    st.session_state.session_token = result['session_token']
                    st.success(f"🎉 Welcome back, {result['full_name'] or result['username']}!")
                    time.sleep(1.5)
                    st.rerun()
                else:
                    st.error(f"❌ {result}")
            else:
                st.error("⚠️ Please fill in all fields")
        
        st.markdown("<p style='text-align:center;'><a href='#'>Forgot Password?</a></p>", unsafe_allow_html=True)
    
    elif tab == "📝 Sign Up":
        new_username = st.text_input("👤 Username")
        email = st.text_input("📧 Email")
        new_password = st.text_input("🔒 Password", type="password")
        confirm_password = st.text_input("🔒 Confirm Password", type="password")
        
        if st.button("✨ Create Account", use_container_width=True):
            if all([new_username, email, new_password, confirm_password]):
                if new_password != confirm_password:
                    st.error("❌ Passwords do not match")
                else:
                    with st.spinner("Creating your account..."):
                        success, result = auth_manager.register_user(new_username, email, new_password, "")
                    
                    if success:
                        st.success(f"✅ {result}")
                        st.info("🎉 Account created successfully! Please login with your credentials.")
                        time.sleep(2)
                        st.rerun()
                    else:
                        st.error(f"❌ {result}")
            else:
                st.error("⚠️ Please fill in all fields")
    
    st.markdown("</div></div>", unsafe_allow_html=True)

def check_session():
    """Check if user session is valid"""
    if st.session_state.session_token:
        valid, user_info = auth_manager.validate_session(st.session_state.session_token)
        if valid:
            st.session_state.authenticated = True
            st.session_state.user_info = user_info
            return True
        else:
            st.session_state.authenticated = False
            st.session_state.user_info = None
            st.session_state.session_token = None
            return False
    return False

def show_user_info():
    """Show user information in sidebar"""
    if st.session_state.user_info:
        user = st.session_state.user_info
        st.sidebar.markdown(f"""
        <div style="background: linear-gradient(135deg, #667eea, #764ba2); color: white; padding: 1.5rem; border-radius: 15px; text-align: center; margin-bottom: 1.5rem; box-shadow: 0 8px 25px rgba(102, 126, 234, 0.3);">
            <h3 style="margin: 0 0 0.5rem 0; font-size: 1.3rem;">👋 Welcome!</h3>
            <p style="margin: 0.25rem 0; opacity: 0.9;"><strong>{user['full_name'] or user['username']}</strong></p>
            <p style="margin: 0.25rem 0; opacity: 0.9;">📧 {user['email']}</p>
        </div>
        """, unsafe_allow_html=True)
        
        if st.sidebar.button("🚪 Logout", use_container_width=True):
            if auth_manager.logout_user(st.session_state.session_token):
                st.session_state.authenticated = False
                st.session_state.user_info = None
                st.session_state.session_token = None
                st.rerun()

# AAC Assistant functions
@st.cache_resource
def load_yolo_model():
    """Load YOLO model (cached to avoid reloading)"""
    try:
        model = YOLO(CONFIG['YOLO_MODEL_NAME'])
        return model
    except Exception as e:
        st.error(f"Failed to load YOLO model: {str(e)}")
        return None

def generate_gpt_sentence(object_names, pictogram_names):
    """Generate AAC-friendly sentence using OpenAI API"""
    openai_api_key = os.getenv("OPENAI_API_KEY")
    
    if not openai_api_key:
        return "Please set your OpenAI API key in the environment variables."
    
    def uniq(seq): 
        return list(dict.fromkeys(seq))
    
    objects = uniq(object_names or [])
    pictos = uniq(pictogram_names or [])
    
    if not objects and not pictos:
        return "Hello! I want to communicate."
    
    # Try object templates first
    if len(objects) == 1:
        template_sentence = generate_sentence_from_object(objects[0])
        if template_sentence:
            return template_sentence
    
    prompt = (
        "You create AAC-friendly sentences for people with speech difficulties. "
        "Write ONE short, friendly, natural English sentence (max 12 words) "
        "describing what the user might say based on the items below. "
        "No emojis, no quotes, no lists.\n\n"
        f"Detected objects: {', '.join(objects) if objects else 'none'}\n"
        f"Pictogram concepts: {', '.join(pictos) if pictos else 'none'}"
    )
    
    try:
        headers = {
            'Authorization': f'Bearer {openai_api_key}',
            'Content-Type': 'application/json'
        }
        
        data = {
            'model': CONFIG['GPT_MODEL'],
            'messages': [
                {"role": "system", "content": "Be concise, supportive, and clear for AAC users."},
                {"role": "user", "content": prompt}
            ],
            'temperature': 0.4,
            'max_tokens': 40
        }
        
        response = requests.post(
            'https://api.openai.com/v1/chat/completions',
            headers=headers,
            json=data,
            timeout=10
        )
        
        if response.status_code == 200:
            return response.json()['choices'][0]['message']['content'].strip()
        else:
            return f"API Error: {response.status_code}"
            
    except Exception as e:
        return f"Error generating sentence: {str(e)}"

def draw_detections_on_image(image, detections):
    """Draw bounding boxes and labels on image"""
    img_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except:
        font = ImageFont.load_default()
    
    for detection in detections:
        x1, y1, x2, y2 = detection['bbox']
        label = detection['label']
        confidence = detection['confidence']
        
        draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
        
        label_text = f"{label} {confidence:.2f}"
        bbox = draw.textbbox((x1, y1-20), label_text, font=font)
        draw.rectangle(bbox, fill="red")
        draw.text((x1, y1-20), label_text, fill="white", font=font)
    
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def detect_objects_in_image(image, model):
    """Run YOLO detection on image"""
    try:
        results = model.predict(
            source=image,
            conf=CONFIG['CONF_THRESHOLD'],
            iou=CONFIG['IOU_THRESHOLD'],
            verbose=False
        )
        
        detections = []
        for r in results:
            if r.boxes is None:
                continue
            
            names = r.names
            for b in r.boxes:
                conf = float(b.conf[0])
                cls_id = int(b.cls[0])
                label = names.get(cls_id, str(cls_id))
                x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                
                detections.append({
                    'label': label,
                    'confidence': conf,
                    'bbox': [x1, y1, x2, y2]
                })
        
        return detections
    except Exception as e:
        st.error(f"Detection error: {str(e)}")
        return []

def format_pictograms(detections):
    """Format pictograms with counts"""
    labels = [d['label'] for d in detections]
    pictos = [PICTOGRAM_MAP.get(label, '') for label in labels if PICTOGRAM_MAP.get(label)]
    
    if not pictos:
        return "No pictograms available"
    
    counts = Counter(pictos)
    formatted = []
    for picto, count in counts.items():
        if count > 1:
            formatted.append(f"{picto}×{count}")
        else:
            formatted.append(picto)
    
    return " ".join(formatted)

def show_enhanced_pictogram_grid():
    """Show enhanced ARASAAC pictogram categories"""
    st.markdown("### 🖼️ Enhanced Pictogram Communication")
    
    # Add CSS for category buttons
    st.markdown("""
    <style>
    .category-container {
        background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%);
        padding: 1.5rem;
        border-radius: 15px;
        margin-bottom: 1rem;
        box-shadow: 0 4px 12px rgba(33, 150, 243, 0.2);
    }
    
    .category-header {
        text-align: center;
        color: #1976d2;
        font-size: 1.1rem;
        font-weight: bold;
        margin-bottom: 1rem;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Container with blue background
    st.markdown('<div class="category-container">', unsafe_allow_html=True)
    st.markdown('<div class="category-header">Choose a category:</div>', unsafe_allow_html=True)
    
    # Create category buttons in horizontal rows
    categories = list(ARASAAC_CATEGORIES.keys())
    
    # First row - Core categories (6 categories)
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    category_cols_1 = [col1, col2, col3, col4, col5, col6]
    
    for i, category in enumerate(categories[:6]):
        with category_cols_1[i]:
            if st.button(
                f"📂 {category}", 
                key=f"cat_btn_{category}",
                use_container_width=True
            ):
                st.session_state.selected_category = category
                st.rerun()
    
    # Second row - Remaining categories (5 categories)
    if len(categories) > 6:
        col7, col8, col9, col10, col11 = st.columns(5)
        category_cols_2 = [col7, col8, col9, col10, col11]
        
        for i, category in enumerate(categories[6:]):
            with category_cols_2[i]:
                if st.button(
                    f"📂 {category}", 
                    key=f"cat_btn_{category}",
                    use_container_width=True
                ):
                    st.session_state.selected_category = category
                    st.rerun()
    
    st.markdown('</div>', unsafe_allow_html=True)  # Close category container
    st.markdown("---")
    
    # Display pictograms in grid (5 columns layout)
    words = ARASAAC_CATEGORIES[st.session_state.selected_category]
    cols = st.columns(5)
    
    for i, word in enumerate(words):
        with cols[i % 5]:
            # Enhanced button with better styling
            if st.button(f"📝 {word}", key=f"arasaac_{st.session_state.selected_category}_{word}", use_container_width=True):
                st.session_state.sentence_words.append(word)
                st.rerun()
            
            # Try to fetch and display pictogram
            img_url = get_pictogram_url(word)
            if img_url:
                try:
                    st.image(img_url, caption=word, use_container_width=True)
                except:
                    st.write(f"🖼️ {word}")

def show_enhanced_sentence_builder():
    """Show enhanced sentence builder interface with TTS"""
    st.markdown("### 🔤 Enhanced Sentence Builder")
    
    # Current sentence display with text-to-speech
    if st.session_state.sentence_words:
        current_sentence = " ".join(st.session_state.sentence_words)
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #4CAF50, #45a049); color: white; padding: 1.5rem; border-radius: 15px; text-align: center; font-size: 1.2rem; margin-bottom: 1rem;">
            Current Words: <strong>{current_sentence}</strong>
        </div>
        """, unsafe_allow_html=True)
        
        # Add text-to-speech for current words
        components.html(text_to_speech_component(current_sentence), height=80)
    else:
        st.markdown("""
        <div style="background: #f0f0f0; padding: 1.5rem; border-radius: 15px; text-align: center; color: #666; margin-bottom: 1rem;">
            No words selected yet. Choose from pictograms or detected objects.
        </div>
        """, unsafe_allow_html=True)
    
    # Enhanced control buttons
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        if st.button("🗑️ Clear All", use_container_width=True):
            st.session_state.sentence_words = []
            st.session_state.final_sentence = ""
            st.rerun()
    
    with col2:
        if st.button("✨ Simple Sentence", use_container_width=True) and st.session_state.sentence_words:
            with st.spinner("Generating simple sentence..."):
                simple_sentence = generate_sentence_from_pictograms(st.session_state.sentence_words)
                st.session_state.final_sentence = simple_sentence
                st.session_state.current_sentence = simple_sentence
            st.success(f"Generated: {simple_sentence}")
    
    with col3:
        if st.button("🎓 SLP Sentence", use_container_width=True) and st.session_state.sentence_words:
            with st.spinner("Generating SLP sentence..."):
                natural_sentence = generate_slp_sentence(st.session_state.sentence_words, user_context="self")
                st.session_state.final_sentence = natural_sentence
                st.session_state.current_sentence = natural_sentence
            st.success(f"Generated: {natural_sentence}")
    
    with col4:
        if st.button("🎯 From Objects", use_container_width=True) and st.session_state.last_detections:
            with st.spinner("Generating from detected objects..."):
                # Use the first detected object for template-based generation
                first_object = st.session_state.last_detections[0]['label']
                object_sentence = generate_sentence_from_object(first_object)
                st.session_state.final_sentence = object_sentence
                st.session_state.current_sentence = object_sentence
            st.success(f"Generated: {object_sentence}")
    
    with col5:
        if st.button("🔀 Random Template", use_container_width=True):
            # Generate a random sentence from available templates
            available_objects = list(OBJECT_TEMPLATES.keys())
            if available_objects:
                random_obj = random.choice(available_objects)
                random_sentence = generate_sentence_from_object(random_obj)
                st.session_state.final_sentence = random_sentence
                st.session_state.current_sentence = random_sentence
                st.success(f"Random: {random_sentence}")
    
    # Display final generated sentence if available
    if st.session_state.final_sentence:
        st.markdown("#### 💬 Generated Natural Sentence:")
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #667eea, #764ba2); color: white; padding: 1.5rem; border-radius: 15px; text-align: center; font-size: 1.4rem; margin: 1rem 0;">
            {st.session_state.final_sentence}
        </div>
        """, unsafe_allow_html=True)
        
        # Add text-to-speech for final sentence
        components.html(text_to_speech_component(st.session_state.final_sentence), height=80)
    
    # Add detected objects to sentence
    if st.session_state.last_detections:
        st.markdown("#### ➕ Add Detected Objects:")
        detected_cols = st.columns(min(6, len(st.session_state.last_detections)))
        
        for i, detection in enumerate(st.session_state.last_detections[:6]):
            with detected_cols[i]:
                if st.button(f"+ {detection['label']}", key=f"add_detected_{i}", use_container_width=True):
                    if detection['label'] not in st.session_state.sentence_words:
                        st.session_state.sentence_words.append(detection['label'])
                    st.rerun()
    
    # Object detection simulation
    st.markdown("#### 🎥 Quick Object Detection Simulation")
    detected_obj = st.text_input("Enter detected object (e.g., person, dog, ball, car, food, book):", key="sim_object")
    
    if st.button("🚀 Generate from Simulated Object") and detected_obj:
        sentence = generate_sentence_from_object(detected_obj)
        st.session_state.final_sentence = sentence
        st.session_state.current_sentence = sentence
        st.success(f"Generated: {sentence}")

def speech_recognition_component():
    """Generate JavaScript component for browser-based speech recognition with auto-GPT processing"""
    unique_id = f"speech_rec_{abs(hash('speech_recognition')) % 10000}"
    
    js_code = f"""
    <div id="{unique_id}" style="text-align: center; margin: 10px;">
        <div id="speech_status_{unique_id}" style="margin-bottom: 10px; padding: 10px; border-radius: 10px; background: #f0f0f0; display: none;">
            <span id="status_text_{unique_id}">Ready to listen...</span>
        </div>
        
        <button id="start_speech_{unique_id}" onclick="startSpeechRecognition_{unique_id}()" style="
            background: linear-gradient(45deg, #2196F3, #1976D2);
            color: white;
            border: none;
            border-radius: 25px;
            padding: 0.75rem 1.5rem;
            font-size: 1rem;
            font-weight: bold;
            cursor: pointer;
            box-shadow: 0 4px 15px rgba(33, 150, 243, 0.3);
            transition: all 0.3s ease;
            margin: 0.5rem;
        " onmouseover="this.style.transform='translateY(-2px)'" onmouseout="this.style.transform='translateY(0)'">
            🎤 Start Listening
        </button>
        
        <button id="stop_speech_{unique_id}" onclick="stopSpeechRecognition_{unique_id}()" style="
            background: linear-gradient(45deg, #f44336, #d32f2f);
            color: white;
            border: none;
            border-radius: 25px;
            padding: 0.75rem 1.5rem;
            font-size: 1rem;
            font-weight: bold;
            cursor: pointer;
            box-shadow: 0 4px 15px rgba(244, 67, 54, 0.3);
            transition: all 0.3s ease;
            margin: 0.5rem;
            display: none;
        " onmouseover="this.style.transform='translateY(-2px)'" onmouseout="this.style.transform='translateY(0)'">
            🛑 Stop Listening
        </button>
        
        <div id="recognized_text_{unique_id}" style="
            margin-top: 15px;
            padding: 15px;
            border: 2px solid #ddd;
            border-radius: 10px;
            min-height: 60px;
            background: white;
            text-align: left;
            font-family: monospace;
            display: none;
        ">
            <strong>Recognized Speech:</strong><br>
            <span id="speech_result_{unique_id}"></span>
        </div>
        
        <div id="gpt_processing_{unique_id}" style="
            margin-top: 15px;
            padding: 15px;
            border: 2px solid #4CAF50;
            border-radius: 10px;
            background: linear-gradient(135deg, #e8f5e8, #c8e6c8);
            text-align: center;
            display: none;
        ">
            <strong>🤖 Processing with GPT...</strong><br>
            <span style="font-size: 0.9em; color: #666;">Reconstructing your sentence...</span>
        </div>
        
        <script>
            let recognition_{unique_id} = null;
            let isListening_{unique_id} = false;
            let speechTimeout_{unique_id} = null;
            
            function initSpeechRecognition_{unique_id}() {{
                if ('webkitSpeechRecognition' in window) {{
                    recognition_{unique_id} = new webkitSpeechRecognition();
                }} else if ('SpeechRecognition' in window) {{
                    recognition_{unique_id} = new SpeechRecognition();
                }} else {{
                    document.getElementById('speech_status_{unique_id}').style.display = 'block';
                    document.getElementById('status_text_{unique_id}').innerHTML = '❌ Speech recognition not supported in this browser';
                    document.getElementById('speech_status_{unique_id}').style.background = '#ffebee';
                    return false;
                }}
                
                recognition_{unique_id}.continuous = true;
                recognition_{unique_id}.interimResults = true;
                recognition_{unique_id}.lang = 'en-US';
                
                recognition_{unique_id}.onstart = function() {{
                    isListening_{unique_id} = true;
                    document.getElementById('speech_status_{unique_id}').style.display = 'block';
                    document.getElementById('speech_status_{unique_id}').style.background = '#e8f5e8';
                    document.getElementById('status_text_{unique_id}').innerHTML = '🎤 Listening... Speak your broken words!';
                    document.getElementById('start_speech_{unique_id}').style.display = 'none';
                    document.getElementById('stop_speech_{unique_id}').style.display = 'inline-block';
                    document.getElementById('recognized_text_{unique_id}').style.display = 'block';
                    document.getElementById('gpt_processing_{unique_id}').style.display = 'none';
                }};
                
                recognition_{unique_id}.onresult = function(event) {{
                    let finalTranscript = '';
                    let interimTranscript = '';
                    
                    for (let i = event.resultIndex; i < event.results.length; i++) {{
                        let transcript = event.results[i][0].transcript;
                        if (event.results[i].isFinal) {{
                            finalTranscript += transcript + ' ';
                        }} else {{
                            interimTranscript += transcript;
                        }}
                    }}
                    
                    // Update display
                    document.getElementById('speech_result_{unique_id}').innerHTML = 
                        (finalTranscript ? '<span style="color: green; font-weight: bold;">' + finalTranscript + '</span>' : '') +
                        (interimTranscript ? '<span style="color: gray; font-style: italic;">' + interimTranscript + '</span>' : '');
                    
                    // Auto-process final transcript with GPT
                    if (finalTranscript.trim()) {{
                        // Clear any existing timeout
                        if (speechTimeout_{unique_id}) {{
                            clearTimeout(speechTimeout_{unique_id});
                        }}
                        
                        // Set timeout to process after speech stops for 1.5 seconds
                        speechTimeout_{unique_id} = setTimeout(function() {{
                            processSpeechWithGPT_{unique_id}(finalTranscript.trim());
                        }}, 1500);
                    }}
                }};
                
                recognition_{unique_id}.onerror = function(event) {{
                    document.getElementById('status_text_{unique_id}').innerHTML = '❌ Error: ' + event.error;
                    document.getElementById('speech_status_{unique_id}').style.background = '#ffebee';
                    stopSpeechRecognition_{unique_id}();
                }};
                
                recognition_{unique_id}.onend = function() {{
                    isListening_{unique_id} = false;
                    document.getElementById('speech_status_{unique_id}').style.background = '#f0f0f0';
                    document.getElementById('status_text_{unique_id}').innerHTML = '✅ Speech recognition stopped';
                    document.getElementById('start_speech_{unique_id}').style.display = 'inline-block';
                    document.getElementById('stop_speech_{unique_id}').style.display = 'none';
                }};
                
                return true;
            }}
            
            function processSpeechWithGPT_{unique_id}(speechText) {{
                // Show processing indicator
                document.getElementById('gpt_processing_{unique_id}').style.display = 'block';
                document.getElementById('status_text_{unique_id}').innerHTML = '🤖 Processing "' + speechText + '" with GPT...';
                
                // Set a flag in sessionStorage for Streamlit to detect
                sessionStorage.setItem('speechToProcess', speechText);
                sessionStorage.setItem('speechTimestamp', Date.now());
                
                // Update the Streamlit text input with recognized speech
                let textArea = document.querySelector('textarea[aria-label="Enter your broken words here:"]');
                if (textArea) {{
                    textArea.value = speechText;
                    // Force Streamlit to detect the change
                    textArea.dispatchEvent(new Event('input', {{ bubbles: true }}));
                    textArea.dispatchEvent(new Event('change', {{ bubbles: true }}));
                    textArea.focus();
                    textArea.blur();
                }}
                
                // Also try alternative selectors for the textarea
                let manualInput = document.querySelector('[data-testid="stTextArea"] textarea');
                if (manualInput && !textArea) {{
                    manualInput.value = speechText;
                    manualInput.dispatchEvent(new Event('input', {{ bubbles: true }}));
                    manualInput.dispatchEvent(new Event('change', {{ bubbles: true }}));
                    manualInput.focus();
                    manualInput.blur();
                }}
                
                // Force Streamlit rerun by changing a widget value
                setTimeout(function() {{
                    // Try to find and click the reconstruct button
                    let buttons = document.querySelectorAll('button');
                    let reconstructBtn = null;
                    
                    for (let btn of buttons) {{
                        if (btn.textContent.includes('Reconstruct Sentence') || 
                            btn.textContent.includes('🔧')) {{
                            reconstructBtn = btn;
                            break;
                        }}
                    }}
                    
                    if (reconstructBtn) {{
                        reconstructBtn.click();
                        document.getElementById('gpt_processing_{unique_id}').innerHTML = 
                            '<strong>✅ Processing "' + speechText + '" with GPT!</strong><br><span style="color: #4CAF50;">Generating complete sentence...</span>';
                    }} else {{
                        // Alternative: try to trigger a rerun by updating page
                        document.getElementById('gpt_processing_{unique_id}').innerHTML = 
                            '<strong>📝 Speech captured: "' + speechText + '"</strong><br><span style="color: #666;">Click "Reconstruct Sentence" below to process with GPT</span>';
                        
                        // Flash the reconstruct button if found
                        setTimeout(function() {{
                            let allButtons = document.querySelectorAll('button');
                            for (let btn of allButtons) {{
                                if (btn.textContent.includes('Reconstruct') || btn.textContent.includes('🔧')) {{
                                    btn.style.animation = 'pulse 1s infinite';
                                    btn.style.boxShadow = '0 0 20px #4CAF50';
                                    setTimeout(() => {{
                                        btn.style.animation = '';
                                        btn.style.boxShadow = '';
                                    }}, 3000);
                                    break;
                                }}
                            }}
                        }}, 100);
                    }}
                }}, 1000);
            }}
            
            function startSpeechRecognition_{unique_id}() {{
                if (recognition_{unique_id} === null) {{
                    if (!initSpeechRecognition_{unique_id}()) {{
                        return;
                    }}
                }}
                
                if (!isListening_{unique_id}) {{
                    try {{
                        recognition_{unique_id}.start();
                    }} catch (error) {{
                        console.error('Speech recognition error:', error);
                        document.getElementById('status_text_{unique_id}').innerHTML = '❌ Error starting recognition';
                        document.getElementById('speech_status_{unique_id}').style.background = '#ffebee';
                    }}
                }}
            }}
            
            function stopSpeechRecognition_{unique_id}() {{
                if (recognition_{unique_id} && isListening_{unique_id}) {{
                    recognition_{unique_id}.stop();
                }}
                
                // Clear timeout if exists
                if (speechTimeout_{unique_id}) {{
                    clearTimeout(speechTimeout_{unique_id});
                }}
            }}
            
            // Initialize on load and check browser support
            window.addEventListener('load', function() {{
                if (!('webkitSpeechRecognition' in window) && !('SpeechRecognition' in window)) {{
                    document.getElementById('speech_status_{unique_id}').style.display = 'block';
                    document.getElementById('status_text_{unique_id}').innerHTML = '⚠️ Speech recognition not supported. Please use text input instead.';
                    document.getElementById('speech_status_{unique_id}').style.background = '#fff3cd';
                    document.getElementById('start_speech_{unique_id}').disabled = true;
                    document.getElementById('start_speech_{unique_id}').style.opacity = '0.5';
                }}
            }});
        </script>
    </div>
    """
    return js_code

def show_speech_to_text_interface():
    """Show speech-to-text interface with sentence reconstruction"""
    st.markdown("### 🎤 Speech-to-Text with Sentence Reconstruction")
    st.markdown("Speak or type broken words and let AI help complete your sentences!")
    
    # Information box
    st.info("""
    💡 **How it works:**
    1. **Voice Input**: Click 'Start Listening' and speak your broken words
    2. **Text Input**: Type your broken words in the text area below
    3. The system will automatically reconstruct them into complete sentences
    4. Use the 'Speak' button to hear the result
    5. Try the quick example buttons for testing
    
    **Browser Speech Recognition**: Works best in Chrome/Edge browsers. Allow microphone access when prompted.
    """)
    
    # Add speech recognition component
    st.markdown("#### 🎙️ Voice Input (Browser Speech Recognition)")
    components.html(speech_recognition_component(), height=200)
    
    # Check for speech recognition result and auto-process
    if hasattr(st.session_state, 'speech_detected') and st.session_state.speech_detected:
        # Reset the flag
        st.session_state.speech_detected = False
        if st.session_state.get('speech_input'):
            # Auto-process the speech input
            with st.spinner("Processing speech with GPT..."):
                reconstructed = reconstruct_sentence_with_gpt(st.session_state.speech_input)
                st.session_state.reconstructed_sentence = reconstructed
                st.session_state.stt_result = st.session_state.speech_input
                
                # Add to history
                if 'stt_history' not in st.session_state:
                    st.session_state.stt_history = []
                
                st.session_state.stt_history.append({
                    'original': st.session_state.speech_input,
                    'reconstructed': reconstructed,
                    'timestamp': datetime.now().strftime("%H:%M:%S")
                })
                st.success(f"Voice input processed: '{st.session_state.speech_input}' → '{reconstructed}'")
    
    st.markdown("---")
    
    # Create two columns for the interface
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("#### ✏️ Text Input (Backup Method)")
        
        # Manual input as backup method
        manual_input = st.text_area(
            "Enter your broken words here:",
            placeholder="e.g., eat rice hungry, toilet go, help me please",
            key="manual_stt_input",
            height=100,
            value=st.session_state.get('manual_stt_input', ''),
            help="Type broken words here if voice input doesn't work"
        )
        
        # Auto-reconstruct when user types and input changes
        if manual_input and manual_input != st.session_state.get('last_manual_input', ''):
            st.session_state.last_manual_input = manual_input
            if manual_input.strip():  # Only if there's actual content
                with st.spinner("Reconstructing sentence..."):
                    reconstructed = reconstruct_sentence_with_gpt(manual_input)
                    st.session_state.reconstructed_sentence = reconstructed
                    st.session_state.stt_result = manual_input
                    
                    # Add to history
                    if 'stt_history' not in st.session_state:
                        st.session_state.stt_history = []
                    
                    st.session_state.stt_history.append({
                        'original': manual_input,
                        'reconstructed': reconstructed,
                        'timestamp': datetime.now().strftime("%H:%M:%S")
                    })
                st.rerun()
        
        # Manual reconstruct button
        if st.button("🔧 Reconstruct Sentence", key="manual_reconstruct"):
            if manual_input:
                with st.spinner("Reconstructing sentence..."):
                    reconstructed = reconstruct_sentence_with_gpt(manual_input)
                    st.session_state.reconstructed_sentence = reconstructed
                    st.session_state.stt_result = manual_input
                    
                    # Add to history
                    if 'stt_history' not in st.session_state:
                        st.session_state.stt_history = []
                        
                    st.session_state.stt_history.append({
                        'original': manual_input,
                        'reconstructed': reconstructed,
                        'timestamp': datetime.now().strftime("%H:%M:%S")
                    })
                st.rerun()
            else:
                st.warning("Please enter some words first!")
        
        # Add some example buttons for quick testing
        st.markdown("##### 🔄 Quick Examples:")
        
        col1_1, col1_2 = st.columns(2)
        with col1_1:
            if st.button("eat rice hungry", key="example1"):
                st.session_state.manual_stt_input = "eat rice hungry"
                st.rerun()
            
            if st.button("toilet go", key="example2"):
                st.session_state.manual_stt_input = "toilet go"
                st.rerun()
        
        with col1_2:
            if st.button("help me please", key="example3"):
                st.session_state.manual_stt_input = "help me please"
                st.rerun()
            
            if st.button("tired sleep bed", key="example4"):
                st.session_state.manual_stt_input = "tired sleep bed"
                st.rerun()
    
    with col2:
        st.markdown("#### 💬 Reconstructed Sentence")
        
        if st.session_state.get('reconstructed_sentence'):
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #4CAF50, #45a049); color: white; padding: 1.5rem; border-radius: 15px; text-align: center; font-size: 1.2rem; margin-bottom: 1rem;">
                <strong>{st.session_state.reconstructed_sentence}</strong>
            </div>
            """, unsafe_allow_html=True)
            
            # Add text-to-speech for reconstructed sentence
            components.html(text_to_speech_component(st.session_state.reconstructed_sentence), height=80)
            
            # Action buttons
            col2_1, col2_2 = st.columns(2)
            
            with col2_1:
                if st.button("✅ Use This Sentence", key="use_reconstructed"):
                    st.session_state.current_sentence = st.session_state.reconstructed_sentence
                    st.session_state.final_sentence = st.session_state.reconstructed_sentence
                    st.success("Sentence added to your communication!")
            
            with col2_2:
                if st.button("📝 Add to Sentence Builder", key="add_to_builder"):
                    words = st.session_state.reconstructed_sentence.split()
                    # Add meaningful words to sentence builder
                    meaningful_words = [w.strip('.,!?') for w in words if len(w) > 2 and w.lower() not in ['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by']]
                    if 'sentence_words' not in st.session_state:
                        st.session_state.sentence_words = []
                    st.session_state.sentence_words.extend(meaningful_words[:5])  # Limit to 5 words
                    st.success("Words added to sentence builder!")
        else:
            st.markdown("""
            <div style="background: #f0f0f0; padding: 1.5rem; border-radius: 15px; text-align: center; color: #666; margin-bottom: 1rem;">
                No words typed yet. Type your words above and they will be automatically reconstructed.
            </div>
            """, unsafe_allow_html=True)
    
    # Show original input if available
    if st.session_state.get('stt_result'):
        st.markdown("#### 📝 What you typed:")
        st.markdown(f"""
        <div style="background: #e3f2fd; padding: 1rem; border-radius: 10px; color: #1976d2; font-style: italic;">
            Original: "{st.session_state.stt_result}"
        </div>
        """, unsafe_allow_html=True)
    
    # History section
    if st.session_state.get('stt_history'):
        st.markdown("#### 📚 Recent History")
        
        # Show only last 5 entries
        recent_history = st.session_state.stt_history[-5:]
        
        for i, entry in enumerate(reversed(recent_history)):
            with st.expander(f"🕐 {entry['timestamp']} - \"{entry['original'][:30]}{'...' if len(entry['original']) > 30 else ''}\""):
                st.markdown(f"**Original:** {entry['original']}")
                st.markdown(f"**Reconstructed:** {entry['reconstructed']}")
                
                # Add speak button for history items
                components.html(text_to_speech_component(entry['reconstructed']), height=60)
        
        if st.button("🗑️ Clear History", key="clear_stt_history"):
            st.session_state.stt_history = []
            st.rerun()
    
    # Examples section
    with st.expander("💡 Example Phrases to Try"):
        st.markdown("""
        **Basic Needs:**
        - "eat rice hungry" → "I want to eat rice because I am hungry."
        - "drink water thirsty" → "I want to drink water because I am thirsty."
        - "toilet go" → "I need to go to the toilet."
        - "sleep tired" → "I want to sleep because I am tired."
        
        **Requests:**
        - "help me please" → "Please help me."
        - "book read" → "I want to read a book."
        - "tv watch" → "I want to watch TV."
        
        **Feelings:**
        - "happy me" → "I am happy."
        - "sad feel" → "I feel sad."
        - "angry very" → "I am very angry."
        
        **Activities:**
        - "park go play" → "I want to go to the park and play."
        - "music listen" → "I want to listen to music."
        - "game play fun" → "I want to play a fun game."
        """)

def show_aac_assistant():
    """Show the main AAC Assistant application with enhanced features"""
    # Enhanced CSS for better styling
    st.markdown("""
    <style>
        .stApp {
            background: linear-gradient(135deg, #e0f2fe 0%, #b3e5fc 50%, #81d4fa 100%);
        }
        
        .main-header {
            text-align: center;
            padding: 1rem 0;
            margin-bottom: 2rem;
        }
        
        .main-header h1 {
            color: #1e40af;
            font-size: 2.5rem;
            margin-bottom: 0.5rem;
            text-shadow: 1px 1px 2px rgba(255,255,255,0.5);
        }
        
        .main-header p {
            color: #1e3a8a;
            font-size: 1.1rem;
            text-shadow: 1px 1px 2px rgba(255,255,255,0.5);
        }
        
        .content-card {
            background: #ffffff;
            border-radius: 16px;
            box-shadow: 0 8px 20px rgba(0,0,0,0.06);
            padding: 1.5rem;
            margin-bottom: 1rem;
            height: 100%;
        }
        
        .sentence-display {
            font-size: 1.4rem;
            padding: 2rem;
            background: linear-gradient(135deg, #4CAF50, #45a049);
            color: white;
            border-radius: 15px;
            text-align: center;
            min-height: 120px;
            display: flex;
            align-items: center;
            justify-content: center;
            margin-bottom: 1rem;
            box-shadow: 0 6px 20px rgba(76, 175, 80, 0.3);
            transition: transform 0.3s ease;
        }
        
        .pictogram-display {
            font-size: 2.5rem;
            line-height: 1.4;
            padding: 2rem;
            background: linear-gradient(135deg, #667eea, #764ba2);
            color: white;
            border-radius: 15px;
            text-align: center;
            min-height: 120px;
            display: flex;
            align-items: center;
            justify-content: center;
            margin-bottom: 1rem;
            box-shadow: 0 6px 20px rgba(102, 126, 234, 0.3);
        }
        
        .detection-container {
            background: linear-gradient(135deg, #f8f9ff, #e8ecff);
            border-radius: 15px;
            padding: 1.5rem;
            min-height: 200px;
            max-height: 400px;
            overflow-y: auto;
        }
        
        .detection-item {
            background: #ffffff;
            padding: 0.75rem 1rem;
            margin: 0.5rem 0;
            border-radius: 10px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-left: 4px solid #667eea;
            box-shadow: 0 2px 8px rgba(0,0,0,0.05);
        }
        
        .confidence-badge {
            background: linear-gradient(45deg, #4CAF50, #45a049);
            color: white;
            padding: 0.3rem 0.7rem;
            border-radius: 15px;
            font-size: 0.85rem;
            font-weight: bold;
        }
        
        .section-header {
            font-size: 1.2rem;
            font-weight: bold;
            color: #667eea;
            margin-bottom: 1rem;
            padding-bottom: 0.5rem;
            border-bottom: 2px solid #e8ecff;
        }
    </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🗣️ Enhanced AAC Assistant with Text-to-Speech</h1>
        <p>Object Detection + Enhanced Pictograms + AI-Generated Sentences + Voice Output</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar controls
    st.sidebar.title("🎛️ Controls")
    show_user_info()
    st.sidebar.markdown("---")
    
    # Model loading
    if not st.session_state.model_loaded:
        if st.sidebar.button("🔄 Load YOLO Model"):
            with st.spinner("Loading YOLO model..."):
                st.session_state.model = load_yolo_model()
                if st.session_state.model:
                    st.session_state.model_loaded = True
                    st.sidebar.success("✅ Model loaded successfully!")
                else:
                    st.sidebar.error("❌ Failed to load model")
    
    # Configuration
    st.sidebar.subheader("⚙️ Settings")
    conf_threshold = st.sidebar.slider(
        "Confidence Threshold", 
        0.1, 1.0, 
        CONFIG['CONF_THRESHOLD'], 
        0.05
    )
    CONFIG['CONF_THRESHOLD'] = conf_threshold
    
    # API Key status
    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        st.sidebar.success("✅ OpenAI API key found")
    else:
        st.sidebar.warning("⚠️ OpenAI API key not found")
        st.sidebar.info("Set OPENAI_API_KEY environment variable for AI sentences")
    
    # Enhanced main layout with tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📸 Camera & Detection", "🖼️ Enhanced Pictograms", "🔤 Enhanced Sentence Builder", "🎤 Speech-to-Text"])
    
    with tab1:
        # Camera and detection tab
        camera_col, results_col = st.columns([2, 3])
        
        with camera_col:
            st.markdown('<div class="content-card">', unsafe_allow_html=True)
            st.subheader("📸 Camera Input")
            
            input_method = st.radio(
                "Choose input method:",
                ["📷 Take Photo", "📁 Upload Image"]
            )
            
            if input_method == "📷 Take Photo":
                camera_input = st.camera_input("Take a photo")
                
                if camera_input and st.session_state.model_loaded:
                    image = Image.open(camera_input)
                    img_array = np.array(image)
                    img_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                    
                    with st.spinner("Detecting objects..."):
                        detections = detect_objects_in_image(img_cv, st.session_state.model)
                        st.session_state.last_detections = detections
                        
                        # Auto-add detected objects to sentence words
                        for detection in detections:
                            if detection['label'] not in st.session_state.sentence_words:
                                st.session_state.sentence_words.append(detection['label'])
                    
                    img_with_detections = draw_detections_on_image(img_cv, detections)
                    st.image(img_with_detections, caption="Detected Objects", use_container_width=True)
            
            elif input_method == "📁 Upload Image":
                uploaded_file = st.file_uploader(
                    "Choose an image...", 
                    type=['png', 'jpg', 'jpeg']
                )
                
                if uploaded_file and st.session_state.model_loaded:
                    image = Image.open(uploaded_file)
                    img_array = np.array(image)
                    img_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                    
                    with st.spinner("Detecting objects..."):
                        detections = detect_objects_in_image(img_cv, st.session_state.model)
                        st.session_state.last_detections = detections
                        
                        for detection in detections:
                            if detection['label'] not in st.session_state.sentence_words:
                                st.session_state.sentence_words.append(detection['label'])
                    
                    img_with_detections = draw_detections_on_image(img_cv, detections)
                    st.image(img_with_detections, caption="Detected Objects", use_container_width=True)
            
            st.markdown('</div>', unsafe_allow_html=True)
        
        with results_col:
            st.markdown("## 🎨 Results")
            
            sent_col, picto_col, detect_col = st.columns([1, 1, 1])
            
            with sent_col:
                st.markdown('<div class="section-header">💬 Generated Sentence</div>', unsafe_allow_html=True)
                st.markdown(f'''
                <div class="sentence-display">
                    {st.session_state.current_sentence}
                </div>
                ''', unsafe_allow_html=True)
                
                # Add text-to-speech for current sentence
                components.html(text_to_speech_component(st.session_state.current_sentence), height=80)
                
                if st.button("✨ Generate New Sentence", key="generate_btn") and st.session_state.last_detections:
                    with st.spinner("Generating..."):
                        object_names = [d['label'] for d in st.session_state.last_detections]
                        picto_names = [k for k, v in PICTOGRAM_MAP.items() if k in object_names]
                        
                        new_sentence = generate_gpt_sentence(object_names, picto_names)
                        st.session_state.current_sentence = new_sentence
                        st.session_state.last_gpt_time = time.time()
                        st.rerun()
            
            with picto_col:
                st.markdown('<div class="section-header">🖼️ Pictograms</div>', unsafe_allow_html=True)
                if st.session_state.last_detections:
                    pictograms = format_pictograms(st.session_state.last_detections)
                    st.markdown(f'''
                    <div class="pictogram-display">
                        {pictograms}
                    </div>
                    ''', unsafe_allow_html=True)
                else:
                    st.markdown('''
                    <div class="pictogram-display">
                        🎯<br>Ready to detect objects...
                    </div>
                    ''', unsafe_allow_html=True)
            
            with detect_col:
                st.markdown('<div class="section-header">🔍 Detected Objects</div>', unsafe_allow_html=True)
                st.markdown('<div class="detection-container">', unsafe_allow_html=True)
                if st.session_state.last_detections:
                    for i, detection in enumerate(st.session_state.last_detections[:CONFIG['MAX_DETECTIONS_DISPLAY']]):
                        confidence_percent = int(detection['confidence'] * 100)
                        st.markdown(f'''
                        <div class="detection-item"> 
                            <span><strong>{detection['label']}</strong></span>
                            <span class="confidence-badge">{confidence_percent}%</span>
                        </div>
                        ''', unsafe_allow_html=True)
                    
                    if len(st.session_state.last_detections) > CONFIG['MAX_DETECTIONS_DISPLAY']:
                        st.info(f"Showing top {CONFIG['MAX_DETECTIONS_DISPLAY']} detections")
                else:
                    st.markdown('''
                    <div style="text-align: center; padding: 2rem; color: #666;">
                        <p>🔍 No objects detected yet</p>
                        <p style="font-size: 0.9rem;">Upload an image or take a photo to get started!</p>
                    </div>
                    ''', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)
    
    with tab2:
        show_enhanced_pictogram_grid()
    
    with tab3:
        show_enhanced_sentence_builder()
    
    with tab4:
        show_speech_to_text_interface()
    
    # Enhanced Status bar
    st.markdown("---")
    st.markdown("### 📊 System Status")
    status_col1, status_col2, status_col3, status_col4, status_col5 = st.columns(5)
    
    with status_col1:
        model_status = "✅ Loaded" if st.session_state.model_loaded else "❌ Not loaded"
        st.markdown(f"""
        <div style="text-align: center; padding: 1rem; background: {'#e8f5e8' if st.session_state.model_loaded else '#ffe8e8'}; border-radius: 10px;">
            <strong>YOLO Model</strong><br>{model_status}
        </div>
        """, unsafe_allow_html=True)
    
    with status_col2:
        api_status = "✅ Available" if openai_key else "❌ Not configured"
        st.markdown(f"""
        <div style="text-align: center; padding: 1rem; background: {'#e8f5e8' if openai_key else '#ffe8e8'}; border-radius: 10px;">
            <strong>AI API</strong><br>{api_status}
        </div>
        """, unsafe_allow_html=True)
    
    with status_col3:
        detections_count = len(st.session_state.last_detections)
        st.markdown(f"""
        <div style="text-align: center; padding: 1rem; background: #e8ecff; border-radius: 10px;">
            <strong>Detections</strong><br>{detections_count} objects
        </div>
        """, unsafe_allow_html=True)
    
    with status_col4:
        sentence_words_count = len(st.session_state.sentence_words)
        st.markdown(f"""
        <div style="text-align: center; padding: 1rem; background: #f0f8ff; border-radius: 10px;">
            <strong>Sentence Words</strong><br>{sentence_words_count} words
        </div>
        """, unsafe_allow_html=True)
    
    with status_col5:
        templates_count = len(OBJECT_TEMPLATES)
        st.markdown(f"""
        <div style="text-align: center; padding: 1rem; background: #fff0f5; border-radius: 10px;">
            <strong>Templates</strong><br>{templates_count} available
        </div>
        """, unsafe_allow_html=True)
    
    # Enhanced Instructions
    with st.expander("ℹ️ How to Use the Enhanced AAC Assistant with Text-to-Speech"):
        st.markdown("""
        ### 🚀 Quick Start Guide
        
        **Step 1: Setup**
        - Click '🔄 Load YOLO Model' in the sidebar first
        - Ensure OpenAI API key is configured for AI sentences
        - Enable audio in your browser for full functionality
        
        **Step 2: Choose Communication Method**
        - **Camera & Detection**: Upload images or take photos to detect objects automatically
        - **Enhanced Pictograms**: Browse 11 comprehensive ARASAAC pictogram categories 
        - **Enhanced Sentence Builder**: Build and manage your communication with multiple generation options
        - **Speech-to-Text**: Type broken words and let AI reconstruct them into complete sentences
        
        **Step 3: Build and Speak Your Message**
        - Detected objects are automatically added to your sentence
        - Click pictogram words to add them to your sentence
        - Choose from multiple sentence generation methods:
          - **Simple Sentence**: Basic grammatical rules
          - **SLP Sentence**: Professional Speech-Language Pathologist style
          - **From Objects**: Template-based sentences from detected objects
          - **Random Template**: Explore pre-defined sentence patterns
        - **Click the 🔊 Speak button to hear your sentence spoken aloud**
        
        ### 🎤 Speech-to-Text Features
        - **Type Input**: Simply type broken words in the text area
        - **Auto-Reconstruction**: Sentences are automatically reconstructed as you type
        - **AI Reconstruction**: Advanced GPT-powered sentence completion and grammar correction
        - **Fallback Rules**: Rule-based reconstruction when AI is unavailable
        - **History Tracking**: Keep track of your recent attempts
        - **Integration**: Add reconstructed sentences to other communication tools
        
        ### 🗣️ Speech-to-Text Examples
        **What you type → What it becomes:**
        - "eat rice hungry" → "I want to eat rice because I am hungry."
        - "toilet go" → "I need to go to the toilet."
        - "drink water thirsty" → "I want to drink water because I am thirsty."
        - "help me please" → "Please help me."
        - "tired sleep bed" → "I am tired and want to sleep in bed."
        - "park go play" → "I want to go to the park and play."
        
        ### 🎯 Text-to-Speech Features
        - **Automatic Speech**: No audio controls - just click speak and listen
        - **AAC-Optimized Settings**: Slower speech rate for better comprehension
        - **Visual Feedback**: Button shows "Speaking..." during playback
        - **Browser-Based**: Uses your device's built-in speech synthesis
        - **Multiple Locations**: Speak buttons for current words, generated sentences, and main results
        
        ### 🔊 Tips for Best Results
        **Speech-to-Text Tips:**
        - Type simple words even if incomplete
        - Don't worry about grammar - the AI will fix it
        - Try the example buttons to see how it works
        - Watch for automatic reconstruction as you type
        
        **General Tips:**
        - Make sure your device volume is turned up
        - Works best with modern browsers (Chrome, Firefox, Safari, Edge)
        - Speech will automatically stop if you click speak again
        - Build sentences word by word using pictograms
        - Try different sentence generation methods to find your preferred style
        - Combine detected objects with manually selected pictograms
        """)

def main():
    """Main application entry point"""
    init_session_state()
    
    if not st.session_state.authenticated:
        if not check_session():
            show_login_page()
            return
    
    show_aac_assistant()

if __name__ == "__main__":
    main()