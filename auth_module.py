"""
Authentication Module for AAC Assistant
Provides user registration, login, session management, and database operations
"""

import streamlit as st
import hashlib
import sqlite3
from datetime import datetime, timedelta
import re
import time

class AuthManager:
    """Handle user authentication and database operations"""
    
    def __init__(self, db_path='aac_users.db', session_timeout_hours=24):
        self.db_path = db_path
        self.session_timeout_hours = session_timeout_hours
        self.init_database()
    
    def init_database(self):
        """Initialize SQLite database for user management"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Create users table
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
            
            # Create user sessions table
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
            
            # Create user preferences table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS user_preferences (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER UNIQUE,
                    conf_threshold REAL DEFAULT 0.45,
                    max_detections INTEGER DEFAULT 10,
                    preferred_pictograms TEXT,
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
            # Validation
            if not username or len(username) < 3:
                return False, "Username must be at least 3 characters long"
            
            if not self.validate_email(email):
                return False, "Please enter a valid email address"
            
            is_valid, msg = self.validate_password(password)
            if not is_valid:
                return False, msg
            
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Check if user exists
            cursor.execute("SELECT id FROM users WHERE username = ? OR email = ?", (username, email))
            if cursor.fetchone():
                conn.close()
                return False, "Username or email already exists"
            
            # Create user
            password_hash = self.hash_password(password)
            cursor.execute('''
                INSERT INTO users (username, email, password_hash, full_name)
                VALUES (?, ?, ?, ?)
            ''', (username, email, password_hash, full_name))
            
            user_id = cursor.lastrowid
            
            # Create default preferences
            cursor.execute('''
                INSERT INTO user_preferences (user_id)
                VALUES (?)
            ''', (user_id,))
            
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
            
            if user and user[4]:  # Check if user exists and is active
                user_id = user[0]
                
                # Update last login
                cursor.execute('''
                    UPDATE users SET last_login = CURRENT_TIMESTAMP WHERE id = ?
                ''', (user_id,))
                
                # Create session token
                session_token = hashlib.sha256(f"{user_id}{datetime.now()}".encode()).hexdigest()
                expires_at = datetime.now() + timedelta(hours=self.session_timeout_hours)
                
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
    
    def get_user_preferences(self, user_id):
        """Get user preferences"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT conf_threshold, max_detections, preferred_pictograms
                FROM user_preferences WHERE user_id = ?
            ''', (user_id,))
            
            prefs = cursor.fetchone()
            conn.close()
            
            if prefs:
                return {
                    'conf_threshold': prefs[0],
                    'max_detections': prefs[1],
                    'preferred_pictograms': prefs[2]
                }
            else:
                return None
                
        except Exception as e:
            return None
    
    def update_user_preferences(self, user_id, conf_threshold, max_detections):
        """Update user preferences"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                UPDATE user_preferences 
                SET conf_threshold = ?, max_detections = ?
                WHERE user_id = ?
            ''', (conf_threshold, max_detections, user_id))
            
            conn.commit()
            conn.close()
            return True
            
        except Exception as e:
            return False

def apply_auth_css():
    """Apply custom CSS styling for authentication forms"""
    st.markdown(
        """
        <style>
        /* Enhanced form styling */
        .stTextInput > div > div > input {
            border-radius: 12px;
            padding: 12px 16px;
            border: 2px solid #e1e5e9;
            font-size: 16px;
            transition: all 0.3s ease;
            background: #f8f9fa;
        }
        
        .stTextInput > div > div > input:focus {
            border-color: #667eea;
            box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
            background: white;
        }
        
        .stButton > button {
            border-radius: 25px;
            background: linear-gradient(45deg, #667eea, #764ba2);
            color: white;
            font-weight: 600;
            padding: 12px 32px;
            font-size: 16px;
            border: none;
            transition: all 0.3s ease;
            box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
        }
        
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 25px rgba(102, 126, 234, 0.4);
            background: linear-gradient(45deg, #5a6fd8, #6a4190);
        }
        
        /* Auth container styling */
        .auth-container {
            max-width: 450px;
            margin: 2rem auto;
            padding: 2.5rem;
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            border: 1px solid #e1e5e9;
        }
        
        .auth-header {
            text-align: center;
            margin-bottom: 2rem;
            color: #667eea;
            font-size: 2.2rem;
            font-weight: 700;
            text-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        
        .auth-form {
            background: linear-gradient(135deg, #f8f9fa, #ffffff);
            padding: 2rem;
            border-radius: 15px;
            margin: 1.5rem 0;
            border: 1px solid #e9ecef;
            box-shadow: inset 0 2px 4px rgba(0,0,0,0.05);
        }
        
        /* Success and error message styling */
        .stAlert {
            border-radius: 12px;
            padding: 12px 16px;
            border: none;
            font-weight: 500;
        }
        
        /* User welcome styling */
        .user-welcome {
            background: linear-gradient(135deg, #667eea, #764ba2);
            color: white;
            padding: 1.5rem;
            border-radius: 15px;
            text-align: center;
            margin-bottom: 1.5rem;
            box-shadow: 0 8px 25px rgba(102, 126, 234, 0.3);
        }
        
        .user-welcome h3 {
            margin: 0 0 0.5rem 0;
            font-size: 1.3rem;
        }
        
        .user-welcome p {
            margin: 0.25rem 0;
            opacity: 0.9;
        }
        
        /* Form labels */
        .stTextInput > label {
            font-weight: 600;
            color: #495057;
            margin-bottom: 0.5rem;
        }
        
        /* Responsive design */
        @media (max-width: 768px) {
            .auth-container {
                margin: 1rem;
                padding: 1.5rem;
            }
            
            .auth-header {
                font-size: 1.8rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True
    )

def init_auth_session_state():
    """Initialize authentication session state variables"""
    if 'authenticated' not in st.session_state:
        st.session_state.authenticated = False
    if 'user_info' not in st.session_state:
        st.session_state.user_info = None
    if 'session_token' not in st.session_state:
        st.session_state.session_token = None
    if 'auth_mode' not in st.session_state:
        st.session_state.auth_mode = 'login'  # 'login' or 'register'

def show_auth_page(auth_manager):
    """Show authentication page (login/register)"""
    apply_auth_css()
    
    st.markdown("""
    <div class="main-header">
        <h1>🗣️ AAC Assistant</h1>
        <p>Please login or create an account to continue</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Auth mode toggle
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔑 Login", use_container_width=True):
            st.session_state.auth_mode = 'login'
    with col2:
        if st.button("📝 Sign Up", use_container_width=True):
            st.session_state.auth_mode = 'register'
    
    st.markdown("---")
    
    if st.session_state.auth_mode == 'login':
        show_login_form(auth_manager)
    else:
        show_register_form(auth_manager)

def show_login_form(auth_manager):
    """Show login form"""
    st.markdown("<div class='auth-header'>🔑 Login</div>", unsafe_allow_html=True)
    
    with st.form("login_form"):
        st.markdown("<div class='auth-form'>", unsafe_allow_html=True)
        
        username = st.text_input("👤 Username or Email", placeholder="Enter your username or email")
        password = st.text_input("🔒 Password", type="password", placeholder="Enter your password")
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        submitted = st.form_submit_button("🚀 Login", use_container_width=True)
        
        if submitted:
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

def show_register_form(auth_manager):
    """Show registration form"""
    st.markdown("<div class='auth-header'>📝 Create Account</div>", unsafe_allow_html=True)
    
    with st.form("register_form"):
        st.markdown("<div class='auth-form'>", unsafe_allow_html=True)
        
        full_name = st.text_input("👤 Full Name", placeholder="Enter your full name")
        username = st.text_input("🆔 Username", placeholder="Choose a username")
        email = st.text_input("📧 Email", placeholder="Enter your email address")
        password = st.text_input("🔒 Password", type="password", placeholder="Create a password")
        confirm_password = st.text_input("🔒 Confirm Password", type="password", placeholder="Confirm your password")
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        submitted = st.form_submit_button("🎉 Create Account", use_container_width=True)
        
        if submitted:
            if all([full_name, username, email, password, confirm_password]):
                if password != confirm_password:
                    st.error("❌ Passwords do not match")
                else:
                    with st.spinner("Creating your account..."):
                        success, result = auth_manager.register_user(username, email, password, full_name)
                    
                    if success:
                        st.success(f"✅ {result}")
                        st.info("🎉 Account created successfully! Please login with your credentials.")
                        st.session_state.auth_mode = 'login'
                        time.sleep(2)
                        st.rerun()
                    else:
                        st.error(f"❌ {result}")
            else:
                st.error("⚠️ Please fill in all fields")

def check_session(auth_manager):
    """Check if user session is valid"""
    if st.session_state.session_token:
        valid, user_info = auth_manager.validate_session(st.session_state.session_token)
        if valid:
            st.session_state.authenticated = True
            st.session_state.user_info = user_info
            return True
        else:
            # Session expired
            st.session_state.authenticated = False
            st.session_state.user_info = None
            st.session_state.session_token = None
            return False
    return False

def show_user_info(auth_manager):
    """Show user information in sidebar"""
    if st.session_state.user_info:
        user = st.session_state.user_info
        st.sidebar.markdown(f"""
        <div class="user-welcome">
            <h3>👋 Welcome!</h3>
            <p><strong>{user['full_name'] or user['username']}</strong></p>
            <p>📧 {user['email']}</p>
        </div>
        """, unsafe_allow_html=True)
        
        if st.sidebar.button("🚪 Logout", use_container_width=True):
            if auth_manager.logout_user(st.session_state.session_token):
                st.session_state.authenticated = False
                st.session_state.user_info = None
                st.session_state.session_token = None
                st.rerun()




