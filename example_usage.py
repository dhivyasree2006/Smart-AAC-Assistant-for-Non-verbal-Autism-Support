"""
Example usage of the authentication module
This demonstrates how to integrate the auth system into a new Streamlit application
"""

import streamlit as st
from auth_module import AuthManager, init_auth_session_state, show_auth_page, check_session, show_user_info

# Initialize the authentication manager
auth_manager = AuthManager(db_path='example_users.db', session_timeout_hours=24)

# Initialize session state
init_auth_session_state()

# Page configuration
st.set_page_config(
    page_title="Example App with Auth",
    page_icon="🔐",
    layout="wide"
)

def main_app():
    """Main application content for authenticated users"""
    st.title("🔐 Example Application with Authentication")
    
    # Show user info in sidebar
    show_user_info(auth_manager)
    
    st.success("🎉 You are now logged in!")
    
    # Your application content goes here
    st.header("Welcome to the Protected Area")
    st.write("This content is only visible to authenticated users.")
    
    # Example features
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Dashboard")
        st.metric("Active Users", "1")
        st.metric("Total Sessions", "1")
    
    with col2:
        st.subheader("⚙️ Settings")
        if st.button("🔧 Configure"):
            st.info("Settings panel would open here")
    
    # Example form
    with st.form("example_form"):
        st.subheader("📝 Example Form")
        name = st.text_input("Your Name")
        message = st.text_area("Message")
        submitted = st.form_submit_button("Submit")
        
        if submitted:
            st.success(f"Hello {name}! Your message: {message}")

def main():
    """Main application entry point"""
    # Check if user has valid session
    if not st.session_state.authenticated:
        if not check_session(auth_manager):
            show_auth_page(auth_manager)
            return
    
    # Show main application for authenticated users
    main_app()

if __name__ == "__main__":
    main()




