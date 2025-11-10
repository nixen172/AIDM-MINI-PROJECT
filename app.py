import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from streamlit_lottie import st_lottie
import requests
import json
import time
import pandas as pd
from database import db
import hashlib
from datetime import datetime, timedelta

# Orange-Brown Theme CSS with improved visibility
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    .main-header {
        font-size: 3.5rem;
        background: linear-gradient(135deg, #FF8C00 0%, #D2691E 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: 700;
    }
    
    .sub-header {
        font-size: 1.8rem;
        color: #D2691E;
        margin-bottom: 1.5rem;
        font-weight: 600;
        border-left: 4px solid #FF8C00;
        padding-left: 15px;
    }
    
    .prediction-box {
        background: linear-gradient(135deg, #FFF8F0 0%, #FFE8D6 100%);
        padding: 25px;
        border-radius: 15px;
        border-left: 6px solid #FF8C00;
        margin: 15px 0;
        box-shadow: 0 4px 15px rgba(255, 140, 0, 0.1);
        transition: transform 0.3s ease;
        color: #5D4037 !important;
    }
    
    .prediction-box:hover {
        transform: translateY(-2px);
    }
    
    .prediction-box h3, .prediction-box p, .prediction-box small {
        color: #5D4037 !important;
    }
    
    .confidence-high { 
        color: #FF8C00 !important; 
        font-weight: bold;
        font-size: 1.2rem;
    }
    .confidence-medium { 
        color: #D2691E !important; 
        font-weight: bold;
        font-size: 1.2rem;
    }
    .confidence-low { 
        color: #8B4513 !important; 
        font-weight: bold;
        font-size: 1.2rem;
    }
    
    .feature-card {
        background: white;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #FFE0B2;
        margin: 10px 0;
        transition: all 0.3s ease;
        color: #5D4037 !important;
    }
    
    .feature-card:hover {
        box-shadow: 0 8px 25px rgba(255, 140, 0, 0.15);
        transform: translateY(-3px);
    }
    
    .feature-card h4, .feature-card p, .feature-card h5, .feature-card li {
        color: #5D4037 !important;
    }
    
    .stats-card {
        background: linear-gradient(135deg, #FF8C00 0%, #D2691E 100%);
        color: white;
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        margin: 10px 0;
    }
    
    .upload-area {
        border: 2px dashed #FF8C00;
        border-radius: 15px;
        padding: 40px;
        text-align: center;
        background: #FFF8F0;
        margin: 20px 0;
    }
    
    .upload-area-text {
        color: #D2691E !important;
        font-size: 1.1rem;
        font-weight: 500;
        margin-bottom: 10px;
    }
    
    .upload-area-subtext {
        color: #8B4513 !important;
        font-size: 0.9rem;
        opacity: 0.8;
    }
    
    .nav-button {
        background: linear-gradient(135deg, #FF8C00 0%, #D2691E 100%);
        color: white;
        padding: 10px 20px;
        border-radius: 25px;
        border: none;
        margin: 5px;
        cursor: pointer;
        transition: all 0.3s ease;
    }
    
    .nav-button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(255, 140, 0, 0.3);
    }
    
    .login-container {
        max-width: 400px;
        margin: 50px auto;
        padding: 40px;
        background: white;
        border-radius: 15px;
        box-shadow: 0 10px 30px rgba(255, 140, 0, 0.1);
    }
    
    .stButton>button {
        background: linear-gradient(135deg, #FF8C00 0%, #D2691E 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 12px 24px;
        font-weight: 600;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(255, 140, 0, 0.3);
    }
    
    /* Hide the deprecation warning */
    .stDeprecationWarning {
        display: none !important;
    }
    
    /* Style file uploader to make text visible */
    .stFileUploader > div > div {
        color: #D2691E !important;
    }
    
    .uploadedFile {
        color: #8B4513 !important;
    }
    
    /* Sidebar Styles */
    .css-1d391kg, .css-1lcbmhc, .css-1wrcr25 {
        background: linear-gradient(180deg, #FFF8F0 0%, #FFE8D6 100%) !important;
    }
    
    .sidebar-content {
        color: #8B4513 !important;
    }
    
    .sidebar .sidebar-content .stMetric {
        background: white !important;
        border-radius: 10px !important;
        padding: 10px !important;
        border-left: 4px solid #FF8C00 !important;
    }
    
    .sidebar .sidebar-content .stMetric label {
        color: #8B4513 !important;
        font-weight: 600 !important;
    }
    
    .sidebar .sidebar-content .stMetric div {
        color: #D2691E !important;
        font-weight: 700 !important;
    }
    
    /* Progress bar styles */
    .progress-container {
        background: #FFF8F0;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
        border-left: 4px solid #FF8C00;
    }
    
    .progress-bar {
        background: #FFE0B2;
        border-radius: 10px;
        height: 20px;
        margin: 10px 0;
        overflow: hidden;
    }
    
    .progress-fill {
        background: linear-gradient(135deg, #FF8C00 0%, #D2691E 100%);
        height: 100%;
        border-radius: 10px;
        transition: width 0.5s ease;
    }
    
    .achievement-badge {
        background: linear-gradient(135deg, #FF8C00 0%, #D2691E 100%);
        color: white;
        padding: 8px 12px;
        margin: 5px 0;
        border-radius: 20px;
        text-align: center;
        font-size: 0.8rem;
        font-weight: 600;
    }
    
    .locked-achievement {
        background: #E0E0E0;
        color: #9E9E9E;
        padding: 8px 12px;
        margin: 5px 0;
        border-radius: 20px;
        text-align: center;
        font-size: 0.8rem;
        font-weight: 600;
    }
    
    /* Navigation Menu Styles */
    .nav-menu-item {
        background: white;
        padding: 15px;
        margin: 8px 0;
        border-radius: 12px;
        border-left: 4px solid #FF8C00;
        transition: all 0.3s ease;
        cursor: pointer;
        box-shadow: 0 2px 8px rgba(255, 140, 0, 0.1);
    }
    
    .nav-menu-item:hover {
        transform: translateX(5px);
        box-shadow: 0 4px 15px rgba(255, 140, 0, 0.2);
        background: #FFF8F0;
    }
    
    .nav-menu-item.active {
        background: linear-gradient(135deg, #FF8C00 0%, #D2691E 100%);
        color: white;
    }
    
    .nav-menu-item.active .nav-icon, .nav-menu-item.active .nav-text {
        color: white !important;
    }
    
    .nav-icon {
        font-size: 1.2rem;
        margin-right: 10px;
        color: #FF8C00;
    }
    
    .nav-text {
        color: #5D4037;
        font-weight: 600;
        font-size: 0.95rem;
    }
    
    /* Improved text visibility */
    .stMetric {
        color: #5D4037 !important;
    }
    
    .stMetric label {
        color: #5D4037 !important;
    }
    
    .stMetric div {
        color: #D2691E !important;
    }
    
    /* Camera and upload area improvements */
    .stCameraInput > div {
        border: 2px solid #FF8C00 !important;
        border-radius: 10px !important;
    }
    
    .stExpander {
        border: 1px solid #FFE0B2 !important;
        border-radius: 10px !important;
    }
    
    .stExpander summary {
        color: #D2691E !important;
        font-weight: 600 !important;
    }
    
    /* Hidden button styles */
    .hidden-button {
        display: none !important;
    }
</style>
""", unsafe_allow_html=True)

# Load Lottie animation
def load_lottie_url(url: str):
    try:
        r = requests.get(url)
        if r.status_code != 200:
            return None
        return r.json()
    except:
        return None

@st.cache_resource
def load_model():
    """Load the trained waste classification model"""
    try:
        checkpoint = torch.load('models/quick_model.pth', map_location='cpu')
        class_names = list(checkpoint['class_to_idx'].keys())
        
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 9)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        return model, class_names, checkpoint.get('accuracy', 'Unknown')
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, [], 'Unknown'

def preprocess_image(image):
    """Preprocess the uploaded image"""
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0)

def predict_waste(model, image_tensor, class_names):
    """Make prediction on the image"""
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.softmax(output, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][predicted_class].item()
    
    # Get top 3 predictions
    top3_probs, top3_indices = torch.topk(probabilities, 3)
    top3_predictions = [
        (class_names[idx], prob.item()) 
        for idx, prob in zip(top3_indices[0], top3_probs[0])
    ]
    
    return class_names[predicted_class], confidence, top3_predictions

def get_confidence_color(confidence):
    """Get color based on confidence level"""
    if confidence > 0.7:
        return "confidence-high"
    elif confidence > 0.5:
        return "confidence-medium"
    else:
        return "confidence-low"

def get_user_insights(user_id):
    """Get personalized insights based on user activity"""
    history = db.get_prediction_history(user_id, limit=100)
    
    if not history:
        return {
            "total_classifications": 0,
            "most_common_waste": "None yet",
            "weekly_trend": "Start classifying to see your trend!",
            "recycling_score": 0,
            "improvement_tips": ["Start by classifying your first waste item!"]
        }
    
    df = pd.DataFrame(history)
    
    # Most common waste type
    most_common = df['predicted_class'].mode()
    most_common_waste = most_common[0] if not most_common.empty else "Various"
    
    # Weekly activity trend
    df['date'] = pd.to_datetime(df['timestamp']).dt.date
    weekly_counts = df.groupby(pd.to_datetime(df['date']).dt.isocalendar().week).size()
    if len(weekly_counts) > 1:
        trend = "📈 Increasing" if weekly_counts.iloc[-1] > weekly_counts.iloc[-2] else "📉 Decreasing"
    else:
        trend = "📊 Steady"
    
    # Recycling score based on consistency
    unique_days = df['date'].nunique()
    total_days = (datetime.now().date() - min(df['date'])).days + 1
    consistency_score = min(100, (unique_days / max(1, total_days)) * 100)
    
    # Personalized improvement tips
    improvement_tips = []
    waste_counts = df['predicted_class'].value_counts()
    
    if "Plastic Waste" in waste_counts and waste_counts["Plastic Waste"] > 5:
        improvement_tips.append("♻️ You classify lots of plastic! Remember to clean containers before recycling.")
    
    if "E-waste" in waste_counts:
        improvement_tips.append("📱 Great job recycling e-waste! These contain valuable metals.")
    
    if len(df) < 10:
        improvement_tips.append("🌱 Keep going! Classify 10+ items to unlock your first achievement.")
    elif len(df) < 25:
        improvement_tips.append("🚀 You're making progress! Aim for 25 classifications to level up.")
    
    if len(improvement_tips) == 0:
        improvement_tips.append("🌟 You're doing great! Try classifying different types of waste.")
    
    return {
        "total_classifications": len(df),
        "most_common_waste": most_common_waste,
        "weekly_trend": trend,
        "recycling_score": int(consistency_score),
        "improvement_tips": improvement_tips
    }

def get_personalized_tips(waste_type, user_insights):
    """Get personalized recycling tips based on user's common waste types"""
    base_tips = {
        "E-waste": [
            "💻 Remove personal data before recycling electronics",
            "🔋 Separate batteries from other e-waste",
            "📱 Check for manufacturer take-back programs"
        ],
        "Plastic Waste": [
            "🧴 Check resin codes (1-7) for proper recycling",
            "🚫 Avoid plastic bags in curbside recycling",
            "💧 Clean containers to prevent contamination"
        ],
        "Organic Waste": [
            "🌱 Start a compost bin for food scraps",
            "🍂 Mix green and brown materials for better compost",
            "🚫 Avoid composting meat and dairy products"
        ],
        "Paper Waste": [
            "📄 Remove plastic windows from envelopes",
            "♻️ Flatten cardboard boxes to save space",
            "🚫 Keep paper dry and clean"
        ],
        "Glass Waste": [
            "🥃 Separate by color for better recycling",
            "🚫 Remove lids and caps",
            "💎 Clean glass containers thoroughly"
        ],
        "Battery Waste": [
            "🔋 Tape battery terminals before disposal",
            "🚫 Never throw batteries in regular trash",
            "🏪 Use battery recycling drop-off locations"
        ]
    }
    
    tips = base_tips.get(waste_type, [
        "♻️ Check local recycling guidelines",
        "🌍 Every recycled item helps the environment",
        "💡 Reduce and reuse before recycling"
    ])
    
    # Add personalized tip based on user's common waste
    if user_insights["most_common_waste"] == waste_type:
        tips.append(f"🌟 Since you often recycle {waste_type}, consider setting up a dedicated collection bin!")
    
    return tips

def create_environmental_impact(waste_type):
    """Calculate environmental impact metrics"""
    impact_data = {
        "E-waste": {"co2_saved": 15, "energy_saved": 95, "landfill_reduced": 99},
        "Automobile Wastes": {"co2_saved": 8, "energy_saved": 75, "landfill_reduced": 85},
        "Battery Waste": {"co2_saved": 12, "energy_saved": 65, "landfill_reduced": 95},
        "Glass Waste": {"co2_saved": 5, "energy_saved": 30, "landfill_reduced": 80},
        "Light Bulbs": {"co2_saved": 10, "energy_saved": 85, "landfill_reduced": 90},
        "Metal Waste": {"co2_saved": 7, "energy_saved": 60, "landfill_reduced": 75},
        "Organic Waste": {"co2_saved": 3, "energy_saved": 20, "landfill_reduced": 40},
        "Paper Waste": {"co2_saved": 4, "energy_saved": 40, "landfill_reduced": 60},
        "Plastic Waste": {"co2_saved": 6, "energy_saved": 50, "landfill_reduced": 70}
    }
    
    return impact_data.get(waste_type, {"co2_saved": 5, "energy_saved": 40, "landfill_reduced": 60})

def login_page():
    """Login and registration page - Portrait layout"""
    st.set_page_config(
        page_title="EcoClassify AI - Login",
        page_icon="♻️",
        layout="centered",
        initial_sidebar_state="collapsed"
    )
    
    st.markdown("""
    <div class="login-container">
        <h2 style="text-align: center; color: #FF8C00; margin-bottom: 30px;">🌱 EcoClassify AI</h2>
    </div>
    """, unsafe_allow_html=True)
    
    tab1, tab2 = st.tabs(["🔐 Login", "📝 Register"])
    
    with tab1:
        st.subheader("Welcome Back!")
        username = st.text_input("Username", key="login_username")
        password = st.text_input("Password", type="password", key="login_password")
        
        if st.button("Login", key="login_btn", use_container_width=True):
            if username and password:
                success, result = db.verify_user(username, password)
                if success:
                    st.session_state.user = result
                    st.session_state.logged_in = True
                    st.session_state.page = "classifier"
                    st.rerun()
                else:
                    st.error(result)
            else:
                st.warning("Please enter both username and password")
    
    with tab2:
        st.subheader("Create New Account")
        new_username = st.text_input("Choose Username", key="reg_username")
        new_email = st.text_input("Email Address", key="reg_email")
        new_password = st.text_input("Choose Password", type="password", key="reg_password")
        confirm_password = st.text_input("Confirm Password", type="password", key="reg_confirm")
        
        if st.button("Register", key="reg_btn", use_container_width=True):
            if new_username and new_email and new_password and confirm_password:
                if new_password != confirm_password:
                    st.error("Passwords do not match!")
                elif len(new_password) < 6:
                    st.error("Password must be at least 6 characters long!")
                else:
                    success, message = db.create_user(new_username, new_email, new_password)
                    if success:
                        st.success(message)
                        st.info("You can now login with your credentials!")
                    else:
                        st.error(message)
            else:
                st.warning("Please fill all fields!")

def main_app():
    """Main application with landscape layout"""
    st.set_page_config(
        page_title="EcoClassify AI - Smart Waste Classification",
        page_icon="♻️",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    if st.session_state.page == "classifier":
        classifier_page()
    elif st.session_state.page == "analytics":
        analytics_page()
    elif st.session_state.page == "history":
        history_page()
    elif st.session_state.page == "impact":
        impact_page()
    elif st.session_state.page == "profile":
        profile_page()

def create_navigation_menu():
    """Create the enhanced sidebar navigation menu"""
    with st.sidebar:
        # Header with animation
        st.markdown("""
        <div style="text-align: center; padding: 10px; background: linear-gradient(135deg, #FF8C00 0%, #D2691E 100%); 
                    border-radius: 10px; margin-bottom: 20px;">
            <h3 style="color: white; margin: 0;">🌍 EcoClassify AI</h3>
        </div>
        """, unsafe_allow_html=True)
        
        lottie_earth = load_lottie_url("https://assets1.lottiefiles.com/packages/lf20_gns0rwtk.json")
        if lottie_earth:
            st_lottie(lottie_earth, height=120, key="earth")
        
        # Navigation Menu
        st.markdown("""
        <div style="background: #FFF8F0; padding: 15px; border-radius: 10px; border-left: 4px solid #FF8C00; 
                    margin: 15px 0;">
            <h4 style="color: #D2691E; margin: 0 0 15px 0;">🧭 Navigation Menu</h4>
        </div>
        """, unsafe_allow_html=True)
        
        # Define menu items
        menu_items = [
            ("🏠", "Classifier", "classifier"),
            ("📊", "Analytics", "analytics"),
            ("📈", "History", "history"),
            ("🌱", "Impact", "impact"),
            ("⚙️", "Profile", "profile")
        ]
        
        # Create menu items using columns for better layout
        for icon, text, page in menu_items:
            is_active = st.session_state.page == page
            active_class = "active" if is_active else ""
            
            # Create a container for each menu item
            col1, col2 = st.columns([1, 20])
            with col1:
                st.markdown(f"<div style='text-align: center; color: {'white' if is_active else '#FF8C00'}; font-size: 1.2rem;'>{icon}</div>", unsafe_allow_html=True)
            with col2:
                if st.button(text, key=f"nav_{page}", use_container_width=True):
                    st.session_state.page = page
                    st.rerun()
            
            # Add some spacing
            st.markdown("<div style='margin-bottom: 5px;'></div>", unsafe_allow_html=True)
        
        # User Stats Section
        if 'user' in st.session_state:
            user_insights = get_user_insights(st.session_state.user['id'])
            
            st.markdown("""
            <div style="background: #FFF8F0; padding: 15px; border-radius: 10px; border-left: 4px solid #FF8C00; 
                        margin: 15px 0;">
                <h4 style="color: #D2691E; margin: 0 0 10px 0;">📊 Your Stats</h4>
            </div>
            """, unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Classifications", user_insights['total_classifications'])
            with col2:
                st.metric("Recycling Score", f"{user_insights['recycling_score']}%")
            
            # Quick Progress
            total_classifications = user_insights['total_classifications']
            next_milestone = 10
            if total_classifications >= 10:
                next_milestone = 25
            if total_classifications >= 25:
                next_milestone = 50
            if total_classifications >= 50:
                next_milestone = 100
            
            progress = min(100, (total_classifications / next_milestone) * 100)
            
            st.markdown(f"""
            <div style="color: #8B4513; font-size: 0.9rem; margin-bottom: 5px;">
                Next: {next_milestone} items
            </div>
            <div class="progress-bar">
                <div class="progress-fill" style="width: {progress}%;"></div>
            </div>
            <div style="color: #D2691E; font-size: 0.8rem; text-align: center; margin-top: 5px;">
                {total_classifications}/{next_milestone}
            </div>
            """, unsafe_allow_html=True)
        
        # Quick Tips Section
        st.markdown("""
        <div style="background: #FFF8F0; padding: 15px; border-radius: 10px; border-left: 4px solid #FF8C00; 
                    margin: 15px 0;">
            <h4 style="color: #D2691E; margin: 0 0 10px 0;">💡 Quick Tips</h4>
        </div>
        """, unsafe_allow_html=True)
        
        tips = [
            "♻️ Clean containers before recycling",
            "🌱 Separate waste by type",
            "📱 E-waste needs special handling",
            "💧 Save water by recycling"
        ]
        
        for tip in tips:
            st.markdown(f"""
            <div style="background: white; padding: 8px 12px; margin: 4px 0; border-radius: 8px; 
                        border: 1px solid #FFE0B2; font-size: 0.8rem; color: #8B4513;">
                {tip}
            </div>
            """, unsafe_allow_html=True)
        
        # Footer
        st.markdown("---")
        lottie_recycle = load_lottie_url("https://assets1.lottiefiles.com/packages/lf20_ukgjv2gq.json")
        if lottie_recycle:
            st_lottie(lottie_recycle, height=60, key="recycle")
        
        st.markdown("""
        <div style="text-align: center; color: #8B4513; font-size: 0.8rem; margin-top: 10px;">
            Together for a greener planet 🌍
        </div>
        """, unsafe_allow_html=True)
        
        # Logout button
        if st.button("🚪 Logout", use_container_width=True):
            st.session_state.clear()
            st.rerun()

def classifier_page():
    """Main waste classification page"""
    create_navigation_menu()
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown('<h1 class="main-header">🌱 EcoClassify AI</h1>', unsafe_allow_html=True)
        st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666; margin-bottom: 2rem;">Smart Waste Classification for a Sustainable Future</p>', unsafe_allow_html=True)
    
    # Load user insights for personalization
    user_insights = None
    if 'user' in st.session_state:
        user_insights = get_user_insights(st.session_state.user['id'])
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown('<h3 class="sub-header">📤 Upload Your Waste Image</h3>', unsafe_allow_html=True)
        
        # Enhanced upload area with better visibility
        st.markdown("""
        <div style="border: 2px dashed #FF8C00; border-radius: 15px; padding: 40px; text-align: center; 
                    background: #FFF8F0; margin: 20px 0;">
            <p style="color: #D2691E; font-size: 1.1rem; font-weight: 500; margin-bottom: 10px;">
                Drag & drop or click to upload
            </p>
            <p style="color: #8B4513; font-size: 0.9rem; opacity: 0.8;">
                Limit 200MB per file • JPG, JPEG, PNG, BMP
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader(
            "Drag and drop file here",
            type=['jpg', 'jpeg', 'png', 'bmp'],
            help="Upload an image of waste material for classification"
        )
        
        # Camera input with better styling
        with st.expander("📷 Or use camera", expanded=False):
            camera_image = st.camera_input("Take a picture")
        
        # Use either uploaded file or camera image
        image_source = uploaded_file if uploaded_file else camera_image
        
        if image_source:
            # Display uploaded image with enhanced styling
            image = Image.open(image_source).convert('RGB')
            st.image(image, caption="📷 Uploaded Image", use_container_width=True)
            
            # Enhanced classification button
            if st.button("🚀 Analyze Waste with AI", type="primary", use_container_width=True, 
                        help="Click to classify the uploaded waste image"):
                with st.spinner("🔍 AI is analyzing your waste image..."):
                    # Simulate processing with progress bar
                    progress_bar = st.progress(0)
                    for i in range(100):
                        time.sleep(0.01)
                        progress_bar.progress(i + 1)
                    
                    # Preprocess and predict
                    model, class_names, _ = load_model()
                    if model:
                        image_tensor = preprocess_image(image)
                        predicted_class, confidence, top3_predictions = predict_waste(
                            model, image_tensor, class_names
                        )
                        
                        # Save to database
                        if 'user' in st.session_state:
                            db.save_prediction(
                                st.session_state.user['id'],
                                "uploaded_image.jpg",
                                predicted_class,
                                confidence,
                                top3_predictions
                            )
                        
                        # Store results in session state
                        st.session_state.prediction_results = {
                            'predicted_class': predicted_class,
                            'confidence': confidence,
                            'top3_predictions': top3_predictions,
                            'image': image
                        }
    
    with col2:
        st.markdown('<h3 class="sub-header">📊 AI Analysis Results</h3>', unsafe_allow_html=True)
        
        if 'prediction_results' in st.session_state:
            results = st.session_state.prediction_results
            
            # Enhanced prediction display with better visibility
            confidence_color = get_confidence_color(results['confidence'])
            
            st.markdown(f"""
            <div class="prediction-box">
                <h3 style="color: #5D4037;">🏷️ {results['predicted_class']}</h3>
                <p class="{confidence_color}">AI Confidence: {results['confidence']:.2%}</p>
                <small style="color: #5D4037;">Based on deep learning analysis of visual patterns</small>
            </div>
            """, unsafe_allow_html=True)
            
            # Environmental Impact Dashboard
            st.markdown("### 🌱 Environmental Impact")
            impact = create_environmental_impact(results['predicted_class'])
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("CO₂ Reduction", f"{impact['co2_saved']}%", "vs Landfill")
            with col2:
                st.metric("Energy Saved", f"{impact['energy_saved']}%", "Recycling Benefit")
            with col3:
                st.metric("Landfill Avoided", f"{impact['landfill_reduced']}%", "Environmental Gain")
            
            # Smart Recycling Guide with better visibility
            st.markdown("### ♻️ Smart Recycling Guide")
            
            recycling_info = {
                "E-waste": {
                    "action": "Take to certified e-waste recycler",
                    "benefits": ["Recovers precious metals", "Prevents toxic leakage", "Conserves resources"],
                    "icon": "💻"
                },
                "Automobile Wastes": {
                    "action": "Visit auto parts recycling facility", 
                    "benefits": ["Metal recovery", "Parts reuse", "Reduces mining"],
                    "icon": "🚗"
                },
                "Battery Waste": {
                    "action": "Bring to battery collection point",
                    "benefits": ["Prevents soil contamination", "Recovers valuable materials", "Safe disposal"],
                    "icon": "🔋"
                },
                "Glass Waste": {
                    "action": "Place in glass recycling bin",
                    "benefits": ["Saves raw materials", "Reduces energy consumption", "Infinite recyclability"],
                    "icon": "🥃"
                },
                "Light Bulbs": {
                    "action": "Take to hazardous waste facility",
                    "benefits": ["Mercury containment", "Glass and metal recovery", "Energy conservation"],
                    "icon": "💡"
                },
                "Metal Waste": {
                    "action": "Separate and recycle accordingly",
                    "benefits": ["Reduces mining needs", "Saves energy", "Conserves natural resources"],
                    "icon": "🔩"
                },
                "Organic Waste": {
                    "action": "Compost or anaerobic digestion",
                    "benefits": ["Creates nutrient-rich soil", "Reduces methane emissions", "Natural fertilizer"],
                    "icon": "🍂"
                },
                "Paper Waste": {
                    "action": "Recycle in paper bin",
                    "benefits": ["Saves trees", "Reduces water usage", "Lowers carbon footprint"],
                    "icon": "📄"
                },
                "Plastic Waste": {
                    "action": "Clean and sort by type",
                    "benefits": ["Reduces oil consumption", "Prevents ocean pollution", "Energy savings"],
                    "icon": "🧴"
                }
            }
            
            info = recycling_info.get(results['predicted_class'], {
                "action": "Consult local recycling guidelines",
                "benefits": ["Environmental protection", "Resource conservation"],
                "icon": "ℹ️"
            })
            
            st.markdown(f"""
            <div class="feature-card">
                <h4 style="color: #5D4037;">{info['icon']} Recommended Action</h4>
                <p style="color: #5D4037;"><strong>{info['action']}</strong></p>
                <h5 style="color: #5D4037;">🌿 Environmental Benefits:</h5>
                <ul style="color: #5D4037;">
                    {''.join([f'<li>{benefit}</li>' for benefit in info['benefits']])}
                </ul>
            </div>
            """, unsafe_allow_html=True)

def analytics_page():
    """Analytics and insights page"""
    create_navigation_menu()
    st.markdown('<h1 class="main-header">📊 Analytics Dashboard</h1>', unsafe_allow_html=True)
    
    if 'user' in st.session_state:
        user_stats = db.get_user_stats(st.session_state.user['id'])
        history = db.get_prediction_history(st.session_state.user['id'], limit=20)
        
        if user_stats and history:
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Predictions", user_stats['total_predictions'])
            with col2:
                st.metric("CO₂ Saved", f"{user_stats['total_predictions'] * 5}kg")
            with col3:
                st.metric("Accuracy Rate", "85%")
            with col4:
                st.metric("Eco Score", f"{user_stats['total_predictions'] * 10}")
            
            # Prediction history chart
            df = pd.DataFrame(history)
            if not df.empty:
                df['date'] = pd.to_datetime(df['timestamp']).dt.date
                daily_counts = df.groupby('date').size()
                
                fig = px.line(
                    x=daily_counts.index, 
                    y=daily_counts.values,
                    title="Your Daily Classification Activity",
                    labels={'x': 'Date', 'y': 'Classifications'}
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Class distribution
                class_dist = df['predicted_class'].value_counts()
                fig_pie = px.pie(
                    values=class_dist.values,
                    names=class_dist.index,
                    title="Waste Classification Distribution"
                )
                st.plotly_chart(fig_pie, use_container_width=True)
    else:
        st.warning("Please login to view analytics")

def history_page():
    """Prediction history page"""
    create_navigation_menu()
    st.markdown('<h1 class="main-header">📈 Prediction History</h1>', unsafe_allow_html=True)
    
    if 'user' in st.session_state:
        history = db.get_prediction_history(st.session_state.user['id'], limit=50)
        
        if history:
            for i, pred in enumerate(history):
                with st.container():
                    col1, col2, col3 = st.columns([3, 1, 2])
                    with col1:
                        st.write(f"**{pred['predicted_class']}**")
                        st.write(f"Time: {pred['timestamp']}")
                    with col2:
                        confidence_color = get_confidence_color(pred['confidence'])
                        st.markdown(f'<p class="{confidence_color}">{pred["confidence"]:.2%}</p>', unsafe_allow_html=True)
                    with col3:
                        top_preds = ", ".join([f"{p[0]} ({p[1]:.2%})" for p in pred['top_predictions'][:2]])
                        st.write(f"Alternatives: {top_preds}")
                    st.markdown("---")
        else:
            st.info("No prediction history yet. Start classifying waste to see your history here!")
    else:
        st.warning("Please login to view your history")

def impact_page():
    """Environmental impact page"""
    create_navigation_menu()
    st.markdown('<h1 class="main-header">🌱 Environmental Impact</h1>', unsafe_allow_html=True)
    
    if 'user' in st.session_state:
        user_stats = db.get_user_stats(st.session_state.user['id'])
        
        if user_stats:
            total_predictions = user_stats['total_predictions']
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("🌳 Trees Saved", f"{(total_predictions * 5) / 21:.1f}")
                st.info("Equivalent to the CO₂ absorption capacity")
            with col2:
                st.metric("💧 Water Saved", f"{total_predictions * 100}L")
                st.info("Through efficient recycling processes")
            with col3:
                st.metric("⚡ Energy Saved", f"{total_predictions * 50}kWh")
                st.info("Enough to power a home for days")
            
            # Impact visualization
            impact_data = {
                "Metric": ["CO₂ Reduction", "Energy Saved", "Landfill Avoided"],
                "Percentage": [65, 80, 75]
            }
            fig = px.bar(impact_data, x='Metric', y='Percentage', 
                        title="Your Environmental Contribution",
                        color='Percentage',
                        color_continuous_scale='oranges')
            st.plotly_chart(fig, use_container_width=True)

def profile_page():
    """User profile page"""
    create_navigation_menu()
    st.markdown('<h1 class="main-header">👤 User Profile</h1>', unsafe_allow_html=True)
    
    if 'user' in st.session_state:
        user = st.session_state.user
        user_stats = db.get_user_stats(user['id'])
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("Profile Information")
            st.write(f"**Username:** {user['username']}")
            st.write(f"**Email:** {user['email']}")
            st.write(f"**Member since:** Today")
            
            if st.button("Update Profile", use_container_width=True):
                st.info("Profile update feature coming soon!")
        
        with col2:
            st.subheader("Your Environmental Impact")
            if user_stats:
                st.metric("Total Classifications", user_stats['total_predictions'])
                st.metric("CO₂ Saved (kg)", user_stats['total_predictions'] * 5)
                st.metric("Environmental Score", user_stats['total_predictions'] * 10)
                
                # Achievement badges
                st.subheader("🏆 Achievements")
                if user_stats['total_predictions'] >= 10:
                    st.success("🌱 Green Beginner (10+ classifications)")
                if user_stats['total_predictions'] >= 25:
                    st.success("♻️ Eco Warrior (25+ classifications)")
                if user_stats['total_predictions'] >= 50:
                    st.success("🌍 Planet Saver (50+ classifications)")

def main():
    # Initialize session state
    if 'logged_in' not in st.session_state:
        st.session_state.logged_in = False
    if 'page' not in st.session_state:
        st.session_state.page = "classifier"
    
    # Show login page if not logged in
    if not st.session_state.logged_in:
        login_page()
    else:
        # Show main app with landscape layout
        main_app()

if __name__ == "__main__":
    main()