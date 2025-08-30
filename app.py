import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.utils import save_image
import numpy as np
import os
import glob
from PIL import Image
import time
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import threading
import queue

# Page configuration
st.set_page_config(
    page_title="Face GAN Trainer",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .training-status {
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .success { background-color: #d4edda; border-left: 4px solid #28a745; }
    .warning { background-color: #fff3cd; border-left: 4px solid #ffc107; }
    .info { background-color: #d1ecf1; border-left: 4px solid #17a2b8; }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">🎭 Face GAN Trainer</h1>', unsafe_allow_html=True)

# Sidebar configuration
with st.sidebar:
    st.header("⚙️ Training Configuration")
    
    # Dataset settings
    st.subheader("📁 Dataset Settings")
    images_root = st.text_input(
        "Images Folder Path",
        value=r"C:\Users\anand\OneDrive\Desktop\training-a-face-gans\img_align_celeba\img_align_celeba",
        help="Path to your image folder"
    )
    
    # Training parameters
    st.subheader("🎯 Training Parameters")
    batch_size = st.slider("Batch Size", 16, 128, 64, 16)
    num_epochs = st.slider("Number of Epochs", 5, 100, 25, 5)
    lr = st.slider("Learning Rate", 0.0001, 0.001, 0.0002, 0.0001)
    beta1 = st.slider("Beta1", 0.1, 0.9, 0.5, 0.1)
    
    # Model architecture
    st.subheader("🏗️ Model Architecture")
    image_size = st.selectbox("Image Size", [32, 64, 128], index=1)
    nz = st.slider("Latent Vector Size", 50, 200, 100, 10)
    ngf = st.slider("Generator Features", 32, 128, 64, 32)
    ndf = st.slider("Discriminator Features", 32, 128, 64, 32)
    
    # Output settings
    st.subheader("📤 Output Settings")
    output_dir = st.text_input("Output Directory", "output")
    save_interval = st.slider("Save Images Every N Epochs", 1, 10, 1, 1)
    
    # Device selection
    st.subheader("💻 Hardware")
    device_options = ["cpu"]
    if torch.cuda.is_available():
        device_options.append("cuda")
    device = st.selectbox("Device", device_options)

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    st.header("🚀 Training Control")
    
    # Training status
    if 'training_status' not in st.session_state:
        st.session_state.training_status = "idle"
        st.session_state.training_progress = 0
        st.session_state.current_epoch = 0
        st.session_state.losses_d = []
        st.session_state.losses_g = []
        st.session_state.d_x_values = []
        st.session_state.d_g_z_values = []
    
    # Status display
    if st.session_state.training_status == "idle":
        st.markdown('<div class="training-status info">⏸️ Ready to start training</div>', unsafe_allow_html=True)
    elif st.session_state.training_status == "training":
        st.markdown('<div class="training-status warning">🔄 Training in progress...</div>', unsafe_allow_html=True)
    elif st.session_state.training_status == "completed":
        st.markdown('<div class="training-status success">✅ Training completed!</div>', unsafe_allow_html=True)
    
    # Progress bar
    if st.session_state.training_status == "training":
        progress_bar = st.progress(st.session_state.training_progress)
        st.write(f"Epoch {st.session_state.current_epoch}/{num_epochs}")
    
    # Control buttons
    col1_1, col1_2, col1_3 = st.columns(3)
    
    with col1_1:
        if st.button("🚀 Start Training", type="primary", disabled=st.session_state.training_status=="training"):
            st.session_state.training_status = "training"
            st.session_state.training_progress = 0
            st.session_state.current_epoch = 0
            st.session_state.losses_d = []
            st.session_state.losses_g = []
            st.session_state.d_x_values = []
            st.session_state.d_g_z_values = []
            st.rerun()
    
    with col1_2:
        if st.button("⏹️ Stop Training", disabled=st.session_state.training_status!="training"):
            st.session_state.training_status = "idle"
            st.rerun()
    
    with col1_3:
        if st.button("🔄 Reset", disabled=st.session_state.training_status=="training"):
            st.session_state.training_status = "idle"
            st.session_state.training_progress = 0
            st.session_state.current_epoch = 0
            st.session_state.losses_d = []
            st.session_state.losses_g = []
            st.session_state.d_x_values = []
            st.session_state.d_g_z_values = []
            st.rerun()
    
    # Training logs
    st.subheader("📊 Training Logs")
    log_container = st.container()
    
    with log_container:
        if st.session_state.losses_d:
            # Create subplots for losses
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=('Discriminator Loss', 'Generator Loss', 'D(x)', 'D(G(z))'),
                specs=[[{"secondary_y": False}, {"secondary_y": False}],
                       [{"secondary_y": False}, {"secondary_y": False}]]
            )
            
            epochs = list(range(1, len(st.session_state.losses_d) + 1))
            
            fig.add_trace(go.Scatter(x=epochs, y=st.session_state.losses_d, name='D Loss'), row=1, col=1)
            fig.add_trace(go.Scatter(x=epochs, y=st.session_state.losses_g, name='G Loss'), row=1, col=2)
            fig.add_trace(go.Scatter(x=epochs, y=st.session_state.d_x_values, name='D(x)'), row=2, col=1)
            fig.add_trace(go.Scatter(x=epochs, y=st.session_state.d_g_z_values, name='D(G(z))'), row=2, col=2)
            
            fig.update_layout(height=600, showlegend=True)
            st.plotly_chart(fig, use_container_width=True)

with col2:
    st.header("📈 Metrics")
    
    # Current metrics
    if st.session_state.losses_d:
        st.metric("Current D Loss", f"{st.session_state.losses_d[-1]:.4f}")
        st.metric("Current G Loss", f"{st.session_state.losses_g[-1]:.4f}")
        st.metric("Current D(x)", f"{st.session_state.d_x_values[-1]:.4f}")
        st.metric("Current D(G(z))", f"{st.session_state.d_g_z_values[-1]:.4f}")
    
    st.header("🎨 Generated Images")
    
    # Display latest generated images
    if os.path.exists(output_dir):
        image_files = [f for f in os.listdir(output_dir) if f.endswith('.png')]
        if image_files:
            latest_image = sorted(image_files)[-1]
            st.image(os.path.join(output_dir, latest_image), caption=f"Latest: {latest_image}")
            
            # Show all generated images
            st.subheader("📁 All Generated Images")
            for img_file in sorted(image_files):
                if st.button(f"View {img_file}", key=img_file):
                    st.image(os.path.join(output_dir, img_file), caption=img_file)

# Dataset information
st.header("📁 Dataset Information")
col_info1, col_info2 = st.columns(2)

with col_info1:
    if st.button("🔍 Check Dataset"):
        if os.path.exists(images_root):
            # Count images
            exts = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]
            files = []
            for ext in exts:
                files.extend(glob.glob(os.path.join(images_root, ext)))
                files.extend(glob.glob(os.path.join(images_root, "**", ext), recursive=True))
            
            total_images = len(set(files))
            st.success(f"Found {total_images} images in dataset")
            
            # Show sample images
            if files:
                st.subheader("Sample Images")
                sample_files = files[:6]  # Show first 6 images
                cols = st.columns(3)
                for i, img_path in enumerate(sample_files):
                    try:
                        img = Image.open(img_path)
                        img.thumbnail((100, 100))
                        cols[i % 3].image(img, caption=os.path.basename(img_path))
                    except:
                        pass
        else:
            st.error(f"Dataset path not found: {images_root}")

with col_info2:
    st.subheader("📊 Training Info")
    st.write(f"**Device:** {device}")
    st.write(f"**Batch Size:** {batch_size}")
    st.write(f"**Epochs:** {num_epochs}")
    st.write(f"**Learning Rate:** {lr}")
    st.write(f"**Image Size:** {image_size}x{image_size}")
    st.write(f"**Latent Vector:** {nz}")
    st.write(f"**Generator Features:** {ngf}")
    st.write(f"**Discriminator Features:** {ndf}")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>🎭 Face GAN Trainer - Interactive Training Interface</p>
    <p>Built with Streamlit and PyTorch</p>
</div>
""", unsafe_allow_html=True)

# Training function (this would be implemented separately)
def train_gan():
    """
    This function would contain the actual GAN training logic.
    For now, it's a placeholder that would be implemented
    based on your existing GANs.py code.
    """
    pass

# Auto-refresh for training progress
if st.session_state.training_status == "training":
    time.sleep(1)
    st.rerun()
