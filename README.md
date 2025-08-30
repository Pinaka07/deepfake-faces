# 🎭 Face GAN Trainer

An interactive deep learning project for training Generative Adversarial Networks (GANs) to generate realistic face images.

## 🚀 Features

- **Interactive Web Interface**: Beautiful Streamlit frontend for easy training control
- **Real-time Monitoring**: Live training progress, loss curves, and metrics
- **Flexible Configuration**: Adjustable hyperparameters through the UI
- **Visual Results**: View generated images and training progress
- **Command Line Interface**: Traditional Python script for batch training

## 📁 Project Structure

```
training-a-face-gans/
├── GANs.py              # Main GAN training script
├── app.py               # Streamlit web interface
├── requirements.txt     # Python dependencies
├── README.md           # This file
├── output/             # Generated images and models
└── img_align_celeba/   # Your image dataset
```

## 🛠️ Installation

1. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Verify installation:**
   ```bash
   python -c "import torch, streamlit, plotly; print('All packages installed successfully!')"
   ```

## 🎯 Usage

### Option 1: Interactive Web Interface (Recommended)

1. **Start the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

2. **Open your browser** and navigate to the displayed URL (usually `http://localhost:8501`)

3. **Configure training parameters** in the sidebar:
   - Dataset path
   - Batch size, epochs, learning rate
   - Model architecture parameters
   - Output settings

4. **Click "Start Training"** and monitor progress in real-time

### Option 2: Command Line Training

1. **Run the traditional script:**
   ```bash
   python GANs.py
   ```

2. **Monitor output** in the terminal

## 🎨 Features of the Web Interface

### 📊 Training Control
- **Start/Stop/Reset** training sessions
- **Real-time progress** tracking
- **Live metrics** display
- **Training status** indicators

### 📈 Visualization
- **Interactive loss curves** using Plotly
- **Real-time metrics** updates
- **Generated image** gallery
- **Training progress** bars

### ⚙️ Configuration
- **Adjustable hyperparameters** through sliders
- **Model architecture** customization
- **Dataset path** configuration
- **Output settings** control

### 📁 Dataset Management
- **Dataset validation** and preview
- **Image count** verification
- **Sample image** display
- **Path configuration**

## 🔧 Configuration Options

### Training Parameters
- **Batch Size**: 16-128 (default: 64)
- **Epochs**: 5-100 (default: 25)
- **Learning Rate**: 0.0001-0.001 (default: 0.0002)
- **Beta1**: 0.1-0.9 (default: 0.5)

### Model Architecture
- **Image Size**: 32x32, 64x64, 128x128 (default: 64x64)
- **Latent Vector Size**: 50-200 (default: 100)
- **Generator Features**: 32-128 (default: 64)
- **Discriminator Features**: 32-128 (default: 64)

### Output Settings
- **Output Directory**: Customizable output folder
- **Save Interval**: Save images every N epochs
- **Device Selection**: CPU/GPU (if available)

## 📊 Monitoring Training

### Real-time Metrics
- **Discriminator Loss**: How well the discriminator distinguishes real from fake
- **Generator Loss**: How well the generator fools the discriminator
- **D(x)**: Discriminator's confidence on real images
- **D(G(z))**: Discriminator's confidence on generated images

### Expected Behavior
- **D(x)** should approach 1.0 (high confidence on real images)
- **D(G(z))** should approach 0.0 (low confidence on fake images)
- **Losses** should stabilize over time
- **Generated images** should improve in quality

## 🎭 Generated Output

### During Training
- **Epoch images**: Generated samples after each epoch
- **Progress tracking**: Visual improvement over time
- **Loss curves**: Training stability indicators

### Final Results
- **Trained model**: `output/generator.pth`
- **Final images**: `output/final_generated_faces.png`
- **Training history**: Complete loss and metric logs

## 🚨 Troubleshooting

### Common Issues

1. **"No images found" error:**
   - Verify dataset path in sidebar
   - Check folder permissions
   - Ensure images are in supported formats

2. **Training crashes:**
   - Reduce batch size
   - Check available memory
   - Verify PyTorch installation

3. **Slow training:**
   - Use GPU if available
   - Reduce image size
   - Adjust batch size

4. **Poor image quality:**
   - Increase training epochs
   - Adjust learning rate
   - Check dataset quality

### Performance Tips

- **GPU Training**: Much faster than CPU (10-50x speedup)
- **Batch Size**: Larger batches = faster training but more memory
- **Image Size**: Smaller images = faster training
- **Epochs**: More epochs = better quality but longer training

## 🔮 Future Enhancements

- **Model checkpointing** and resume training
- **Hyperparameter optimization** with Optuna
- **Advanced architectures** (StyleGAN, ProGAN)
- **Real-time image generation** during training
- **Export trained models** for inference
- **Training comparison** between different configurations

## 📚 Technical Details

### GAN Architecture
- **Generator**: Transpose convolutions with batch normalization
- **Discriminator**: Convolutions with LeakyReLU activation
- **Loss Function**: Binary Cross Entropy
- **Optimizer**: Adam with configurable parameters

### Data Processing
- **Image Loading**: PIL-based with error handling
- **Transforms**: Resize, crop, normalize to [-1, 1]
- **Batch Processing**: Configurable batch sizes
- **Memory Management**: Efficient data loading

## 🤝 Contributing

Feel free to:
- Report bugs and issues
- Suggest new features
- Improve the documentation
- Optimize the code

## 📄 License

This project is open source and available under the MIT License.

---

**Happy Training! 🎭✨**

*Built with ❤️ using PyTorch and Streamlit*
