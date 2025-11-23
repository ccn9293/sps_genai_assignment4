import io
import os
import base64
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
import torch
from torchvision.utils import make_grid
from torchvision import transforms
from PIL import Image

from model_diffusion import UNet, DiffusionModel, linear_diffusion_schedule, get_model, offset_cosine_diffusion_schedule
from model_energy import EnergyModel, EBM, energy_model, get_model
from generator import generate_samples_energy, save_samples, plot_samples, generate_samples_diffusion

app = FastAPI(title="Diffusion + EBM API")

# -------------------------------
# Device
# -------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Transform for displaying
to_pil = transforms.ToPILImage()

# ============================================================================
# LOAD MODELS
# ============================================================================

print("Loading models...")

# ----- Diffusion Model -----
try:
    unet = UNet(num_channels=3, image_size=32, embedding_dim=32)
    diffusion_model = DiffusionModel(unet, schedule_fn=linear_diffusion_schedule)
    diffusion_model.set_normalizer(mean=0.5, std=0.5)
    
    # Load checkpoint if it exists
    ckpt_path = "checkpoints/diffusion/diffusion_best.pth"
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        diffusion_model.network.load_state_dict(ckpt["model_state_dict"])
        print(f"✓ Diffusion model loaded from {ckpt_path}")
    else:
        print(f"⚠ No checkpoint found at {ckpt_path}, using untrained model")
    
    diffusion_model.to(device).eval()
    print("✓ Diffusion model ready")
except Exception as e:
    print(f"❌ Error loading diffusion model: {e}")
    diffusion_model = None

# ----- Energy Model -----
try:
    energy_net = EnergyModel()
    energy_model = EBM(
        energy_net,
        alpha=0.1,
        steps=60,
        step_size=10,  # FIXED: was 0.01, should be 10
        noise=0.005,
        device=device
    )
    
    # Load checkpoint if it exists
    ckpt_path = "checkpoints/energy/ebm_best.pth"
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        energy_model.model.load_state_dict(ckpt["model_state_dict"])
        print(f"✓ Energy model loaded from {ckpt_path}")
    else:
        print(f"⚠ No checkpoint found at {ckpt_path}, using untrained model")
    
    energy_model.to(device).eval()
    print("✓ Energy model ready")
except Exception as e:
    print(f"❌ Error loading energy model: {e}")
    energy_model = None

print("Models loaded successfully!")

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def tensor_to_png_bytes(tensor):
    """
    Convert tensor [C,H,W] or [B,C,H,W] to PNG bytes for StreamingResponse.
    Handles both [-1, 1] and [0, 1] ranges.
    """
    # Move to CPU
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.cpu()
    
    # Handle batch dimension
    if tensor.ndim == 4:
        # Make grid
        nrow = int(tensor.size(0)**0.5) or 1
        tensor = make_grid(tensor, nrow=nrow, padding=2)
    
    # Ensure 3D: (C, H, W)
    if tensor.ndim != 3:
        raise ValueError(f"Expected 3D tensor after grid, got {tensor.shape}")
    
    # Scale to [0, 1]
    if tensor.min() < 0:
        # Assume range is [-1, 1]
        tensor = (tensor.clamp(-1, 1) + 1) / 2.0
    else:
        # Assume range is [0, 1]
        tensor = tensor.clamp(0, 1)
    
    # Convert to PIL
    pil_img = to_pil(tensor)
    
    # Save to bytes
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    return buf


# ============================================================================
# ENDPOINTS
# ============================================================================

@app.get("/")
def read_root():
    """Root endpoint - health check"""
    return {
        "message": "Diffusion + EBM API",
        "version": "1.0",
        "device": str(device),
        "models": {
            "diffusion": "loaded" if diffusion_model else "not loaded",
            "energy": "loaded" if energy_model else "not loaded"
        }
    }


@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "device": str(device),
        "diffusion_model": diffusion_model is not None,
        "energy_model": energy_model is not None
    }


@app.post("/generate/diffusion")
def generate_diffusion(num_images: int = 4, steps: int = 50):
    """
    Generate images using Diffusion Model
    
    Args:
        num_images: Number of images (1-16, default: 4)
        steps: Number of diffusion steps (10-1000, default: 50)
    
    Returns:
        PNG image with generated samples
    """
    if diffusion_model is None:
        raise HTTPException(status_code=503, detail="Diffusion model not loaded")
    
    try:
        # Clamp inputs
        num_images = max(1, min(num_images, 16))
        steps = max(10, min(steps, 1000))
        
        print(f"Generating {num_images} diffusion samples with {steps} steps...")
        
        with torch.no_grad():
            samples = diffusion_model.generate(
                num_images=num_images,
                diffusion_steps=steps,
                image_size=32
            )
        
        buf = tensor_to_png_bytes(samples)
        return StreamingResponse(buf, media_type="image/png")
    
    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")


@app.post("/generate/ebm")
def generate_ebm(num_samples: int = 16, steps: int = 100):
    """
    Generate images using Energy-Based Model
    
    Args:
        num_samples: Number of samples (1-16, default: 16)
        steps: Number of Langevin steps (10-500, default: 100)
    
    Returns:
        PNG image with generated samples
    """
    if energy_model is None:
        raise HTTPException(status_code=503, detail="Energy model not loaded")
    
    try:
        # Clamp inputs
        num_samples = max(1, min(num_samples, 16))
        steps = max(10, min(steps, 500))
        
        print(f"Generating {num_samples} EBM samples with {steps} steps...")
        
        with torch.no_grad():
            # Start from random noise
            z = torch.rand(num_samples, 3, 32, 32, device=device) * 2 - 1
            
            # Generate using Langevin dynamics
            from ebm_model import generate_samples
            samples = generate_samples(
                nn_energy_model=energy_model.model,
                inp_imgs=z,
                steps=steps,
                step_size=energy_model.step_size,
                noise_std=energy_model.noise
            )
        
        buf = tensor_to_png_bytes(samples)
        return StreamingResponse(buf, media_type="image/png")
    
    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")


@app.post("/score/energy")
def score_energy(image_data: list= None):
    """
    Score images using Energy-Based Model
    Lower energy = more realistic
    
    Args:
        image_data: List of pixel values (flattened or shaped)
    
    Returns:
        JSON with energy scores
    """
    if image_data is None:
        raise HTTPException(status_code=400, detail="image_data is required")

    if energy_model is None:
        raise HTTPException(status_code=503, detail="Energy model not loaded")
    
    try:
        # Convert to tensor
        images = torch.tensor(image_data, dtype=torch.float32, device=device)
        
        # Reshape if needed
        if images.ndim == 1:
            # Flattened: assume (3*32*32,) -> (1, 3, 32, 32)
            images = images.reshape(1, 3, 32, 32)
        elif images.ndim == 3:
            # (C, H, W) -> (1, C, H, W)
            images = images.unsqueeze(0)
        
        # Ensure range is [-1, 1]
        if images.max() > 1.0:
            images = images / 255.0  # Scale from [0, 255] to [0, 1]
        if images.min() >= 0:
            images = images * 2 - 1  # Scale from [0, 1] to [-1, 1]
        
        # Score
        energy_model.model.eval()
        with torch.no_grad():
            energies = energy_model.model(images).cpu()
        
        return {
            "success": True,
            "energies": energies.squeeze().tolist(),
            "num_images": images.shape[0],
            "interpretation": "Lower energy = more realistic"
        }
    
    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail=f"Scoring failed: {str(e)}")


@app.get("/models/info")
def model_info():
    """Get information about loaded models"""
    info = {
        "device": str(device),
        "diffusion_model": {
            "loaded": diffusion_model is not None,
            "parameters": sum(p.numel() for p in diffusion_model.network.parameters()) if diffusion_model else 0
        },
        "energy_model": {
            "loaded": energy_model is not None,
            "parameters": sum(p.numel() for p in energy_model.model.parameters()) if energy_model else 0
        }
    }
    return info


if __name__ == "__main__":
    import uvicorn
    print("\nStarting FastAPI server...")
    print("Visit http://localhost:8000/docs for API documentation")
    uvicorn.run(app, host="0.0.0.0", port=8000)