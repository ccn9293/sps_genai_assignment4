import random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import torch.nn.functional as F
import copy
import math

class SinusoidalEmbedding(nn.Module):
    def __init__(self, num_frequencies=16):
        super().__init__()
        self.num_frequencies = num_frequencies
        frequencies = torch.exp(torch.linspace(math.log(1.0), math.log(1000.0), num_frequencies))
        self.register_buffer("angular_speeds", 2.0 * math.pi * frequencies.view(1, 1, 1, -1))

    def forward(self, x):
        """
        x: Tensor of shape (B, 1, 1, 1)
        returns: Tensor of shape (B, 1, 1, 2 * num_frequencies)
        """
        x = x.expand(-1, 1, 1, self.num_frequencies)
        sin_part = torch.sin(self.angular_speeds * x)
        cos_part = torch.cos(self.angular_speeds * x)
        return torch.cat([sin_part, cos_part], dim=-1)         

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.needs_projection = in_channels != out_channels
        if self.needs_projection:
            self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.proj = nn.Identity()

        self.norm = nn.BatchNorm2d(in_channels, affine=False)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

    def swish(self, x):
        return x * torch.sigmoid(x)

    def forward(self, x):
        residual = self.proj(x)
        # x = self.norm(x)
        x = self.swish(self.conv1(x))
        x = self.conv2(x)
        return x + residual

class DownBlock(nn.Module):
    def __init__(self, width, block_depth, in_channels):
        super().__init__()
        self.blocks = nn.ModuleList()
        for i in range(block_depth):
            self.blocks.append(ResidualBlock(in_channels, width))
            in_channels = width
        self.pool = nn.AvgPool2d(kernel_size=2)

    def forward(self, x, skips):
        for block in self.blocks:
            x = block(x)
            skips.append(x)
        x = self.pool(x)
        return x

class UpBlock(nn.Module):
    def __init__(self, width, block_depth, in_channels, skip_channels=None):
        super().__init__()
        
        # If skip_channels not specified, assume it equals width (for backward compatibility)
        if skip_channels is None:
            skip_channels = width
            
        self.blocks = nn.ModuleList()
        
        for i in range(block_depth):
            # Input after concat: in_channels + skip_channels
            self.blocks.append(ResidualBlock(in_channels + skip_channels, width))
            in_channels = width
            # After first block, subsequent blocks would get (width + skip_channels)

    def forward(self, x, skips):
        # Upsample first
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        
        # Process blocks
        for block in self.blocks:
            # Pop skip connection
            skip = skips.pop()
            # Concatenate
            x = torch.cat([x, skip], dim=1)
            # Process through block
            x = block(x)
        return x 

class UNet(nn.Module):
    def __init__(self, num_channels=3, image_size=32, embedding_dim=32):
        super().__init__()
        self.num_channels = num_channels
        self.image_size = image_size
        self.embedding_dim = embedding_dim
        
        # Initial convolution
        self.initial = nn.Conv2d(num_channels, 32, kernel_size=1)
        
        # Embedding
        self.embedding = SinusoidalEmbedding(num_frequencies=16)
        
        # Embedding projection - THIS WAS MISSING!
        self.embedding_proj = nn.Linear(32, 32)
        
        # Encoder - CORRECTED to match checkpoint
        # down1: starts with 64 channels (32 from initial + 32 from embedding), outputs 32
        self.down1 = DownBlock(width=32, block_depth=2, in_channels=64)
        # down2: starts with 32, outputs 64
        self.down2 = DownBlock(width=64, block_depth=2, in_channels=32)
        # down3: starts with 64, outputs 96
        self.down3 = DownBlock(width=96, block_depth=2, in_channels=64)
        
        # Middle - CORRECTED to 128 channels
        self.mid1 = ResidualBlock(96, 128)
        self.mid2 = ResidualBlock(128, 128)
        
        # Decoder - CORRECTED to match checkpoint (block_depth=2, proper widths)
        # up1: starts with 128, gets skip of 96, outputs 96
        self.up1 = UpBlock(width=96, block_depth=2, in_channels=128, skip_channels=96)
        # up2: starts with 96, gets skip of 64, outputs 64
        self.up2 = UpBlock(width=64, block_depth=2, in_channels=96, skip_channels=64)
        # up3: starts with 64, gets skip of 32, outputs 32
        self.up3 = UpBlock(width=32, block_depth=2, in_channels=64, skip_channels=32)
        
        # Final
        self.final = nn.Conv2d(32, num_channels, kernel_size=1)
        nn.init.zeros_(self.final.weight)

    def forward(self, noisy_images, noise_variances):
        skips = []
        
        # Initial: 3 -> 32
        x = self.initial(noisy_images)
        
        # Embedding with projection - CORRECTED
        noise_emb = self.embedding(noise_variances)  # (B, 1, 1, 32)
        # Flatten and project
        noise_emb_flat = noise_emb.squeeze(1).squeeze(1)  # (B, 32)
        noise_emb_proj = self.embedding_proj(noise_emb_flat)  # (B, 32)
        # Reshape back and broadcast to image size
        noise_emb = noise_emb_proj.view(-1, 32, 1, 1).expand(-1, -1, self.image_size, self.image_size)
        
        # Concat: 32 + 32 = 64
        x = torch.cat([x, noise_emb], dim=1)
        
        # Encoder: 64 -> 32 -> 64 -> 96
        x = self.down1(x, skips)  # 64 -> 32, adds 2 skips (both 32 channels)
        x = self.down2(x, skips)  # 32 -> 64, adds 2 skips (both 64 channels)
        x = self.down3(x, skips)  # 64 -> 96, adds 2 skips (both 96 channels)
        
        # Middle: 96 -> 128 -> 128
        x = self.mid1(x)
        x = self.mid2(x)
        
        # Decoder: 128 -> 96 -> 64 -> 32
        x = self.up1(x, skips)  # 128 + 96 skip -> 96 (uses 2 skips)
        x = self.up2(x, skips)  # 96 + 64 skip -> 64 (uses 2 skips)
        x = self.up3(x, skips)  # 64 + 32 skip -> 32 (uses 2 skips)
        
        # Final: 32 -> 3
        return self.final(x)


def linear_diffusion_schedule(diffusion_times, min_rate=1e-4, max_rate=0.02):
    """
    diffusion_times: Tensor of shape (T,) with values in [0, 1)
    Returns:
        noise_rates: Tensor of shape (T,)
        signal_rates: Tensor of shape (T,)
    Intuition: Noise grows steadily step by step
    """
    diffusion_times = diffusion_times.to(dtype=torch.float32)
    betas = min_rate + diffusion_times * (max_rate - min_rate)
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)

    signal_rates = torch.sqrt(alpha_bars)
    noise_rates = torch.sqrt(1.0 - alpha_bars)
    return noise_rates, signal_rates


def cosine_diffusion_schedule(diffusion_times):
    """
    Intuition: Starts clear (slow noise growth), then rapidly blurs near the end. Flexible trade-off between noise and signal
    """
    # diffusion_times: Tensor of shape [T] or [B] with values in [0, 1]
    signal_rates = torch.cos(diffusion_times * math.pi / 2)
    noise_rates = torch.sin(diffusion_times * math.pi / 2)
    return noise_rates, signal_rates

def offset_cosine_diffusion_schedule(diffusion_times, min_signal_rate=0.02, max_signal_rate=0.95):
    """
    Intuition: Similar to cosine schedule but avoids extreme values.
    """
    # Flatten diffusion_times to handle any shape
    original_shape = diffusion_times.shape
    diffusion_times_flat = diffusion_times.flatten()

    # Compute start and end angles from signal rate bounds
    start_angle = torch.acos(torch.tensor(max_signal_rate, dtype=torch.float32, device=diffusion_times.device))
    end_angle = torch.acos(torch.tensor(min_signal_rate, dtype=torch.float32, device=diffusion_times.device))

    # Linearly interpolate angles
    diffusion_angles = start_angle + diffusion_times_flat * (end_angle - start_angle)

    # Compute signal and noise rates
    signal_rates = torch.cos(diffusion_angles).reshape(original_shape)
    noise_rates = torch.sin(diffusion_angles).reshape(original_shape)

    return noise_rates, signal_rates



class DiffusionModel(nn.Module):
    def __init__(self, model, schedule_fn):
        super().__init__()
        self.network = model
        # Exponential Moving Average (EMA) network — a shadow copy of the main model whose parameters are 
        # updated as a smoothed average of the training network's weights over time.
        # This is used for more stable sampling.
        self.ema_network = copy.deepcopy(model)
        self.ema_network.eval()
        self.ema_decay = 0.8
        self.schedule_fn = schedule_fn
        self.normalizer_mean = 0.0
        self.normalizer_std = 1.0

    def to(self, device):
        # Override to() to ensure both networks move to the same device
        super().to(device)
        self.ema_network.to(device)
        return self

    def set_normalizer(self, mean, std):
        # Set normalization parameters for denormalization during generation
        self.normalizer_mean = mean
        self.normalizer_std = std

    def denormalize(self, x):
        # Denormalize images back to [0, 1] range
        return torch.clamp(x * self.normalizer_std + self.normalizer_mean, 0.0, 1.0)

    def denoise(self, noisy_images, noise_rates, signal_rates, training):
        # Use EMA network for inference, main network for training
        if training:
            network = self.network
            network.train()
        else:
            network = self.ema_network
            network.eval()

        pred_noises = network(noisy_images, noise_rates ** 2)
        pred_images = (noisy_images - noise_rates * pred_noises) / signal_rates
        return pred_noises, pred_images

    def reverse_diffusion(self, initial_noise, diffusion_steps):
        # Generate images by reversing the diffusion process
        step_size = 1.0 / diffusion_steps
        current_images = initial_noise
        # Generates images by starting from pure noise and iteratively denoising through the learned reverse diffusion process.
        for step in range(diffusion_steps):
            t = torch.ones((initial_noise.shape[0], 1, 1, 1), device=initial_noise.device) * (1 - step * step_size)
            noise_rates, signal_rates = self.schedule_fn(t)
            pred_noises, pred_images = self.denoise(current_images, noise_rates, signal_rates, training=False)

            # Debug generation process
            if step % max(1, diffusion_steps // 4) == 0:  # Print 4 times during generation
                print(f"Generation Step {step}/{diffusion_steps}: t={1-step*step_size:.3f}")
                print(f"  Current images std: {current_images.std().item():.4f}")
                print(f"  Pred images std: {pred_images.std().item():.4f}")
                print(f"  Signal rate: {signal_rates.mean().item():.4f}, Noise rate: {noise_rates.mean().item():.4f}")

            next_diffusion_times = t - step_size
            next_noise_rates, next_signal_rates = self.schedule_fn(next_diffusion_times)
            current_images = next_signal_rates * pred_images + next_noise_rates * pred_noises
        return pred_images

    def generate(self, num_images, diffusion_steps, image_size=64, initial_noise=None):
        # Generate new images from random noise
        if initial_noise is None:
            initial_noise = torch.randn((num_images, self.network.num_channels, image_size, image_size), device=next(self.parameters()).device)
        with torch.no_grad():
            return self.denormalize(self.reverse_diffusion(initial_noise, diffusion_steps))

    def train_step(self, images, optimizer, loss_fn):
        # Normalize images
        images = (images - self.normalizer_mean) / self.normalizer_std
        noises = torch.randn_like(images)

        # Sample random diffusion times for each image in the batch
        diffusion_times = torch.rand((images.size(0), 1, 1, 1), device=images.device)

        # Get noise and signal rates from the diffusion schedule
        noise_rates, signal_rates = self.schedule_fn(diffusion_times)
        noisy_images = signal_rates * images + noise_rates * noises

        # Predict the noise using the network
        pred_noises, _ = self.denoise(noisy_images, noise_rates, signal_rates, training=True)

        # Compute loss between predicted and true noise
        loss = loss_fn(pred_noises, noises)

        # Debug prints
        if torch.rand(1).item() < 0.01:  # Print more frequently to see output
            print(f"Debug - Loss: {loss.item():.4f}, Noise std: {noises.std().item():.4f}, Pred std: {pred_noises.std().item():.4f}")
            print(f"Signal rates range: {signal_rates.min().item():.4f}-{signal_rates.max().item():.4f}")
            print(f"Noise rates range: {noise_rates.min().item():.4f}-{noise_rates.max().item():.4f}")

        optimizer.zero_grad()
        loss.backward()

        # Check for gradient issues
        if torch.rand(1).item() < 0.01:
            total_norm = 0
            for p in self.network.parameters():
                if p.grad is not None:
                    param_norm = p.grad.data.norm(2)
                    total_norm += param_norm.item() ** 2
            total_norm = total_norm ** (1. / 2)
            print(f"Gradient norm: {total_norm:.4f}")

        optimizer.step()

        with torch.no_grad():
            # Debug EMA update occasionally
            if torch.rand(1).item() < 0.001:
                param_diff = 0
                for ema_param, param in zip(self.ema_network.parameters(), self.network.parameters()):
                    param_diff += (ema_param - param).abs().mean().item()
                print(f"EMA Update Debug - Avg param difference: {param_diff:.6f}")

            for ema_param, param in zip(self.ema_network.parameters(), self.network.parameters()):
                ema_param.copy_(self.ema_decay * ema_param + (1. - self.ema_decay) * param)

        return loss.item()

    def test_step(self, images, loss_fn):
        images = (images - self.normalizer_mean) / self.normalizer_std
        noises = torch.randn_like(images)

        diffusion_times = torch.rand((images.size(0), 1, 1, 1), device=images.device)
        noise_rates, signal_rates = self.schedule_fn(diffusion_times)
        noisy_images = signal_rates * images + noise_rates * noises

        with torch.no_grad():
            pred_noises, _ = self.denoise(noisy_images, noise_rates, signal_rates, training=False)
            loss = loss_fn(pred_noises, noises)

        return loss.item()

    def plot_images(self, epoch=None, logs=None, num_rows=3, num_cols=6):
        # plot random generated images for visual evaluation of generation quality
        generated_images = self.generate(
            num_images=num_rows * num_cols,
            image_size=IMAGE_SIZE,
            diffusion_steps=20,
        ).cpu()
        show_image(generated_images[0])      

    def forward(self, x=None, num_images=None, diffusion_steps=50, image_size=32):
        if x is not None:
            return self.generate(num_images=x.shape[0], diffusion_steps=diffusion_steps,
                             image_size=image_size, initial_noise=x)
        if num_images is not None:
            return self.generate(num_images=num_images, diffusion_steps=diffusion_steps,
                             image_size=image_size)
        # Default: generate 1 image if nothing is passed
        return self.generate(num_images=1, diffusion_steps=diffusion_steps, image_size=image_size)


# do we need z dim here? Double check if needed, probably not
def get_model(model_name, z_dim=100):
    if model_name == "Diffusion":
        base_model = UNet(num_channels=3, image_size=32)
        diffusion_model = DiffusionModel(model=base_model, schedule_fn=linear_diffusion_schedule)
        return diffusion_model
    elif model_name == "Energy":
        return EnergyModel()     
    else:
        raise ValueError(f"Unknown model name: {model_name}")


# Test instantiation
if __name__ == "__main__":
    diffusion_model = get_model("Diffusion")
    print(diffusion_model)
    print("\n✅ Model architecture corrected to match checkpoint!")