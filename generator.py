import torch
import os
import matplotlib.pyplot as plt
from torchvision.utils import make_grid
from model_diffusion import UNet, DiffusionModel, linear_diffusion_schedule, get_model, offset_cosine_diffusion_schedule
from dataloader import train_dataset
import numpy as np


IMAGE_SIZE = 32
# BATCH_SIZE= 32 OR 64. Take out

first_image, first_label = train_dataset[0]
print(first_image.shape)


def show_image(image, label=None):
    print("Label: ", label)
    plt.figure(figsize=(4, 3)) 
    plt.imshow(image.permute(1,2,0).squeeze(), cmap='gray')
    plt.show()


def clip_img(x, mode="auto"):
    if mode == "energy":
        return torch.clamp((x + 1) / 2, 0, 1)
    elif mode == "diffusion":
        return torch.clamp(x, 0, 1)
    else:  # auto-detect
        if x.min() < 0:
            return torch.clamp((x + 1) / 2, 0, 1)
        else:
            return torch.clamp(x, 0, 1)

def plot_samples(samples, n=8):
    samples = clip_img(samples).cpu()
    n = min(n, samples.shape[0])
    fig, axes = plt.subplots(1, n, figsize=(n * 2, 2))
    for i in range(n):
        img = samples[i].permute(1, 2, 0).squeeze()  # CHW to HWC
        axes[i].imshow(img, cmap='gray' if img.ndim == 2 else None)
        axes[i].axis("off")
    plt.show()


def save_samples(samples, filepath, nrow=4):
    samples = samples.detach().cpu()
    samples = (samples + 1) / 2 
    samples = samples.clamp(0, 1)
    grid = make_grid(samples, nrow=nrow)
    img = grid.permute(1, 2, 0).numpy()
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    plt.imsave(filepath, img)


def generate_samples_energy(nn_energy_model, inp_imgs, steps=100, step_size=0.01, noise_std=0.01):
    nn_energy_model.eval()
    # inp_imgs = inp_imgs.clone().detach()
    for _ in range(steps):
        with torch.no_grad():
            noise = torch.randn_like(inp_imgs) * noise_std
            inp_imgs = (inp_imgs + noise).clamp(-1.0, 1.0)

        inp_imgs.requires_grad_(True)

        # Compute energy and gradients
        energy = nn_energy_model(inp_imgs)
        grads, = torch.autograd.grad(energy, inp_imgs, grad_outputs=torch.ones_like(energy))
        
        # Apply gradient clipping for stability
        with torch.no_grad():
            grads = grads.clamp(-0.03, 0.03)
            inp_imgs = (inp_imgs - step_size*grads).clamp(-1.0, 1.0)

    return inp_imgs.detach()



def generate_samples_diffusion(diffusion_model, num_images=16, diffusion_steps=50, image_size=IMAGE_SIZE):
    diffusion_model.eval()
    with torch.no_grad():
        samples_diffusion = diffusion_model.generate(num_images=num_images, image_size=image_size, diffusion_steps=diffusion_steps)
    return samples_diffusion


