import os
import torch
import torch.nn as nn
import torch.optim as optim
import tqdm 
from tqdm import tqdm
from model_diffusion import UNet, DiffusionModel, offset_cosine_diffusion_schedule
from model_energy import EnergyModel, EBM
from dataloader import train_loader, test_loader
from generator import save_samples, plot_samples, generate_samples_diffusion, generate_samples_energy



def train_diffusion(model, train_loader, val_loader, optimizer, loss_fn, epochs=50, device='cuda', checkpoint_dir='checkpoints/diffusion'):
    os.makedirs(checkpoint_dir, exist_ok=True)
    model.to(device)
    best_val_loss = float('inf')

    for epoch in range(epochs):
        model.train()
        train_losses = []

        # Training Loop: 
        loader_with_progress = tqdm(train_loader, ncols=120, desc=f'Epoch {epoch+1}/{epochs} [Train]')
        for images, _  in loader_with_progress:
            images = images.to(device)
            loss = model.train_step(images, optimizer, loss_fn)
            train_losses.append(loss)
            loader_with_progress.set_postfix(loss=f'{loss:.4f}')

        avg_train_loss = sum(train_losses) / len(train_losses)

        # Validation: 
        model.eval()
        val_losses = []
        for images, _ in tqdm(val_loader, desc=f"Epoch {epoch+1} [Val]"):
            images = images.to(device)
            loss = model.test_step(images, loss_fn)
            val_losses.append(loss)
            loader_with_progress.set_postfix(loss=f'{avg_train_loss:.4f}')

        avg_val_loss = sum(val_losses) / len(val_losses)
        

        # Save checkpoint every epoch
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.network.state_dict(),
            'ema_model_state_dict': model.ema_network.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': avg_train_loss,
            'val_loss': avg_val_loss,
            'normalizer_mean': model.normalizer_mean,
            'normalizer_std': model.normalizer_std
        }

        # Save latest checkpoint
        checkpoint_path = os.path.join(checkpoint_dir, f'diffusion_epoch_{epoch+1:03d}.pth')
        torch.save(checkpoint, checkpoint_path)
        print(f"Checkpoint saved: {checkpoint_path}")

        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_checkpoint_path = os.path.join(checkpoint_dir, 'diffusion_best.pth')
            torch.save(checkpoint, best_checkpoint_path)
            print(f"New best model saved at epoch {epoch+1} with val_loss: {avg_val_loss:.4f}")

        print(f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        print(f"Checkpoint saved: {checkpoint_path}")

        if (epoch + 1) % 5 == 0:
            print("Generating samples...")
            model.eval()
            samples = model.generate(
                num_images=16, diffusion_steps=50, image_size=32)
            save_samples(samples, os.path.join(checkpoint_dir, f'samples_epoch_{epoch+1}.png'))

    return model    

# What do I do here?? Only try to implement when the images dont become clearer.
# If they dont, check this part to see if they improve.

#images, _ = next(iter(train_loader))
#noises = torch.randn(size=(BATCH_SIZE, 1, IMAGE_SIZE, IMAGE_SIZE))

#diffusion_times = torch.rand((BATCH_SIZE,), device=images.device)  # scalar per sample
#diffusion_times = diffusion_times.view(BATCH_SIZE, 1, 1, 1)         # for broadcasting

#noise_rates, signal_rates = linear_diffusion_schedule(diffusion_times)
#noisy_images = signal_rates * images + noise_rates * noises
  


def load_checkpoint(model, optimizer, checkpoint_path, device='cuda'):
    """
    Load a saved checkpoint and restore model, EMA, and optimizer states
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model.network.load_state_dict(checkpoint['model_state_dict'])
    model.ema_network.load_state_dict(checkpoint['ema_model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    # Restore normalizer settings
    model.normalizer_mean = checkpoint['normalizer_mean']
    model.normalizer_std = checkpoint['normalizer_std']

    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    print(f"Train Loss: {checkpoint['train_loss']:.4f}, Val Loss: {checkpoint['val_loss']:.4f}")

    return checkpoint['epoch']




# ENERGY-BASED MODEL TRAINING --> WAIT FOR MARYAMS CODE!!!

def train_energy(model, train_loader, val_loader, optimizer, epochs=50, device='cuda', checkpoint_dir='checkpoints/energy'):
    
    os.makedirs(checkpoint_dir, exist_ok=True)

    model.to(device)
    best_val_cdiv = float('-inf')
    
    for epoch in range(epochs):
        model.reset_metrics()
        
        # Training loop
        loader_with_progress = tqdm(
            train_loader, 
            desc=f'Epoch {epoch+1}/{epochs} [Train]',
            ncols=120
        )
        
        for images, _ in loader_with_progress:
            images = images.to(device)
            metrics = model.train_step(images, optimizer)
            loader_with_progress.set_postfix({
                'loss': f"{metrics['loss']:.4f}",
                'cdiv': f"{metrics['cdiv']:.4f}"
            })
        
        train_metrics = model.metrics()
        
        # Validation
        model.reset_metrics()
        for images, _ in tqdm(val_loader, desc=f'Epoch {epoch+1} [Val]'):
            images = images.to(device)
            model.test_step(images)
        
        val_metrics = model.metrics()
        
        # Print epoch summary
        print(f"Epoch {epoch+1}/{epochs}")
        print(f"  Train - Loss: {train_metrics['loss']:.4f}, CDiv: {train_metrics['cdiv']:.4f}, "
              f"Real: {train_metrics['real']:.4f}, Fake: {train_metrics['fake']:.4f}")
        print(f"  Val   - CDiv: {val_metrics['cdiv']:.4f}, "
              f"Real: {val_metrics['real']:.4f}, Fake: {val_metrics['fake']:.4f}")
        
        # Save checkpoint
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_metrics': train_metrics,
            'val_metrics': val_metrics
        }
        
        checkpoint_path = os.path.join(
            checkpoint_dir, f'ebm_epoch_{epoch+1:03d}.pth'
        )
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if val_metrics['cdiv'] > best_val_cdiv:
            best_val_cdiv = val_metrics['cdiv']
            best_path = os.path.join(checkpoint_dir, 'ebm_best.pth')
            torch.save(checkpoint, best_path)
            print(f"New best model saved (cdiv: {best_val_cdiv:.4f})")
        
        # Generate and save samples periodically
        if (epoch + 1) % 5 == 0:
            print("  Generating samples...")
            # Create random noise as starting point
            inp_imgs = torch.randn(16, 3, 32, 32, device=device) * 2 - 1  
            
            samples = generate_samples_energy(
                nn_energy_model=model.model,  
                inp_imgs=inp_imgs,
                steps=100,
                step_size=model.step_size,   
                noise_std=model.noise    
            )
            save_samples(
                samples, 
                os.path.join(checkpoint_dir, f'samples_epoch_{epoch+1}.png')
            )
    
    return model