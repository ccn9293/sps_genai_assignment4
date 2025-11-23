import torch
import torch.nn as nn
import torch.optim as optim
from dataloader import train_loader, test_loader, get_data_loader
from model_diffusion import UNet, DiffusionModel, linear_diffusion_schedule, get_model, offset_cosine_diffusion_schedule
from trainer import train_diffusion
from generator import generate_samples_diffusion, save_samples, plot_samples



def main():
    epochs=10
    lr=0.00004
    # what about z-dim= ??
    device=torch.device('mps') if torch.backends.mps.is_available() else torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    train_loader = get_data_loader('data/train', batch_size=100, train=True)
    test_loader = get_data_loader('data/test', batch_size=100, train=False)

    # Train Diffusion Model
    print("\n" + "="*70)
    print("TRAINING DIFFUSION MODEL")
    print("="*70)
    
    # Initialize Diffusion Model 
    unet = UNet(image_size=32, num_channels=3, embedding_dim=32)
    diffusion = DiffusionModel(unet, schedule_fn=offset_cosine_diffusion_schedule)
    diffusion.set_normalizer(mean=0.5, std=0.5) 
    
    optimizer_diff = optim.Adam(diffusion.network.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    
    print(f"Model parameters: {sum(p.numel() for p in diffusion.network.parameters()):,}")
    print("\nStarting training...")
    
    train_diffusion(
        diffusion, train_loader, test_loader, optimizer_diff, loss_fn,
        epochs=epochs, device=device
    )
    
    # Should I here use the generate_samples_diffusion function??
    # Generate final samples
    print("\nGenerating final Diffusion samples...")
    diffusion.eval()
    diffusion.to(device)

    final_samples = generate_samples_diffusion(
        diffusion_model=diffusion,
        num_images=16, 
        diffusion_steps=50, 
        image_size=32)
    save_samples(final_samples, 'checkpoints/diffusion/final_samples.png')
    plot_samples(final_samples, n=8)
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)
    print("\nCheckpoints saved in:")
    print("  - checkpoints/ebm/")
    print("  - checkpoints/diffusion/")


if __name__ == "__main__":
    main()


