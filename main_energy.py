import torch
import torch.nn as nn
import torch.optim as optim
from dataloader import train_loader, test_loader, get_data_loader
from model_energy import energy_model, get_model, EBM
from trainer import train_energy
from generator import generate_samples_energy, save_samples, plot_samples



def main():
    epochs=10
    lr=0.00004
    # what about z-dim= ??
    device=torch.device('mps') if torch.backends.mps.is_available() else torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    train_loader = get_data_loader('data/train', batch_size=100, train=True)
    test_loader = get_data_loader('data/test', batch_size=100, train=False)

    # Train Energy-Based Model
    print("\n" + "="*70)
    print("TRAINING ENERGY-BASED MODEL")
    print("="*70)
    
    # Initialize EBM (following notebook hyperparameters)
    energy_net = get_model("Energy")
    energy_model = EBM(
        energy_net,
        alpha=0.1,        # Regularization weight
        steps=60,         # Langevin dynamics steps
        step_size=10,     # Step size for gradient descent
        noise=0.005,      # Noise std
        device=device
    )
    optimizer_ebm = optim.Adam(energy_model.model.parameters(), lr=lr)
    
    
    print(f"Model parameters: {sum(p.numel() for p in energy_model.model.parameters()):,}")
    print("\nStarting training...")
    
    trained_energy=train_energy(
        energy_model, train_loader, test_loader, optimizer_ebm,
        epochs=epochs, device=device)
    
    # Generate final samples
    print("\nGenerating final EBM samples...")
    energy_model.eval()
    z = torch.rand((16, 3, 32, 32), device=device) * 2 - 1
    final_samples = generate_samples_energy(
        nn_energy_model=energy_model.model, 
        inp_imgs=z,
        steps=100,
        step_size=energy_model.step_size,
        noise_std=energy_model.noise)
    save_samples(final_samples, 'checkpoints/energy/final_samples.png')
    plot_samples(final_samples, n=8)

if __name__ == "__main__":
    main()

