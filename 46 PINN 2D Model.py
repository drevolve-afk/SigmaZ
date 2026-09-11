import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np


# 1. Define the network architecture directly so the script is self-contained
class SigmaZPINN(nn.Module):
    def __init__(self, layers=[3, 64, 64, 64, 2]):
        super(SigmaZPINN, self).__init__()
        net_layers = []
        for i in range(len(layers) - 1):
            net_layers.append(nn.Linear(layers[i], layers[i + 1]))
            if i < len(layers) - 2:
                net_layers.append(nn.Tanh())
        self.network = nn.Sequential(*net_layers)

    def forward(self, t, x, y):
        coords = torch.cat([t, x, y], dim=1)
        outputs = self.network(coords)
        theta = outputs[:, 0:1]
        psi = outputs[:, 1:2]
        return theta, psi


def evaluate_and_visualize_pinn(model, resolution=128, t_snapshot=0.5):
    """
    Evaluates the trained PINN on a 2D spatial grid at a fixed time snapshot
    and generates publication-quality heatmaps.
    """
    model.eval()

    # Create a 2D spatial mesh grid over domain [0, 1] x [0, 1]
    x_vals = np.linspace(0.0, 1.0, resolution)
    y_vals = np.linspace(0.0, 1.0, resolution)
    X, Y = np.meshgrid(x_vals, y_vals)

    # Flatten grids for neural network batch evaluation
    x_flat = X.flatten()
    y_flat = Y.flatten()
    t_flat = np.full_like(x_flat, t_snapshot)

    # Convert to PyTorch tensors
    t_tensor = torch.tensor(t_flat, dtype=torch.float32).unsqueeze(1)
    x_tensor = torch.tensor(x_flat, dtype=torch.float32).unsqueeze(1)
    y_tensor = torch.tensor(y_flat, dtype=torch.float32).unsqueeze(1)

    # Forward pass through the PINN model
    with torch.no_grad():
        theta_pred, psi_pred = model(t_tensor, x_tensor, y_tensor)

    # Reshape back to 2D grid shape (resolution x resolution)
    Theta_grid = theta_pred.numpy().reshape(resolution, resolution)
    Psi_grid = psi_pred.numpy().reshape(resolution, resolution)

    # Plotting results using Matplotlib (using raw strings `r'...'` for LaTeX labels)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=300)

    im0 = axes[0].imshow(Theta_grid, extent=[0, 1, 0, 1], origin='lower', cmap='viridis')
    axes[0].set_title(r'Axion Phase Field $\theta(x, y)$ at $t = ' + str(t_snapshot) + '$', fontsize=12)
    axes[0].set_xlabel('$x$', fontsize=10)
    axes[0].set_ylabel('$y$', fontsize=10)
    fig.colorbar(im0, ax=axes[0], label=r'$\theta$')

    im1 = axes[1].imshow(Psi_grid, extent=[0, 1, 0, 1], origin='lower', cmap='plasma')
    axes[1].set_title(r'Condensate Amplitude $\psi(x, y)$ at $t = ' + str(t_snapshot) + '$', fontsize=12)
    axes[1].set_xlabel('$x$', fontsize=10)
    axes[1].set_ylabel('$y$', fontsize=10)
    fig.colorbar(im1, ax=axes[1], label=r'$\psi$')

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    trained_model = SigmaZPINN(layers=[3, 32, 32, 2])

    # If you saved weights during training, uncomment the line below:
    # trained_model.load_state_dict(torch.load("sigmaz_pinn_weights.pth"))

    print("Evaluating PINN model across spatial grid...")
    evaluate_and_visualize_pinn(trained_model, resolution=256, t_snapshot=0.5)