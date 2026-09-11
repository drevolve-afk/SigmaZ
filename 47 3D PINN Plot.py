import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np


# 1. Self-contained PINN Model Definition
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


def plot_3d_surfaces(model, resolution=100, t_snapshot=0.5):
    """
    Evaluates the PINN model and generates a dual 3D surface plot
    for the axion phase field and condensate amplitude.
    """
    model.eval()

    # Create 2D mesh grid
    x_vals = np.linspace(0.0, 1.0, resolution)
    y_vals = np.linspace(0.0, 1.0, resolution)
    X, Y = np.meshgrid(x_vals, y_vals)

    # Prepare flat arrays for neural network evaluation
    x_flat = X.flatten()
    y_flat = Y.flatten()
    t_flat = np.full_like(x_flat, t_snapshot)

    t_tensor = torch.tensor(t_flat, dtype=torch.float32).unsqueeze(1)
    x_tensor = torch.tensor(x_flat, dtype=torch.float32).unsqueeze(1)
    y_tensor = torch.tensor(y_flat, dtype=torch.float32).unsqueeze(1)

    with torch.no_grad():
        theta_pred, psi_pred = model(t_tensor, x_tensor, y_tensor)

    # Reshape back to 2D grid shape
    Theta_grid = theta_pred.numpy().reshape(resolution, resolution)
    Psi_grid = psi_pred.numpy().reshape(resolution, resolution)

    # Initialize 3D figure layout with high DPI for publication readiness
    fig = plt.figure(figsize=(8, 3.5), dpi=300)

    # --- Subplot 1: Axion Phase Field 3D Surface ---
    ax1 = fig.add_subplot(121, projection='3d')
    surf1 = ax1.plot_surface(X, Y, Theta_grid, cmap='viridis', edgecolor='none', alpha=0.9, rstride=2, cstride=2)
    ax1.set_title(r'3D Surface: Axion Phase $\theta(x, y)$', fontsize=11, pad=10)
    ax1.set_xlabel('$x$', fontsize=9, labelpad=8)
    ax1.set_ylabel('$y$', fontsize=9, labelpad=8)
    ax1.set_zlabel(r'$\theta$', fontsize=9, labelpad=8)
    fig.colorbar(surf1, ax=ax1, shrink=0.5, aspect=10, label=r'$\theta$')
    ax1.view_init(elev=30, azim=225)  # Optimized viewing angle for diagonal gradients

    # --- Subplot 2: Condensate Amplitude 3D Surface ---
    ax2 = fig.add_subplot(122, projection='3d')
    surf2 = ax2.plot_surface(X, Y, Psi_grid, cmap='plasma', edgecolor='none', alpha=0.9, rstride=2, cstride=2)
    ax2.set_title(r'3D Surface: Condensate Amplitude $\psi(x, y)$', fontsize=11, pad=10)
    ax2.set_xlabel('$x$', fontsize=9, labelpad=8)
    ax2.set_ylabel('$y$', fontsize=9, labelpad=8)
    ax2.set_zlabel(r'$\psi$', fontsize=9, labelpad=8)
    fig.colorbar(surf2, ax=ax2, shrink=0.5, aspect=10, label=r'$\psi$')
    ax2.view_init(elev=30, azim=225)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    trained_model = SigmaZPINN(layers=[3, 32, 32, 2])

    # If you have saved model weights, load them here:
    # trained_model.load_state_dict(torch.load("sigmaz_pinn_weights.pth"))

    print("Generating 3D topological surface plots...")
    plot_3d_surfaces(trained_model, resolution=120, t_snapshot=0.5)