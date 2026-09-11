import torch
import torch.nn as nn
import torch.optim as optim


class SigmaZPINN(nn.Module):
    def __init__(self, layers=[3, 64, 64, 64, 2]):
        """
        Multilayer Perceptron for the SigmaZ framework PINN.
        Inputs: (t, x, y) concatenated
        Outputs: (theta, psi_condensate)
        """
        super(SigmaZPINN, self).__init__()

        net_layers = []
        for i in range(len(layers) - 1):
            net_layers.append(nn.Linear(layers[i], layers[i + 1]))
            if i < len(layers) - 2:
                net_layers.append(nn.Tanh())  # Smooth activations for gradient computation

        self.network = nn.Sequential(*net_layers)

    def forward(self, t, x, y):
        coords = torch.cat([t, x, y], dim=1)
        outputs = self.network(coords)
        theta = outputs[:, 0:1]
        psi = outputs[:, 1:2]
        return theta, psi


class SigmaZLossCalculator(nn.Module):
    def __init__(self, initial_alpha=0.1, initial_fa=1.0, lambda_tv=0.05):
        super(SigmaZLossCalculator, self).__init__()
        # Register physical constants as learnable nn.Parameters for inverse problem solving
        self.alpha_a = nn.Parameter(torch.tensor([initial_alpha], dtype=torch.float32))
        self.f_a = nn.Parameter(torch.tensor([initial_fa], dtype=torch.float32))
        self.lambda_tv = lambda_tv

    def pde_residual_loss(self, model, t, x, y):
        """
        Calculates the PDE residual for the modified axion field equation:
        Box(theta) + dV/dtheta + (alpha_a / 4f_a) * (d_theta_x * d_theta_y) = 0
        """
        theta, psi = model(t, x, y)

        # Compute first derivatives individually using autograd
        d_theta_t = torch.autograd.grad(theta, t, grad_outputs=torch.ones_like(theta),
                                        create_graph=True, retain_graph=True)[0]
        d_theta_x = torch.autograd.grad(theta, x, grad_outputs=torch.ones_like(theta),
                                        create_graph=True, retain_graph=True)[0]
        d_theta_y = torch.autograd.grad(theta, y, grad_outputs=torch.ones_like(theta),
                                        create_graph=True, retain_graph=True)[0]

        # Compute second derivatives (Laplacian / Box operator)
        d_theta_tt = torch.autograd.grad(d_theta_t, t, grad_outputs=torch.ones_like(d_theta_t),
                                         create_graph=True, retain_graph=True)[0]
        d_theta_xx = torch.autograd.grad(d_theta_x, x, grad_outputs=torch.ones_like(d_theta_x),
                                         create_graph=True, retain_graph=True)[0]
        d_theta_yy = torch.autograd.grad(d_theta_y, y, grad_outputs=torch.ones_like(d_theta_y),
                                         create_graph=True, retain_graph=True)[0]

        # D'Alembertian in (1+2)D (+, -, - metric)
        box_theta = -d_theta_tt + d_theta_xx + d_theta_yy

        # Periodic potential derivative dV/dtheta ~ sin(theta) for axions
        dV_dtheta = torch.sin(theta)

        # Anomaly term using the learnable parameters alpha_a and f_a
        anomaly_term = (self.alpha_a / (4.0 * torch.abs(self.f_a) + 1e-8)) * (d_theta_x * d_theta_y)

        # Complete field equation residual
        residual = box_theta - dV_dtheta + anomaly_term
        return torch.mean(residual ** 2)

    def total_variation_loss(self, model, t, x, y):
        """Enforces Total Variation (TV) regularization to maintain sharp defect boundaries."""
        theta, _ = model(t, x, y)

        d_theta_x = torch.autograd.grad(theta, x, grad_outputs=torch.ones_like(theta),
                                        create_graph=True, retain_graph=True)[0]
        d_theta_y = torch.autograd.grad(theta, y, grad_outputs=torch.ones_like(theta),
                                        create_graph=True, retain_graph=True)[0]

        grad_magnitude = torch.sqrt(d_theta_x ** 2 + d_theta_y ** 2 + 1e-8)
        return torch.mean(grad_magnitude)

    def compute_total_loss(self, model, t, x, y):
        loss_pde = self.pde_residual_loss(model, t, x, y)
        loss_tv = self.total_variation_loss(model, t, x, y)
        return loss_pde + self.lambda_tv * loss_tv


# --- Full Training & Optimization Loop ---
if __name__ == "__main__":
    # Initialize collocation points with explicit gradient tracking enabled
    n_pts = 500
    t_data = torch.rand(n_pts, 1, requires_grad=True)
    x_data = torch.rand(n_pts, 1, requires_grad=True)
    y_data = torch.rand(n_pts, 1, requires_grad=True)

    # Initialize model and loss calculator (with learnable parameters)
    pinn_model = SigmaZPINN(layers=[3, 32, 32, 2])
    loss_calc = SigmaZLossCalculator(initial_alpha=0.1, initial_fa=1.0, lambda_tv=0.05)

    # Combine model weights and physical constants into a single optimizer
    optimizer = optim.Adam(
        list(pinn_model.parameters()) + list(loss_calc.parameters()),
        lr=0.001
    )

    epochs = 20000
    print("Starting PINN training and parameter optimization loop...")

    pinn_model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()

        # Compute loss across collocation batch
        loss = loss_calc.compute_total_loss(pinn_model, t_data, x_data, y_data)

        # Check for numerical instability (NaNs)
        if torch.isnan(loss):
            print(f"Numerical instability encountered at epoch {epoch}. Stopping training.")
            break

        loss.backward()
        optimizer.step()

        # Periodic status update
        if (epoch + 1) % 100 == 0 or epoch == 0:
            with torch.no_grad():
                alpha_val = loss_calc.alpha_a.item()
                fa_val = loss_calc.f_a.item()
            print(
                f"Epoch [{epoch + 1}/{epochs}] | Loss: {loss.item():.6f} | Learned alpha_a: {alpha_val:.4f} | Learned f_a: {fa_val:.4f}")

    print("PINN training execution completed successfully.")