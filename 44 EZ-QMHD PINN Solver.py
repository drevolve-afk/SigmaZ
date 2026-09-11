import torch
import torch.nn as nn
import torch.optim as optim


class SigmaZPINN(nn.Module):
    def __init__(self, layers=[3, 64, 64, 64, 2]):
        """
        Multilayer Perceptron for the SigmaZ framework PINN.
        Inputs internally: (t, x, y) concatenated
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


class SigmaZLossCalculator:
    def __init__(self, alpha_a=0.1, f_a=1.0, lambda_tv=0.01):
        self.alpha_a = alpha_a
        self.f_a = f_a
        self.lambda_tv = lambda_tv

    def pde_residual_loss(self, model, t, x, y):
        """
        Calculates the PDE residual for the modified axion field equation:
        Box(theta) + dV/dtheta + (alpha_a / 4f_a) * F * F_tilde = 0
        """
        theta, psi = model(t, x, y)

        # Compute first derivatives individually using autograd with individual leaf tensors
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

        # Mock electromagnetic anomaly term proportional to field gradient products
        anomaly_term = (self.alpha_a / (4.0 * self.f_a)) * (d_theta_x * d_theta_y)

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


# --- Training Execution Example ---
if __name__ == "__main__":
    # Initialize collocation points with explicit gradient tracking enabled
    n_pts = 1000
    t_data = torch.rand(n_pts, 1, requires_grad=True)
    x_data = torch.rand(n_pts, 1, requires_grad=True)
    y_data = torch.rand(n_pts, 1, requires_grad=True)

    # Initialize model and loss calculator
    pinn_model = SigmaZPINN(layers=[3, 32, 32, 2])
    optimizer = optim.Adam(pinn_model.parameters(), lr=0.001)
    loss_calc = SigmaZLossCalculator(lambda_tv=0.05)

    # Training Loop Step Stub
    pinn_model.train()
    optimizer.zero_grad()

    loss = loss_calc.compute_total_loss(pinn_model, t_data, x_data, y_data)
    loss.backward()
    optimizer.step()

    print(f"PINN execution successful. Initial combined loss: {loss.item():.6f}")