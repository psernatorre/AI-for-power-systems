
import torch
import torch.nn as nn
import numpy as np
from scipy.integrate import solve_ivp
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def dynamics(t, z, m, c):
    x, y = z
    dx = y
    dy = -m * y - c * x
    return [dx, dy]

ic = [1.0, 0.0]

# Solve the ODE
t_max = 10.0
m_true = 2.5
c_true = 0.5
solution = solve_ivp(dynamics, [0.0, t_max], ic, dense_output=True,  args=(m_true, c_true), method='Radau', max_step=0.001)

tps = np.linspace(0, t_max, 500)
n_tps = len(tps)
interp_sol = solution.sol(tps)
x = interp_sol[0]

fig = make_subplots(
    rows=1, cols=1,
    horizontal_spacing=0.15,
    vertical_spacing=0.05,
)

fig.add_trace(go.Scatter(x=tps, y=x, name='QB Model', mode='lines', line=dict(color='red', dash='solid')),
              row=1, col=1)
fig.show()

# Convert to torch tensors
t_data = torch.tensor(tps.reshape(-1, 1), dtype=torch.float64)
x_data = torch.tensor(x.reshape(-1, 1), dtype=torch.float64)

torch.set_default_dtype(torch.float64)

# Neural network
class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 1)
        )

        # Unknown positive parameters
        self.log_m = nn.Parameter(torch.tensor(0.0))
        self.log_c = nn.Parameter(torch.tensor(0.0))

    def forward(self, t):
        return self.net(t)

    @property
    def m(self):
        return torch.exp(self.log_m)

    @property
    def c(self):
        return torch.exp(self.log_c)


model = PINN()

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Initial conditions
x0 = torch.tensor([[1.0]])
v0 = torch.tensor([[0.0]])

# Training
for epoch in range(20000):

    optimizer.zero_grad()

    # Data loss
    x_pred = model(t_data)
    loss_data = torch.mean((x_pred - x_data)**2)

    # Physics residual at collocation points
    t_f = t_data.detach().clone().requires_grad_(True)

    x = model(t_f)

    dx = torch.autograd.grad(
        x, t_f, torch.ones_like(x),
        create_graph=True
    )[0]

    ddx = torch.autograd.grad(
        dx, t_f, torch.ones_like(dx),
        create_graph=True
    )[0]

    residual = ddx + model.m * dx + model.c * x

    loss_physics = torch.mean(residual**2)

    # Initial condition loss
    t0 = torch.zeros((1, 1), requires_grad=True)
    x_init = model(t0)

    dx_init = torch.autograd.grad(
        x_init, t0, torch.ones_like(x_init),
        create_graph=True
    )[0]

    loss_ic = (x_init - x0).pow(2).mean() \
              + (dx_init - v0).pow(2).mean()

    # Total loss
    loss = loss_data + loss_physics + 100 * loss_ic

    loss.backward()
    optimizer.step()

    if epoch % 1000 == 0:
        print(
            epoch,
            model.m.item(),
            model.c.item(),
            loss.item()
        )

print("Estimated m:", model.m.item())
print("Estimated c:", model.c.item())
