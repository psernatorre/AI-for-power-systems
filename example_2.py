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

# Solve the ODE
t_max = 10.0
m_true = 2.5
c_true = 0.5

x_sim = []
t_sim = np.linspace(0, t_max, 500)
n_sim = 10

# generate random initial conditions and simulate the system multiple times
ic_sim = []
for i in range(n_sim):
    ic = [np.random.uniform(-1, 1), np.random.uniform(-1, 1)]
    ic_sim.append(ic)

for i in range(n_sim):
    solution = solve_ivp(dynamics, [0.0, t_max], ic_sim[i], dense_output=True,  args=(m_true, c_true), method='Radau', max_step=0.001)
    interp_sol = solution.sol(t_sim)
    x_sim.append(interp_sol[0])


fig = make_subplots(rows=1, cols=1)
for i in range(n_sim):
    fig.add_trace(go.Scatter(x=t_sim, y=x_sim[i], name=f'Simulation {i+1}', mode='lines', line=dict(dash='solid')),
                  row=1, col=1)

fig.show()


class TrajectoryNN(nn.Module):
    """
    Physics-Informed Neural Network (PINN) for a single trajectory.
    """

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

    def forward(self, t):
        return self.net(t)

    
class MultiSimulationPINN(nn.Module):
    """
    Physics-Informed Neural Network (PINN) for multiple trajectories with shared physical parameters.
    """

    def __init__(self, num_simulations):

        super().__init__()

        # Independent neural networks
        self.networks = nn.ModuleList([
            TrajectoryNN()
            for _ in range(num_simulations)
        ])
        # ModuleList registers all the neural networks as part of the parent model. Therefore, their weights and biases are included in the optimization process.

        # Shared physical parameters
        self.log_m = nn.Parameter(torch.tensor(0.0))
        self.log_c = nn.Parameter(torch.tensor(0.0))

    @property
    def m(self):
        return torch.exp(self.log_m)

    @property
    def c(self):
        return torch.exp(self.log_c)

    def forward(self, t, simulation_id):
        """
        Return the output of the neural network corresponding to the given simulation ID and the input time t.
        """
        return self.networks[simulation_id](t)

# initialize the multi-simulation PINN model with the number of simulations
model = MultiSimulationPINN(num_simulations=n_sim)

# define the optimizer for the model parameters, including both the neural network weights and the shared physical parameters
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-3
)

# training loop
for epoch in range(5000):

    # zero the gradients of the optimizer to prepare for the next optimization step
    optimizer.zero_grad()

    # Data loss for each simulation
    loss_data = 0.0
    for i in range(n_sim):
        t_data = torch.tensor(t_sim, dtype=torch.float32).unsqueeze(1)
        x_data = torch.tensor(x_sim[i], dtype=torch.float32).unsqueeze(1)

        x_pred = model(t_data, simulation_id=i)
        loss_data += torch.mean((x_pred - x_data)**2)

    # Physics residual at collocation points for each simulation
    loss_physics = 0.0
    for i in range(n_sim):
        t_f = torch.tensor(t_sim, dtype=torch.float32).unsqueeze(1).detach().clone().requires_grad_(True)

        x = model(t_f, simulation_id=i)

        dx = torch.autograd.grad(
            x, t_f, torch.ones_like(x),
            create_graph=True
        )[0]

        ddx = torch.autograd.grad(
            dx, t_f, torch.ones_like(dx),
            create_graph=True
        )[0]

        # Physics-informed loss based on the ODE: ddx + m * dx + c * x = 0
        physics_residual = ddx + model.m * dx + model.c * x
        loss_physics += torch.mean(physics_residual**2)

    # Initial condition loss for each simulation
    loss_ic = 0.0
    for i in range(n_sim):
        t0 = torch.zeros((1, 1), requires_grad=True)
        x_init = model(t0, simulation_id=i)

        dx_init = torch.autograd.grad(
            x_init, t0, torch.ones_like(x_init),
            create_graph=True
        )[0]

        # Initial conditions for each simulation
        x0 = torch.tensor([[ic_sim[i][0]]], dtype=torch.float32)
        v0 = torch.tensor([[ic_sim[i][1]]], dtype=torch.float32)

        loss_ic += (x_init - x0).pow(2).mean()
        
    # Total loss
    loss = loss_data + loss_physics + loss_ic

    # Calculate gradients of the loss with respect to the trainable parameters.
    # It calculates how the parameters should change to reduce the loss
    loss.backward()

    # Update the model parameters using the optimizer.
    # It actually performs the parameter updates.
    optimizer.step()

    if epoch % 100 == 0:
        print(f'Epoch {epoch}, Loss: {loss.item()}, m: {model.m.item()}, c: {model.c.item()}')