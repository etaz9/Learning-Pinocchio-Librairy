"""
Example of Q-table learning with a simple discretized 1-pendulum environment using a
linear Q network (PyTorch implementation).
"""

import signal
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from dpendulum import DPendulum

# --- Random seed
RANDOM_SEED = int((time.time() % 10) * 1000)
print(f"Seed = {RANDOM_SEED}")
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# --- Hyper paramaters
NEPISODES = 500  # Number of training episodes
NSTEPS = 100 # Max episode length
LEARNING_RATE = 0.1  # Step length in optimizer
DECAY_RATE = 0.99  # Discount factor

# --- Environment
env = DPendulum()
NX = env.nx
NU = env.nu


# --- Q-value networks
class QValueNetwork(torch.nn.Module):
    def __init__(self):
        super().__init__()
        # Linear Q network without bias: Q(x) = x W, W initialized in [0, 0.01]
        self.W = torch.nn.Parameter(torch.rand(NX, NU) * 0.01)
        self.optim = torch.optim.SGD(self.parameters(), lr=LEARNING_RATE)

    def forward(self, x):
        """Q-value as a function of x (one-hot of shape [1, NX])."""
        return x @ self.W

    def policy(self, x):
        """Greedy policy as a function of x."""
        with torch.no_grad():
            return int(torch.argmax(self.forward(x), dim=1)[0])

    def update(self, x, qref):
        """One gradient step on || qref - Q(x) ||^2."""
        loss = torch.sum(torch.square(qref - self.forward(x)))
        self.optim.zero_grad()
        loss.backward()
        self.optim.step()


qvalue = QValueNetwork()


def onehot(ix, n=NX):
    """Return a vector which is 0 everywhere except index <i> set to 1."""
    x = torch.zeros(1, n)
    x[0, ix] = 1.0
    return x


def disturb(u, i):
    u += int(np.random.randn() * 10 / (i / 50 + 10))
    return int(np.clip(u, 0, NU - 1))


def rendertrial(maxiter=100):
    x = env.reset()
    for i in range(maxiter):
        u = qvalue.policy(onehot(x))
        x, r = env.step(u)
        env.render()
        if r == 1:
            print("Reward!")
            break


signal.signal(
    signal.SIGTSTP, lambda x, y: rendertrial()
)  # Roll-out when CTRL-Z is pressed

# --- History of search
h_rwd = []  # Learning history (for plot).

# --- Training
for episode in range(1, NEPISODES):
    x = env.reset()
    rsum = 0.0

    for step in range(NSTEPS - 1):
        # Greedy policy ...
        u = qvalue.policy(onehot(x))
        u = disturb(u, episode)  # ... with noise
        x2, reward = env.step(u)

        # Compute reference Q-value at state x respecting HJB
        with torch.no_grad():
            Q2 = qvalue(onehot(x2))
            Qref = qvalue(onehot(x)).clone()
            Qref[0, u] = reward + DECAY_RATE * torch.max(Q2)

        # Update Q-table to better fit HJB
        qvalue.update(onehot(x), Qref)

        rsum += reward
        x = x2
        if reward == 1:
            break

    h_rwd.append(rsum)
    if not episode % 20:
        print(f"Episode #{episode} done with {sum(h_rwd[-20:])} sucess")

print(f"Total rate of success: {sum(h_rwd) / NEPISODES:.3f}")
rendertrial()
plt.plot(np.cumsum(h_rwd) / range(1, NEPISODES))
plt.show()
