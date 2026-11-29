"""
Deep actor-critic network,
From "Continuous control with deep reinforcement learning",
by Lillicrap et al, arXiv:1509.02971
(PyTorch implementation, MeshCat display through pendulum.py)
"""

import copy
import random
import signal
import time
from collections import deque

import matplotlib.pyplot as plt
import numpy as np
import torch
from pendulum import Pendulum

# --- Random seed
RANDOM_SEED = int((time.time() % 10) * 1000)
print(f"Seed = {RANDOM_SEED}")
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# --- Hyper paramaters
NEPISODES = 100  # Max training steps
NSTEPS = 100  # Max episode length
QVALUE_LEARNING_RATE = 0.001  # Base learning rate for the Q-value Network
POLICY_LEARNING_RATE = 0.0001  # Base learning rate for the policy network
DECAY_RATE = 0.99  # Discount factor
UPDATE_RATE = 0.01  # Homotopy rate to update the networks
REPLAY_SIZE = 10000  # Size of replay buffer
BATCH_SIZE = 64  # Number of points to be fed in stochastic gradient
NH1 = NH2 = 250  # Hidden layer size

# --- Environment
env = Pendulum(1)  # Continuous pendulum
env.withSinCos = True  # State is dim-3: (cosq,sinq,qdot) ...
NX = env.nobs  # ... training converges with q,qdot with 2x more neurones.
NU = env.nu  # Control is dim-1: joint torque


# --- Initializers (same as the original tflearn ones)
def n_init(layer):
    """Truncated normal (std 0.02) on weights, zero bias."""
    torch.nn.init.trunc_normal_(layer.weight, std=0.02, a=-0.04, b=0.04)
    torch.nn.init.zeros_(layer.bias)
    return layer


def u_init(layer):
    """Uniform in [-3e-3, 3e-3] on weights, zero bias."""
    torch.nn.init.uniform_(layer.weight, -0.003, 0.003)
    torch.nn.init.zeros_(layer.bias)
    return layer


# --- Q-value and policy networks
class QValueNetwork(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.netx1 = n_init(torch.nn.Linear(NX, NH1))
        self.netx2 = n_init(torch.nn.Linear(NH1, NH2))
        self.netu1 = n_init(torch.nn.Linear(NU, NH1))
        self.netu2 = n_init(torch.nn.Linear(NH1, NH2))
        self.out = u_init(torch.nn.Linear(NH2, 1))

    def forward(self, x, u):
        """Q(x,u)"""
        hx = self.netx2(torch.relu(self.netx1(x)))
        hu = self.netu2(self.netu1(u))
        return self.out(torch.relu(hx + hu))


class PolicyNetwork(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            n_init(torch.nn.Linear(NX, NH1)),
            torch.nn.ReLU(),
            n_init(torch.nn.Linear(NH1, NH2)),
            torch.nn.ReLU(),
            u_init(torch.nn.Linear(NH2, NU)),
            torch.nn.Tanh(),
        )

    def forward(self, x):
        """Pi(x)"""
        return self.net(x) * env.umax


@torch.no_grad()
def updateTarget(target, nominal, tau=UPDATE_RATE):
    """Update target networks by homotopy: target <- tau*nominal + (1-tau)*target."""
    for t, n in zip(target.parameters(), nominal.parameters()):
        t.mul_(1 - tau).add_(tau * n)


# --- Replay memory
class ReplayItem:
    def __init__(self, x, u, r, d, x2):
        self.x = x
        self.u = u
        self.reward = r
        self.done = d
        self.x2 = x2


replayDeque = deque()

# --- Networks initialization
policy = PolicyNetwork()
policyTarget = copy.deepcopy(policy)
qvalue = QValueNetwork()
qvalueTarget = copy.deepcopy(qvalue)

policyOptim = torch.optim.Adam(policy.parameters(), lr=POLICY_LEARNING_RATE)
qvalueOptim = torch.optim.Adam(qvalue.parameters(), lr=QVALUE_LEARNING_RATE)

# Uncomment to save or restore networks
# torch.save({"policy": policy.state_dict(), "qvalue": qvalue.state_dict()},
#            "netvalues/actorcritic.full.pt")
# ckpt = torch.load("netvalues/actorcritic.pre.pt")
# policy.load_state_dict(ckpt["policy"]); qvalue.load_state_dict(ckpt["qvalue"])


def tensor(a):
    return torch.as_tensor(np.asarray(a), dtype=torch.float32)


def act(x):
    """Evaluate the policy on a single observation x (1-D numpy array)."""
    with torch.no_grad():
        return policy(tensor(x).unsqueeze(0))[0].numpy().astype(float)


def rendertrial(maxiter=NSTEPS, verbose=True):
    x = env.reset()
    rsum = 0.0
    for i in range(maxiter):
        u = act(x)
        x, reward = env.step(u)
        env.render()
        time.sleep(1e-2)
        rsum += reward
    if verbose:
        print("Lasted ", i, " timestep -- total reward:", rsum)


signal.signal(
    signal.SIGTSTP, lambda x, y: rendertrial()
)  # Roll-out when CTRL-Z is pressed

# History of search
h_rwd = []
h_qva = []
h_ste = []
x_batch = u_batch = None

# --- Training
for episode in range(1, NEPISODES):
    x = env.reset()
    rsum = 0.0

    for step in range(NSTEPS):
        # Greedy policy ...
        u = act(x)
        u += 1.0 / (1.0 + episode + step)  # ... with noise
        x2, r = env.step(u)
        done = False  # pendulum scenario is endless.

        # Feed replay memory ...
        replayDeque.append(ReplayItem(x, u, r, done, x2))
        if len(replayDeque) > REPLAY_SIZE:
            replayDeque.popleft()  # ... with FIFO forgetting.

        rsum += r
        if done or np.linalg.norm(x - x2) < 1e-3:
            break  # Break when pendulum is still.
        x = x2

        # Start optimizing networks when memory size > batch size.
        if len(replayDeque) > BATCH_SIZE:
            batch = random.sample(
                replayDeque, BATCH_SIZE
            )  # Random batch from replay memory.
            x_batch = tensor(np.vstack([b.x for b in batch]))
            u_batch = tensor(np.vstack([b.u for b in batch]))
            r_batch = tensor(np.vstack([b.reward for b in batch]))
            d_batch = tensor(np.vstack([b.done for b in batch]))
            x2_batch = tensor(np.vstack([b.x2 for b in batch]))

            # Compute Q(x,u) from target network
            with torch.no_grad():
                u2_batch = policyTarget(x2_batch)
                q2_batch = qvalueTarget(x2_batch, u2_batch)
                qref_batch = r_batch + (1 - d_batch) * (DECAY_RATE * q2_batch)

            # Update qvalue to solve HJB constraint: q = r + q'
            qloss = torch.mean(torch.square(qref_batch - qvalue(x_batch, u_batch)))
            qvalueOptim.zero_grad()
            qloss.backward()
            qvalueOptim.step()

            # Policy gradient: maximize Q(x, Pi(x)), i.e. follow dQ/du * dPi/dtheta
            # (only the policy parameters are updated here).
            ploss = -torch.mean(qvalue(x_batch, policy(x_batch)))
            policyOptim.zero_grad()
            ploss.backward()
            policyOptim.step()

            # Update target networks by homotopy.
            updateTarget(policyTarget, policy)
            updateTarget(qvalueTarget, qvalue)

    # \\\END_FOR step in range(NSTEPS)

    # Display and logging (not mandatory).
    if x_batch is not None:
        with torch.no_grad():
            maxq = float(torch.max(qvalue(x_batch, u_batch)))
    else:
        maxq = 0.0
    print(
        f"Ep#{episode:3d}: lasted {step:d} steps, "
        f"reward={rsum:3.0f}, max qvalue={maxq:2.3f}"
    )
    h_rwd.append(rsum)
    h_qva.append(maxq)
    h_ste.append(step)
    if not (episode + 1) % 20:
        rendertrial(100)

# \\\END_FOR episode in range(NEPISODES)

print(f"Average reward during trials: {sum(h_rwd) / NEPISODES:.3f}")
rendertrial()
plt.plot(np.cumsum(h_rwd) / range(1, NEPISODES))
plt.show()
