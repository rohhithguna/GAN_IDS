import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

DATA_DIR = "data/processed"
ART_DIR = "artifacts"
os.makedirs(ART_DIR, exist_ok=True)


class Generator(nn.Module):

  def __init__(self, z_dim: int, feat_dim: int):
    super().__init__()
    self.net = nn.Sequential(
        nn.Linear(z_dim, 128),
        nn.LeakyReLU(0.2),
        nn.Linear(128, 256),
        nn.LeakyReLU(0.2),
        nn.Linear(256, feat_dim),
    )

  def forward(self, z):
    return self.net(z)


class Critic(nn.Module):

  def __init__(self, feat_dim: int):
    super().__init__()
    self.net = nn.Sequential(
        nn.Linear(feat_dim, 256),
        nn.LeakyReLU(0.2),
        nn.Linear(256, 128),
        nn.LeakyReLU(0.2),
        nn.Linear(128, 1),
    )

  def forward(self, x):
    return self.net(x)


def gradient_penalty(critic, real, fake, device):
  alpha = torch.rand(real.size(0), 1, device=device)
  interp = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
  scores = critic(interp)
  grads = torch.autograd.grad(
      outputs=scores,
      inputs=interp,
      grad_outputs=torch.ones_like(scores),
      create_graph=True,
      retain_graph=True,
  )[0]
  return ((grads.norm(2, dim=1) - 1) ** 2).mean()


def train(epochs=60, batch_size=256, z_dim=64, n_critic=5, gp_lambda=10.0):
  device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
  X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
  y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))

  X_atk = X_train[y_train == 1]
  feat_dim = X_atk.shape[1]
  loader = DataLoader(
      TensorDataset(torch.from_numpy(X_atk)),
      batch_size=batch_size,
      shuffle=True,
      drop_last=True,
  )

  G = Generator(z_dim, feat_dim).to(device)
  C = Critic(feat_dim).to(device)
  opt_G = torch.optim.Adam(G.parameters(), lr=1e-4, betas=(0.0, 0.9))
  opt_C = torch.optim.Adam(C.parameters(), lr=1e-4, betas=(0.0, 0.9))

  for ep in range(1, epochs + 1):
    for (real,) in loader:
      real = real.to(device)
      for _ in range(n_critic):
        z = torch.randn(real.size(0), z_dim, device=device)
        fake = G(z).detach()
        gp = gradient_penalty(C, real, fake, device)
        loss_C = C(fake).mean() - C(real).mean() + gp_lambda * gp
        opt_C.zero_grad()
        loss_C.backward()
        opt_C.step()

      z = torch.randn(real.size(0), z_dim, device=device)
      loss_G = -C(G(z)).mean()
      opt_G.zero_grad()
      loss_G.backward()
      opt_G.step()

    if ep % 5 == 0 or ep == 1:
      print(
          f"Epoch {ep:02d}/{epochs} | C_loss: {loss_C.item():.4f} | G_loss:"
          f" {loss_G.item():.4f}"
      )

  torch.save(G.state_dict(), os.path.join(ART_DIR, "wgan_gp_gen.pt"))
  with torch.no_grad():
    z = torch.randn(len(X_atk), z_dim, device=device)
    synth = G(z).cpu().numpy()
  np.save(os.path.join(DATA_DIR, "synthetic_attacks.npy"), synth)
  print(f"Saved {synth.shape} synthetic attacks.")


if __name__ == "__main__":
  train()
