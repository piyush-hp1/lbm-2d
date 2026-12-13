import numpy as np
import matplotlib
matplotlib.use("Agg")                 
import matplotlib.pyplot as plt
from lbm import c, equilibrium, stream, collide_grid

nx, ny = 16, 32
U0 = 0.01
tau = 1.0
k = 2 * np.pi / ny
nu = (tau - 0.5) / 3

f = np.zeros((9, nx, ny))
for x in range(nx):
    for y in range(ny):
        u = np.array([U0 * np.sin(k * y), 0.0])
        f[:, x, y] = equilibrium(1.0, u)

steps = 200
U_measured = []                        
for step in range(steps):
    f = stream(f)
    f = collide_grid(f, tau)
    cell = f[:, 0, 8]
    U_measured.append((cell * c[:, 0]).sum() / cell.sum())   

t = np.arange(1, steps + 1)            
U_theory = U0 * np.exp(-nu * k**2 * t)


plt.plot(t, U_measured, "o", markersize=3, label="LBM solver")
plt.plot(t, U_theory, "-", label="Theory: U0 exp(-nu k^2 t)")
plt.xlabel("Time step")
plt.ylabel("Speed in fastest lane")
plt.title(f"Shear wave decay, tau = {tau}")
plt.legend()
plt.savefig("shear_wave_decay.png", dpi=150)
print("Saved shear_wave_decay.png")