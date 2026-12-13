import numpy as np
c = np.array([[0,0],[1,0],[0,1],[-1,0],[0,-1],[1,1],[-1,1],[-1,-1],[1,-1]]) # c[i] = the discrete velocity model for D2Q9
w = np.array([4/9,1/9,1/9,1/9,1/9,1/36,1/36,1/36,1/36]) # w[i]= the weight of the discrete velocities for D2Q9
assert np.isclose(w.sum(),1.0),"Check 1 failed:weights do not sum to 1"  #  the sum of the weights should be 1
drift_x = (w*c[:,0]).sum() #the drift velocity in x direction
assert np.isclose(drift_x,0.0),"Check 2 failed: drift velocity in x direction is not equal to 0"
drift_y = (w*c[:,1]).sum()#drift velocity in y direction
assert np.isclose(drift_y,0.0),"Check 2 failed: drift velocity in y direction is not equal to 0"
spread_x = (c[:,0]**2*w).sum()
assert np.isclose(spread_x,1/3),"Check 3 failed: spread in x direction is not equal to 1/3 "
cross_xy = (w*c[:,0]*c[:,1]).sum()
assert np.isclose(cross_xy,0.0),"Check 4 failed: The cross term of x and y step is not equal to 0 "
print("All checks passed")
def equilibrium(rho,u):#rho is the density u is the velocity array
     cu=c[:,0]*u[0]+c[:,1]*u[1]
     uu=u[0]**2+u[1]**2
     feq=w*rho*(1+3*(cu)+4.5*(cu)**2-1.5*uu)
     return feq
test_cases = [
    (1.0, np.array([0.1, 0.0])),
    (1.2, np.array([0.05,-0.02])),
    (0.8,np.array([0.0, 0.0]))
]
for rho, u in test_cases:
    feq=equilibrium(rho,u)
    #print(feq) This line is required for verification 
    assert np.isclose(feq.sum(),rho),"Check 1 failed: The sum of the distribution function is not equal to denisty"
    velocity_x=(feq*c[:,0]).sum()/rho
    assert np.isclose(velocity_x,u[0]),"Check 2 failed: The velocity in x direction is not equal to u[0]"
    velocity_y=(feq*c[:,1]).sum()/rho
    assert np.isclose(velocity_y,u[1]),"Check 3 failed: The velocity in y direction is not equal to u[1]"
print("Equilibrium tests passes")

def stream(f):
    for i in range(9):
        f[i]=np.roll(
            f[i], 
            shift=(c[i,0],c[i,1]), 
            axis=(0,1)
        )
    return f

nx, ny = 5, 5
f = np.zeros((9, nx, ny))   # empty grid: 9 sheets of 5x5 zeros
f[:, 2, 2] = 1.0            # one packet in every direction at the centre

mass_before= f.sum()
f= stream(f)
assert np.isclose(f.sum(),mass_before),"Streaming test 1 failed: mass changed"

for i in range(9):
    x = 2 + c[i, 0]
    y = 2 + c[i, 1]
    assert np.isclose(f[i, x, y], 1.0), "Streaming test 2 failed: direction {i} not where expected"

for _ in range(4):
    f = stream(f)
assert np.allclose(f[:, 2, 2], 1.0), "Streaming test 3 failed: packets did not return to the centre"

print("Streaming tests passed")

def collide_cell(f,tau):
    rho = f.sum()
    ux = (f * c[:,0]).sum()/rho
    uy = (f * c[:,1]).sum()/rho
    u = np.array([ux , uy])
    feq = equilibrium(rho,u)
    f_new = f - (f- feq)/tau
    return f_new

# for collision tests
f_cell = w.copy() # still air density 1 and no velocity
f_cell[1] += 0.05

f_new = collide_cell(f_cell,2.0)

assert np.isclose(f_new.sum(),f_cell.sum()),"Collision test 1 failed mass is not conserved"

mom_x_before = (f_cell * c[:, 0]).sum()
mom_x_after = (f_new * c[:, 0]).sum()
assert np.isclose(mom_x_before, mom_x_after),"Collsion test 2 failed x moment is not conserved"

mom_y_before = (f_cell * c[:, 1]).sum()
mom_y_after = (f_new * c[:, 1]).sum()
assert np.isclose(mom_y_before, mom_y_after),"Collsion test 2 failed y moment is not conserved"

f_one = collide_cell(f_cell, 1.0)
rho = f_cell.sum()
u = np.array([mom_x_before / rho, mom_y_before / rho])
assert np.allclose(f_one, equilibrium(rho, u)), "Collision test 3 failed: tau=1 did not reach equilibrium"
print("Collision tests passed")

def collide_grid(f, tau):
    nx, ny = f.shape[1], f.shape[2]
    for x in range(nx):
        for y in range(ny):
            f[:, x, y] = collide_cell(f[:, x, y], tau)
    return f

nx, ny = 10, 10
u0 = np.array([0.1, 0.0])
tau = 1.0

f = np.zeros((9, nx, ny))
for x in range(nx):
    for y in range(ny):
        f[:, x, y] = equilibrium(1.0, u0)

mass_start = f.sum()                      

for step in range(100):
    f = stream(f)                         
    f = collide_grid(f, tau)              

assert np.isclose(f.sum(), mass_start), "Breeze test 1 failed: mass changed"

for x in range(nx):
    for y in range(ny):
        cell = f[:, x, y]
        rho = cell.sum()
        ux = (cell * c[:, 0]).sum() / rho
        uy = (cell * c[:, 1]).sum() / rho
        assert np.isclose(rho, 1.0), f"Breeze test 2 failed: density at ({x},{y})"
        assert np.isclose(ux, 0.1), f"Breeze test 2 failed: ux at ({x},{y})"
        assert np.isclose(uy, 0.0), f"Breeze test 2 failed: uy at ({x},{y})"

print("Breeze tests passed")

nx, ny = 16, 32
U0 = 0.01
tau = 1.0
k = 2 * np.pi / ny              # wavenumber: one wave over the tunnel height
nu = (tau - 0.5) / 3 

f = np.zeros((9, nx, ny))
for x in range(nx):
    for y in range(ny):
        u = np.array([U0 * np.sin(k * y), 0.0])
        f[:, x, y] = equilibrium(1.0, u)

steps = 100
for step in range(steps):
    f = stream(f)
    f = collide_grid(f, tau)

cell = f[:, 0, 8]
rho = cell.sum()
U_measured = (cell * c[:, 0]).sum() / rho
U_theory = U0 * np.exp(-nu * k**2 * steps)

print("measured:", U_measured, " theory:", U_theory)
assert abs(U_measured - U_theory) / U_theory < 0.02, "Shear wave test failed: decay does not match theory"
print("Shear wave test passed")

#Wall
opp = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])

def bounce_back(f, solid):
    f[:, solid] = f[opp][:, solid]
    return f

nx, ny = 5, 7
solid = np.zeros((nx, ny), dtype=bool)
solid[:, 0] = True
solid[:, ny - 1] = True

assert np.allclose(c[opp], -c), "Wall test 1 failed: opp array is wrong"

f = np.zeros((9, nx, ny))
f[2, 2, 5] = 1.0
for step in range(2):
    f = stream(f)
    f = bounce_back(f, solid)
assert np.isclose(f[4, 2, 5], 1.0), "Wall test 2 failed: north packet did not come back south"

f = np.zeros((9, nx, ny))
f[5, 2, 5] = 1.0                  # one packet heading north-east, at (2, 5)
for step in range(2):
    f = stream(f)
    f = bounce_back(f, solid)
assert np.isclose(f[7, 2, 5], 1.0), "Wall test 3 failed: north-east packet did not come back south-west"

assert np.isclose(f.sum(), 1.0), "Wall test 4 failed: mass changed"

print("Wall tests passed")

def collide_grid(f, tau, solid=None):
    nx, ny = f.shape[1], f.shape[2]
    for x in range(nx):
        for y in range(ny):
            if solid is not None and solid[x, y]:
                continue                       # wall cell: skip it
            f[:, x, y] = collide_cell(f[:, x, y], tau)
    return f