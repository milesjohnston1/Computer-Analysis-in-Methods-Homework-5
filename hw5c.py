# region imports
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
# endregion

# region functions
def ode_system(t, X, *params):
    '''
    State variables:
    X[0] = x
    X[1] = xdot
    X[2] = p1
    X[3] = p2

    Parameters:
    A, Cd, ps, pa, V, beta, rho, Kvalve, m, y
    '''
    # unpack parameters
    A, Cd, ps, pa, V, beta, rho, Kvalve, m, y = params

    # unpack state variables
    x = X[0]
    xdot = X[1]
    p1 = X[2]
    p2 = X[3]

    # differential equations
    xddot = (p1 - p2) * A / m
    p1dot = ((y * Kvalve * (ps - p1) - rho * A * xdot) * beta) / (V * rho)
    p2dot = (-(y * Kvalve * (p2 - pa) - rho * A * xdot) * beta) / (rho * V)

    # return derivatives
    return [xdot, xddot, p1dot, p2dot]


def main():
    # time span
    t = np.linspace(0, 0.02, 200)

    # constants
    # myargs = (A, Cd, ps, pa, V, beta, rho, Kvalve, m, y)
    myargs = (4.909E-4, 0.6, 1.4E7, 1.0E5, 1.473E-4, 2.0E9, 850.0, 2.0E-5, 30, 0.002)

    # initial conditions: x=0, xdot=0, p1=pa, p2=pa
    pa = myargs[3]
    ic = [0, 0, pa, pa]

    # solve system
    sln = solve_ivp(
        ode_system,
        (t[0], t[-1]),
        ic,
        t_eval=t,
        args=myargs
    )

    # unpack results
    xvals = sln.y[0]
    xdot = sln.y[1]
    p1 = sln.y[2]
    p2 = sln.y[3]

    # plot 1: xdot vs time
    plt.figure()
    plt.plot(t, xdot, 'b-', linewidth=2)
    plt.title('Piston Velocity vs Time')
    plt.xlabel('Time (s)')
    plt.ylabel(r'$\dot{x}$ (m/s)')
    plt.grid(True)
    plt.show()

    # plot 2: p1 and p2 vs time
    plt.figure()
    plt.plot(t, p1, 'b-', linewidth=2, label=r'$p_1$')
    plt.plot(t, p2, 'r-', linewidth=2, label=r'$p_2$')
    plt.title('Pressures $p_1$ and $p_2$ vs Time')
    plt.xlabel('Time (s)')
    plt.ylabel('Pressure (Pa)')
    plt.legend()
    plt.grid(True)
    plt.show()
# endregion

# region function calls
if __name__ == "__main__":
    main()
# endregion