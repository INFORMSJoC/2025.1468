"""Erlang loss probabilities and blocking approximations for the three-state system."""

import numpy as np
from scipy import integrate


def ErlangLoss(Lambda, Mu, N=None):
    """Return the busy-count distribution for scalar or state-dependent rates."""
    if N == 0:
        return [1]
    if N is not None:
        Lambda = np.ones(N)*Lambda
        Mu = Mu*(np.arange(N)+1)
    else:
        N = len(Lambda)
    LoM = [1] + [l/m for l,m in zip(Lambda, Mu)]
    Prod = [np.prod(LoM[0:i]) for i in range(1,N+2)]
    P_n = Prod/sum(Prod)
    return P_n

def Hayward_Approx_P_b(n, r):
    """Evaluate the Hayward loss formula for a possibly noninteger capacity."""
    B = 1 / (r**(-n) * np.exp(r) * integrate.quad(lambda x: np.exp(-x) * x**n, r, np.inf)[0])
    return B

def peakedness_z(N, a, b):
    """Return the peakedness of the overflow stream."""
    return 1 - b + a/(N - a + b + 1)

def P_b1(Lambda_1, Lambda_2, Mu_1, Mu_2, N_1, N_2, N):
    """Approximate blocking when dedicated units are dispatched first."""
    N_c = N - N_1 - N_2
    a_1, a_2 = Lambda_1/Mu_1, Lambda_2/Mu_2 # offered load
    P_b1_prim_1, P_b1_prim_2 = ErlangLoss(Lambda_1, Mu_1, N=N_1)[-1], ErlangLoss(Lambda_2, Mu_2, N=N_2)[-1]
    b_1, b_2 = a_1*P_b1_prim_1, a_2*P_b1_prim_2
    v_1, v_2 = b_1 * peakedness_z(N_1, a_1, b_1), b_2 * peakedness_z(N_2, a_2, b_2)
    z = (v_1 + v_2)/(b_1 + b_2)
    shared_blocking = Hayward_Approx_P_b(N_c/z, (b_1 + b_2)/z)
    return P_b1_prim_1 * shared_blocking, P_b1_prim_2 * shared_blocking

def P_b2(Lambda_1, Lambda_2, Mu_1, Mu_2, N_1, N_2, N):
    """Approximate blocking when cross-trained units are dispatched first."""
    N_c = N - N_1 - N_2
    a_1, a_2 = Lambda_1/Mu_1, Lambda_2/Mu_2 # offered load
    if N_c > 0:
        P_b2_prim = ErlangLoss(Lambda_1+Lambda_2, (Lambda_1+Lambda_2)/(Lambda_1/Mu_1+Lambda_2/Mu_2), N_c)[-1] # blocking probability
        b_1, b_2 = a_1*P_b2_prim, a_2*P_b2_prim
        z = peakedness_z(N_c, a_1+a_2, b_1+b_2)
    else:
        b_1, b_2 = a_1, a_2
        z = 1

    P_b2_1 = b_1/a_1 * Hayward_Approx_P_b(N_1/z, b_1/z)
    P_b2_2 = b_2/a_2 * Hayward_Approx_P_b(N_2/z, b_2/z)
    return P_b2_1, P_b2_2
