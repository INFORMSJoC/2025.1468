"""Exact and approximate benchmarks for patrol-initiated activities."""

import math
import random
import time
from functools import partial

import numpy as np
from scipy.optimize import brentq

from Three_States import Three_State_Hypercube


_PIA_OUTER_TOLERANCE = 1e-6
_PIA_INNER_TOLERANCE = 1e-7


def Dec_To_Ternary(n, N):
    """
    Convert a decimal number n to 3-based string
    :param n: number to be converted
    :param N: Number os bits
    :return: 3-based n (N bits)
    """
    if n == 0:
        return '0' * N
    result = ""
    while n > 0:
        n, remainder = divmod(n, 3)
        result = str(remainder) + result
    # Pad with leading zeros to ensure N digits
    result = result.rjust(N, '0')
    return result


class Patrolling_Three_State():
    def __init__(self, data_dict=None):
        self.keys = ['N', 'K', 'Lambda_1', 'Lambda_2', 'Mu_1', 'Mu_2', 'frac_j_1', 'frac_j_2', 't_mat', 'pre_list', 'pol']
        self.rho_exact_CFS, self.rho_exact_PIA = None, None
        self.rho_exact, self.rho_approx = None, None
        self.prob_dict = None
        self.data_dict = dict.fromkeys(self.keys, None)
        if data_dict is not None:
            for k, v in data_dict.items():
                if k in self.keys:
                    self.data_dict[k] = v
        self.P_n = None # Probability distribution
        self.Q = None  # Q for approximation
        self.G = None # G[i][k] is the set of atoms where unit i is k-th preferred
        self.r = None

    def Update_Parameters(self, **kwargs):
        for k, v in kwargs.items():
            if k in self.keys:
                self.data_dict[k] = v
                if k == 'pre_list':  # reset G if pre_list changes
                    self.G = None

    def Random_Pref(self, seed=9001):
        random.seed(seed)
        N, K = self.data_dict['N'], self.data_dict['K']
        pre_list = np.array([random.sample(list(range(N)), N) for _ in range(K)])
        self.Update_Parameters(pre_list=pre_list)

    def Random_Fraction(self, seed=9001):
        """Sample CFS demand shares by region and patrol shares by unit."""
        np.random.seed(seed)
        K = self.data_dict['K']
        N = self.data_dict['N']
        frac_j_1 = np.random.random(size=K)
        frac_j_1 /= sum(frac_j_1)
        frac_j_2 = np.random.random(size=N)
        frac_j_2 /= sum(frac_j_2)
        self.Update_Parameters(frac_j_1=frac_j_1, frac_j_2=frac_j_2)

    def Random_Time_Mat(self, t_min=1, t_max=10, seed=9001):
        np.random.seed(seed)
        N, K = self.data_dict['N'], self.data_dict['K']
        t_mat = np.random.uniform(low=t_min, high=t_max, size=(K, N))
        self.Update_Parameters(t_mat=t_mat)

    def Myopic_Policy(self, source='t_mat'):
        # Sort each region's preferences by travel time.
        N, K = self.data_dict['N'], self.data_dict['K']
        if source == 't_mat':
            t_mat = self.data_dict['t_mat']
            pre_list = t_mat.argsort(axis=1)
            self.Update_Parameters(pre_list=pre_list)
        elif source == 'pre':
            pre_list = self.data_dict['pre_list']
        else:
            raise ValueError(f"Unknown preference source: {source!r}.")
        policy = np.zeros([3 ** N, K], dtype=int)
        for s in range(3 ** N):
            for j in range(K):
                pre = pre_list[j]
                for n in range(N):
                    if Dec_To_Ternary(s, N)[N-pre[n]-1] == '0':
                        policy[s, j] = pre[n]
                        break
        self.data_dict['pol'] = policy

    def Cal_Trans(self):
        keys = ['N', 'K', 'Lambda_1', 'Lambda_2', 'Mu_1', 'Mu_2',
                'frac_j_1', 'frac_j_2', 'pre_list', 'pol']
        N, K, Lambda_1, Lambda_2, Mu_1, Mu_2, frac_j_1, frac_j_2, pre_list, pol \
            = [self.data_dict.get(key) for key in keys]
        N_state = 3 ** N # Every unit has 3 states: free(0), CFS(1), PIA(2)
        A = np.zeros([N_state, N_state])
        # Calculate upward transition
        for s in range(N_state - 1):  # The last state has no free unit for a new arrival.
            pol_s = pol[s]
            free_units = [N - i - 1 for i, char in enumerate(Dec_To_Ternary(s, N)) if char == '0']
            # CFS calls:
            for j in range(K):
                dis = pol_s[j]
                if dis in free_units:
                    A[s, s + 3**dis] += Lambda_1 * frac_j_1[j]
            # PIA calls:
            for n in free_units:
                A[s, s + 2 * 3 ** n] += Lambda_2 * frac_j_2[n]


        # Calculate downward transition
        for s in range(1, N_state):  # The first state will not transition
            CFS_units = [N-i-1 for i, char in enumerate(Dec_To_Ternary(s, N)) if char == '1']
            PIS_units = [N-i-1 for i, char in enumerate(Dec_To_Ternary(s, N)) if char == '2']
            for n in CFS_units:
                A[s, s - 3**n] = Mu_1
            for n in PIS_units:
                A[s, s - 2 * 3**n] = Mu_2
        return A

    def Solve_Hypercube(self):
        keys = ['N', 'K', 'Lambda_1', 'Lambda_2', 'Mu_1', 'Mu_2',
                'frac_j_1', 'frac_j_2', 'pre_list', 'pol']
        N, K, Lambda_1, Lambda_2, Mu_1, Mu_2, frac_j_1, frac_j_2, pre_list, pol \
            = [self.data_dict.get(key) for key in keys]
        A = self.Cal_Trans()
        transition = A.T - np.diag(A.T.sum(axis=0))
        transition[-1] = np.ones(3 ** N)
        b = np.zeros(3 ** N)
        b[-1] = 1
        prob_dict = np.linalg.solve(transition, b)

        status_mat = [Dec_To_Ternary(i, N) for i in range(3 ** N)]
        CFS_units = [[N - i - 1 for i, char in enumerate(s) if char == '1'] for s in status_mat]
        PIA_units = [[N - i - 1 for i, char in enumerate(s) if char == '2'] for s in status_mat]
        self.rho_exact_CFS = [sum([prob_dict[j] for j in range(3 ** N) if i in CFS_units[j]]) for i in range(N)]
        self.rho_exact_PIA = [sum([prob_dict[j] for j in range(3 ** N) if i in PIA_units[j]]) for i in range(N)]
        self.rho_exact = np.array(self.rho_exact_CFS) + np.array(self.rho_exact_PIA)
        self.prob_dict = prob_dict
        return prob_dict

    def Cal_P_n(self):
        keys = ['N', 'K', 'Lambda_1', 'Lambda_2', 'Mu_1', 'Mu_2']
        N, K, Lambda_1, Lambda_2, Mu_1, Mu_2 = [self.data_dict.get(key) for key in keys]

        Lambda_vec = np.zeros(N+1)
        Mu_vec = np.zeros(N+1)
        for i in range(N+1):
            Lambda_vec[i] = Lambda_1 + Lambda_2 * (N-i)/N
            Mu_vec[i] = i * 1/((Lambda_1 / (Lambda_1+(N-i+1)*Lambda_2/N)) / Mu_1 +
                               (((N-i+1)*Lambda_2/N) / (Lambda_1+((N-i+1)*Lambda_2/N))) / Mu_2)

        P_n = np.zeros(N+1)
        P_n[0] = 1
        for i in range(1, N+1):
            P_n[i] = P_n[i-1] * Lambda_vec[i-1] / Mu_vec[i]
        P_n /= np.sum(P_n)
        self.P_n = P_n

    def Cal_Q(self):
        keys = ['N', 'K']
        N, K = [self.data_dict.get(key) for key in keys]

        if self.P_n is None:
            self.Cal_P_n()
        P_n = self.P_n
        if self.G is None:
            self.G = [[np.where(self.data_dict['pre_list'][:, i] == j)[0] for i in range(N)] for j in range(N)]
        Q = np.zeros(N)
        r = np.dot(P_n, np.arange(N + 1)) / N

        for j in range(N):
            Q[j] = sum([math.factorial(k) / math.factorial(k - j) * math.factorial(N - j) / math.factorial(N) * (
                    N - k) / (N - j) * P_n[k] for k in range(j, N)]) / (r ** (j) * (1 - r))
        self.Q = Q
        self.r = r
        return Q

    def Larson_Approx(self, epsilon=0.0001):
        keys = ['N', 'K', 'Lambda_1', 'Lambda_2', 'Mu_1', 'Mu_2',
                'frac_j_1', 'frac_j_2', 'pre_list', 'pol']
        N, K, Lambda_1, Lambda_2, Mu_1, Mu_2, frac_j_1, frac_j_2, pre_list, pol \
            = [self.data_dict.get(key) for key in keys]
        Q = self.Cal_Q()
        r = self.r

        rho_i = np.full(N, r)  # utilization of each unit i. Initialization
        rho_i_ = np.zeros(N)  # temporary utilizations to store new value at each step
        n = 0
        while True:
            n += 1
            for i in range(N):
                F_i = Lambda_2 * frac_j_2[i]  # Corresponds to Equation (7) in PIA paper
                for k in range(N):
                    for j in self.G[i][k]:
                        F_i += Lambda_1 * frac_j_1[j] * Q[k] * np.prod(
                            rho_i[pre_list[j, :k]])
                rho_i_[i] = (F_i + Lambda_2*frac_j_2[i]*(Mu_1/Mu_2-1)) / (F_i + Mu_1 + Lambda_2*frac_j_2[i]*(Mu_1/Mu_2-1))
            if abs(rho_i_ - rho_i).max() < epsilon:
                self.rho_approx = rho_i_
                return rho_i_
            else:
                rho_i = np.array(rho_i_)
                rho_i_ = np.zeros(N)

    def Get_MRT_Exact(self):
        """Return the mean response time for CFS calls that receive a dispatch."""
        N, frac_j_1, pol, t_mat = [self.data_dict[key] for key in ('N', 'frac_j_1', 'pol', 't_mat')]
        prob_dict = self.prob_dict
        response_time_sum = 0.0
        dispatch_probability = 0.0

        for s in np.flatnonzero(prob_dict):
            free_units = [N - i - 1 for i, char in enumerate(Dec_To_Ternary(s, N)) if char == '0']
            for j, dis in enumerate(pol[s]):
                if dis in free_units:
                    weight = prob_dict[s] * frac_j_1[j]
                    response_time_sum += weight * t_mat[j, dis]
                    dispatch_probability += weight
        if dispatch_probability <= 0:
            raise ValueError('The exact CFS MRT requires a positive dispatch probability.')
        return response_time_sum / dispatch_probability

    def Get_MRT_Approx(self):
        keys = ['N', 'K', 'Lambda_1', 'Lambda_2', 'Mu_1', 'Mu_2',
                'frac_j_1', 'frac_j_2', 'pre_list', 'pol', 't_mat']
        N, K, Lambda_1, Lambda_2, Mu_1, Mu_2, frac_j_1, frac_j_2, pre_list, pol, t_mat \
            = [self.data_dict.get(key) for key in keys]
        Q = self.Q
        rho = self.rho_approx

        q_nj = np.zeros([K, N])
        for j in range(K):
            pre_j = pre_list[j]
            for n in range(N):
                q_nj[j, pre_j[n]] = Q[n] * np.prod(rho[pre_j[:n]]) * (1 - rho[pre_j[n]])
            q_nj[j, :] /= q_nj[j, :].sum()
            q_nj[j, :] *= frac_j_1[j]
        MRT = np.sum(q_nj * t_mat)
        return MRT


class _PIACFSOneUpdate:
    """CFS one-update subroutine for a fleet with self-initiated patrol activity."""

    def __init__(self, subsystem, pia_rates):
        self.subsystem = subsystem
        data = subsystem.data_dict
        self.arrival_rate = data['Lambda']
        self.service_rate = data['Mu']
        self.fractions = data['frac_j']
        self.preferences = data['pre_list']
        self.ranked_times = np.take_along_axis(data['t_mat'], self.preferences, axis=1)
        self.pia_rates = pia_rates
        self.counts = np.arange(data['N'] + 1)

    def _count_probabilities(self, busy):
        """Fit the mean busy count with PIA arrivals proportional to the number idle."""
        idle = 1 - busy
        pia_rate_per_idle_unit = self.pia_rates @ idle / idle.sum()
        births = self.arrival_rate + (len(busy) - self.counts[:-1]) * pia_rate_per_idle_unit
        deaths = self.service_rate * self.counts[1:]
        log_weights = np.r_[0.0, np.cumsum(np.log(births / deaths))]
        carried_load = busy.sum()

        def distribution(log_multiplier):
            log_mass = log_weights + self.counts * log_multiplier
            mass = np.exp(log_mass - log_mass.max())
            return mass / mass.sum()

        # A common multiplier on the birth rates scales the mass at b by
        # multiplier**b. The resulting mean increases monotonically.
        root = brentq(lambda x: self.counts @ distribution(x) - carried_load,
                      -64, 64, xtol=1e-12)
        return distribution(root)

    def _prefix_and_idle(self, busy):
        ranked_busy = busy[self.preferences]
        prefix = np.ones_like(ranked_busy)
        prefix[:, 1:] = np.cumprod(ranked_busy[:, :-1], axis=1)
        return prefix, 1 - ranked_busy

    def _rank_coefficients(self, busy):
        prefix, idle = self._prefix_and_idle(busy)
        coefficients = np.ones_like(prefix)
        if len(busy) == 1:
            return coefficients

        probability = self._count_probabilities(busy)
        q = self.subsystem.Cal_Q(P_n=probability)
        raw = q * prefix * idle
        # First choice gets exactly its idle probability. Backups share the
        # probability that the first choice is busy and the fleet is not full.
        backup_mass = busy[self.preferences[:, 0]] - probability[-1]
        if np.any(backup_mass < -1e-12):
            raise ValueError("The fitted blocking probability exceeds a first-choice busy probability.")
        raw_backup_mass = raw[:, 1:].sum(axis=1)
        scale = np.divide(np.maximum(backup_mass, 0), raw_backup_mass,
                          out=np.zeros_like(backup_mass), where=raw_backup_mass > 0)
        coefficients[:, 1:] = q[1:] * scale[:, None]
        return coefficients

    def _update(self, own, alpha, busy, coefficients):
        prefix, _ = self._prefix_and_idle(busy)
        rates = self.arrival_rate * self.fractions[:, None] * coefficients * prefix
        by_unit = np.bincount(self.preferences.ravel(), weights=rates.ravel(), minlength=len(own))
        return (1 - (1 - own) * alpha) * by_unit / (self.service_rate + by_unit)

    def solve(self):
        alpha = self.subsystem.alpha
        own = np.full(len(alpha), 0.5)
        start = self.subsystem.rho_total_from_other
        if start is None:
            start = own + (1 - own) * alpha
        coefficients = self._rank_coefficients(start)
        for _ in range(500):
            busy = own + (1 - own) * alpha
            updated = self._update(own, alpha, busy, coefficients)
            difference = np.max(np.abs(updated - own))
            own = updated
            if difference < _PIA_INNER_TOLERANCE:
                break
        else:
            raise RuntimeError("PIA experiment: the CFS inner iteration did not converge.")

        busy = own + (1 - own) * alpha
        self.subsystem.rho_approx = self._update(own, alpha, busy, self._rank_coefficients(busy))

    def mrt(self, busy):
        """Conditional CFS response time with the same rank correction used for utilization."""
        prefix, idle = self._prefix_and_idle(busy)
        dispatch = self._rank_coefficients(busy) * prefix * idle
        conditional = dispatch / dispatch.sum(axis=1, keepdims=True)
        return self.fractions @ np.sum(conditional * self.ranked_times, axis=1)


def PIA_To_Three_State(pia):
    """Build two subsystems with K CFS regions and one dedicated PIA region per unit."""
    data = pia.data_dict
    units = data['N']
    # In the shared solver's rank sets, -1 matches no unit. Each PIA node
    # has just its own car at rank one. CFS uses the full preference list.
    pia_preferences = np.full((units, units), -1, dtype=int)
    pia_preferences[:, 0] = np.arange(units)
    system = Three_State_Hypercube({
        'N': units, 'N_1': 0, 'N_2': 0, 'K': data['K'],
        'Lambda_1': data['Lambda_1'], 'Mu_1': data['Mu_1'],
        'frac_j_1': data['frac_j_1'], 'pre_list_1': data['pre_list'], 't_mat_1': data['t_mat'],
        'Lambda_2': data['Lambda_2'], 'Mu_2': data['Mu_2'],
        'frac_j_2': data['frac_j_2'], 'pre_list_2': pia_preferences,
    })
    system.data_dict_2['K'] = units
    system.Creat_Two_Subsystems()
    return system


def _estimate_equal_service_pia(system):
    """Estimate total utilization and CFS MRT with the PIA-specific CFS correction."""
    cfs, patrol = system.sub1, system.sub2
    correction = _PIACFSOneUpdate(cfs, patrol.data_dict['Lambda'] * patrol.data_dict['frac_j'])
    solve_patrol = partial(patrol.Larson_Approx, once=True, normalize=False, epsilon=_PIA_INNER_TOLERANCE)
    start = time.perf_counter()
    system.Reset_Alpha()
    system.iterate_linear_alpha(correction.solve, solve_patrol, _PIA_OUTER_TOLERANCE,
                                check_both_alphas=True, max_iterations=150)
    elapsed = time.perf_counter() - start
    busy = cfs.rho_approx + patrol.rho_approx
    return busy, correction.mrt(busy), elapsed


def _estimate_general_service_pia(system):
    """Apply the PIA multi-update when rates differ or only one stream is active."""
    start = time.perf_counter()
    system.Reset_Alpha()
    system.Linear_Alpha_TestPIA()
    elapsed = time.perf_counter() - start
    busy = system.sub1.rho_approx + system.sub2.rho_approx
    system.sub1.rho_total_approx = busy
    mrt, _ = system.sub1.Get_MRT_Approx()
    return busy, mrt, elapsed


def PIA_Test(N, K, Lambda_1, Mu_1, Lambda_2, Mu_2, seed=9001, response_time_bounds=(1, 10)):
    """Compare exact, Larson-McKnew and three-state utilization and answered-CFS MRT."""
    pia = Patrolling_Three_State({'N': N, 'K': K})
    pia.Update_Parameters(Lambda_1=Lambda_1, Mu_1=Mu_1)
    pia.Update_Parameters(Lambda_2=Lambda_2, Mu_2=Mu_2)
    pia.Random_Fraction(seed=seed)
    pia.Random_Time_Mat(t_min=response_time_bounds[0], t_max=response_time_bounds[1], seed=seed)
    pia.Random_Pref(seed=seed)
    pia.Myopic_Policy()
    pia.Solve_Hypercube()
    mrt_exact = pia.Get_MRT_Exact()

    # The fitted busy-count model uses a common service rate and two active streams.
    use_refinement = Mu_1 == Mu_2 and Lambda_1 > 0 and Lambda_2 > 0
    start = time.perf_counter()
    if use_refinement:
        pia.Larson_Approx(epsilon=_PIA_OUTER_TOLERANCE)
    else:
        pia.Larson_Approx()
    mrt_larson = pia.Get_MRT_Approx()
    larson_time = time.perf_counter() - start

    system = PIA_To_Three_State(pia)
    if use_refinement:
        busy, mrt, solve_time = _estimate_equal_service_pia(system)
    else:
        busy, mrt, solve_time = _estimate_general_service_pia(system)
    return pia.rho_exact, pia.rho_approx, busy, mrt_exact, mrt_larson, mrt, larson_time, solve_time


def Get_Patrol_Lambda(Lambda_1, A, B, beta):
    return A + B * (1 - math.exp(-beta * Lambda_1))
