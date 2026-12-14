"""Four-state hypercube, linear-alpha approximation, and simulation."""

import math
import random
import time

import numpy as np
from scipy.special import comb

from block_prob import ErlangLoss, Hayward_Approx_P_b, peakedness_z


def P_b1(Lambda_1, Lambda_2, Lambda_3, Mu_1, Mu_2, Mu_3, N_1, N_2, N_3, N):
    """Approximate blocking when dedicated units are dispatched first."""
    N_c = N - N_1 - N_2 - N_3
    a_1, a_2, a_3 = Lambda_1 / Mu_1, Lambda_2 / Mu_2, Lambda_3 / Mu_3  # offered load
    P_b1_prim_1, P_b1_prim_2, P_b1_prim_3 = ErlangLoss(Lambda_1, Mu_1, N=N_1)[-1], ErlangLoss(Lambda_2, Mu_2, N=N_2)[-1], ErlangLoss(Lambda_3, Mu_3, N=N_3)[-1]
    b_1, b_2, b_3 = a_1 * P_b1_prim_1, a_2 * P_b1_prim_2, a_3 * P_b1_prim_3
    v_1, v_2, v_3 = b_1 * peakedness_z(N_1, a_1, b_1), b_2 * peakedness_z(N_2, a_2, b_2), b_3 * peakedness_z(N_3, a_3, b_3)
    z = (v_1 + v_2 + v_3) / (b_1 + b_2 + b_3)
    shared_blocking = Hayward_Approx_P_b(N_c / z, (b_1 + b_2 + b_3) / z)
    return P_b1_prim_1 * shared_blocking, P_b1_prim_2 * shared_blocking, P_b1_prim_3 * shared_blocking

def P_b2(Lambda_1, Lambda_2, Lambda_3, Mu_1, Mu_2, Mu_3, N_1, N_2, N_3, N):
    """Approximate blocking when cross-trained units are dispatched first."""
    N_c = N - N_1 - N_2 - N_3
    a_1, a_2, a_3 = Lambda_1 / Mu_1, Lambda_2 / Mu_2, Lambda_3 / Mu_3  # offered load
    if N_c > 0:
        total_arrivals = Lambda_1 + Lambda_2 + Lambda_3
        offered_load = a_1 + a_2 + a_3
        shared_blocking = ErlangLoss(total_arrivals, total_arrivals / offered_load, N_c)[-1]
        b_1, b_2, b_3 = a_1 * shared_blocking, a_2 * shared_blocking, a_3 * shared_blocking
        z = peakedness_z(N_c, offered_load, b_1 + b_2 + b_3)
    else:
        b_1, b_2, b_3 = a_1, a_2, a_3
        z = 1

    P_b2_1 = b_1 / a_1 * Hayward_Approx_P_b(N_1 / z, b_1 / z)
    P_b2_2 = b_2 / a_2 * Hayward_Approx_P_b(N_2 / z, b_2 / z)
    P_b2_3 = b_3 / a_3 * Hayward_Approx_P_b(N_3 / z, b_3 / z)
    return P_b2_1, P_b2_2, P_b2_3



def Get_Effective_Lambda(L, Mu, N):
    """Invert the Erlang loss model to match the carried load L."""
    rho_ = 0
    rho = 1  # this is just an initialization that will be replaced by rho_ in the iteration
    step = 0
    while np.abs(rho - rho_) > 0.001:
        rho = rho_
        l = rho * Mu
        B = ErlangLoss(l, Mu, N)[-1]  # the loss probability for the loss system
        rho_ = rho - (rho * (1 - B) - L) / (1 - B - (N - rho + rho * B) * B)
        step += 1
        if step > 100:
            break
    Lambda_eff = rho * Mu
    return Lambda_eff

class Two_State_Hypercube():
    def __init__(self, data_dict=None):
        self.keys = ['N', 'K', 'Lambda', 'Mu', 'Mu_vec', 'Mu_mat', 'frac_j', 't_mat', 'pre_list', 'pol']
        self.rho_hyper, self.rho_approx, self.rho_simu = None, None, None
        self.prob_dist = None
        self.data_dict = dict.fromkeys(self.keys, None)
        if data_dict is not None:
            for k, v in data_dict.items():
                if k in self.keys:
                    self.data_dict[k] = v
        self.G = None  # G for approximation
        self.Q = None  # Q for approximation
        self.r = None  # r for approximation
        self.P_b = None  # Blocking probability used for normalization.
        self.q_nj = None  # Dispatch probability by region and unit.
        self.time_approx = None
        self.P_n = None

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
        """Sample regional demand shares that sum to one."""
        np.random.seed(seed)
        K = self.data_dict['K']
        frac_j = np.random.random(size=K)
        frac_j /= sum(frac_j)
        self.data_dict['frac_j'] = frac_j
        return frac_j

    def Random_Mu(self, average_mu, radius=0.2, seed=9001):
        """Generate unit-specific service rates with mean average_mu.

        The Mu vector is stored in Mu_vec
        """
        np.random.seed(seed)
        N = self.data_dict['N']
        Mu_vec = (np.random.rand(N) - 0.5) * radius + 1
        Mu_vec = Mu_vec / np.sum(Mu_vec) * (average_mu * N)
        self.Update_Parameters(Mu_vec=Mu_vec, Mu=average_mu)

    def Random_Mu_nj(self, average_mu, radius=0.2, seed=9001):
        """Generate region-by-unit service rates in Mu_mat with mean average_mu."""
        np.random.seed(seed)
        N = self.data_dict['N']
        K = self.data_dict['K']
        Mu_mat = (np.random.rand(K, N) - 0.5) * radius + 1
        Mu_mat = Mu_mat / np.sum(Mu_mat) * (average_mu * N * K)
        self.Update_Parameters(Mu_mat=Mu_mat, Mu=average_mu)

    def Random_Time_Mat(self, t_min=1, t_max=10, seed=9001):
        np.random.seed(seed)
        N, K = self.data_dict['N'], self.data_dict['K']
        t_mat = np.random.uniform(low=t_min, high=t_max, size=(K, N))
        self.Update_Parameters(t_mat=t_mat)
        return t_mat

    def Myopic_Policy(self, source='t_mat'):
        # Sort each region's preferences by travel time.
        if source == 't_mat':
            t_mat = self.data_dict['t_mat']
            pre_list = t_mat.argsort(axis=1)
            self.Update_Parameters(pre_list=pre_list)
        elif source == 'pre':
            pre_list = self.data_dict['pre_list']
        else:
            pre_list = -1
        return pre_list

    # For Approximation
    def Cal_P_n(self, Lambda_in=None):
        keys = ['N', 'Lambda', 'Mu']
        N, Lambda, Mu = [self.data_dict.get(key) for key in keys]
        if Lambda_in is not None:
            Lambda = Lambda_in
        P_n = ErlangLoss(Lambda, Mu, N)
        if Lambda_in is not None:
            self.P_n = P_n
        return P_n

    def Cal_Q(self, P_n=None, r=None):
        """
        Calculate modification factor Q[1,...,k,...]
        :param P_n: Probability distribution
        :param r: average utilization
        :return: Q
        """
        keys = ['N', 'Lambda', 'Mu']
        N, Lambda, Mu = [self.data_dict.get(key) for key in keys]
        if self.G is None:
            self.G = [[np.where(self.data_dict['pre_list'][:, i] == j)[0] for i in range(N)] for j in range(N)]
        Q = np.zeros(N)
        if P_n is None:
            P_n = self.Cal_P_n()
        N = len(P_n) - 1
        if r is None:
            r = np.dot(P_n, np.arange(N + 1)) / N
        for j in range(N):
            Q[j] = sum([(math.factorial(k) / math.factorial(k - j)) * (math.factorial(N - j) / math.factorial(N)) * (
                    N - k) / (N - j) * P_n[k] for k in range(j, N)]) / (r ** (j) * (1 - r))
        self.Q = Q
        self.r = r
        return Q

    def Larson_Approx(self, normalize=False, use_effective_lambda=True, epsilon=0.00001, flag_diff_mu=0):
        """
        Approximate utilization for each subsystem,
        alpha is considered when the other subsystem exists.
        :param normalize: In our method, normalization is relaxed
        :param use_effective_lambda: The method we propose
        :param flag_diff_mu: 1 for heterogeneous mu among units, 0 for homogeneous
        :return: approximated utilization
        """
        keys = ['N', 'K', 'Lambda', 'Mu', 'frac_j', 'pre_list']
        N, K, Lambda, Mu, frac_j, pre_list = [self.data_dict.get(key) for key in keys]
        if flag_diff_mu == 1:
            Mu_vec = self.data_dict.get('Mu_vec')
        alpha = getattr(self, 'alpha', 0)

        # Step 0: Initialization
        self.Cal_Q()  # This calculates Q, r, and G
        r = self.r  # average fraction of busy time for each unit in the system. Calculated in Cal_Q
        if normalize:
            # P_b is the block probability. The probability that all units are busy
            # This is only calculated then normalize=True (Hua's method 2022)
            r = Lambda / (N * Mu) * (1 - self.P_b)
        rho_i = np.full(N, r)  # utilization of each unit i. Initialization
        rho_i_ = np.zeros(N)  # temporary utilizations to store new value at each step
        n = 0
        # Step 1: Iteration
        while True:
            n += 1
            rho_total = (rho_i + (1 - rho_i) * alpha)  # rho_i denotes rho^{y}, rho_total denotes the total rho
            # Use the effective lambda to get the most accurate P_n and Q for each iteration
            if use_effective_lambda:
                L = rho_total.sum()
                Lambda_eff = Get_Effective_Lambda(L, Mu, N)
                P_n = ErlangLoss(Lambda_eff, Mu, N)
                self.P_n = P_n
                self.Cal_Q(P_n=P_n, r=L/N)
            for i in range(N):
                value = 1
                for k in range(N):
                    prod_g_j = 0  # Product term for each sum term
                    for j in self.G[i][k]:
                        prod_g_j += Lambda * frac_j[j] * self.Q[k] * np.prod(
                            rho_total[pre_list[j, :k]])
                    if flag_diff_mu == 1:
                        value += (1 / Mu_vec[i]) * prod_g_j
                    else:
                        value += (1 / Mu) * prod_g_j
                rho_i_[i] = (1 - ((1 - rho_i) * alpha)[i]) * (1 - 1 / value)  # again when alpha = 0, this is 1 in the paranthesis

            # Step 2: Normalize.
            if normalize:
                Gamma = rho_i_.sum() / (r * N)
                rho_i_ /= Gamma

            # Step 3: Convergence Test
            if abs(rho_i_ - rho_i).max() < epsilon:
                self.rho_approx = rho_i_
                return rho_i_
            else:
                rho_i = np.array(rho_i_)
                rho_i_ = np.zeros(N)

    def Larson_Approx_Mu_nj(self, epsilon=0.0001):  # This function includes heterogeneous mu
        """
        Similar to Larson_Approx(), but mu is heterogeneous among units and atoms.
        We only consider no normalize and use effective lambda cases
        :return: approximated utilization
        """
        keys = ['N', 'K', 'Lambda', 'Mu', 'frac_j', 'pre_list', 'Mu_mat']
        N, K, Lambda, Mu, frac_j, pre_list, Mu_mat = [self.data_dict.get(key) for key in keys]
        alpha = getattr(self, 'alpha', 0)

        # Step 0: Initialization
        self.Cal_Q()  # This calculates Q, r, and G
        r = self.r  # average fraction of busy time for each unit in the system. Calculated in Cal_Q
        P_n = self.Cal_P_n()
        rho_i = np.full(N, r)  # utilization of each unit i. Initialization
        rho_i_ = np.zeros(N)  # temporary utilizations to store new value at each step
        n = 0
        use_effective_lambda = True
        # Step 1: Iteration
        while True:
            n += 1
            rho_total = (rho_i + (1 - rho_i) * alpha)  # rho_i denotes rho^{y}, rho_total denotes the total rho
            # Recompute the busy-count distribution and rank corrections for a multi-update solve.
            if use_effective_lambda:
                L = rho_total.sum()
                Lambda_eff = Get_Effective_Lambda(L, Mu, N)
                P_n = ErlangLoss(Lambda_eff, Mu, N)
                self.P_n = P_n
                self.Cal_Q(P_n=P_n, r=L/N)
            for i in range(N):
                value = 1
                for k in range(N):
                    prod_g_j = 0  # Product term for each sum term
                    for j in self.G[i][k]:
                        prod_g_j += Lambda * frac_j[j] * self.Q[k] * np.prod(
                            rho_total[pre_list[j, :k]]) / Mu_mat[j][i]
                    value += prod_g_j 
                rho_i_[i] = (1 - ((1 - rho_i) * alpha)[i]) * (
                        1 - 1 / value)  # again when alpha = 0, this is 1 in the paranthesis

            # Step 2: Convergence Test
            if abs(rho_i_ - rho_i).max() < epsilon:
                self.rho_approx = rho_i_
                return rho_i_
            else:
                rho_i = np.array(rho_i_)
                rho_i_ = np.zeros(N)

    def Get_MRT_Approx(self):  # Method 1 of getting response time as in Larson
        """
        Get mean response time based on approximation method
        """
        keys = ['N', 'K', 'pre_list', 'frac_j', 't_mat', 'Mu']
        N, K, pre_list, frac_j, t_mat, Mu = [self.data_dict.get(key) for key in keys]
        rho = getattr(self, 'rho_total_approx', None)
        if rho is None:
            rho = self.rho_approx

        if self.P_n is None:
            P_n = self.Cal_P_n()
        else:
            P_n = self.P_n
        self.Cal_Q(r=np.sum(rho)/N, P_n=P_n)
        Q = self.Q
        # This is the fraction of dispatching unit i to atom j among all dispatches
        q_nj = np.zeros([K, N])
        for j in range(K):
            pre_j = pre_list[j]
            for n in range(N):
                q_nj[j, pre_j[n]] = Q[n] * np.prod(rho[pre_j[:n]]) * (1 - rho[pre_j[n]])
            q_nj[j, :] /= q_nj[j, :].sum()  # normalization
            q_nj[j, :] *= frac_j[j] * (1-P_n[-1])

        q_nj /= q_nj.sum()
        self.q_nj = q_nj
        MRT_j = np.sum(q_nj * t_mat, axis=1) / np.sum(q_nj, axis=1)
        MRT = np.sum(q_nj * t_mat)
        return MRT, MRT_j


    def Get_PCT_Approx(self, time_threshold):
        t_mat = self.data_dict['t_mat']

        if self.q_nj is None:
            self.Get_MRT_Approx()
        q_nj = self.q_nj
        t_mat_in_threshold = (t_mat < time_threshold).astype(int)
        PCT = np.sum(q_nj * t_mat_in_threshold)
        PCT_j = np.sum(q_nj * t_mat_in_threshold, axis=1) / np.sum(q_nj, axis=1)
        return PCT, PCT_j


    def Simulator(self, time_horizon=5000):
        keys = ['N', 'K', 'Lambda', 'Mu', 'frac_j', 'pre_list', 't_mat']
        N, K, Lambda, Mu, frac_j, pre_list, t_mat = [self.data_dict.get(key) for key in keys]
        np.random.seed(1)
        arrival_event = []
        for j in range(K):
            cumulative_time = 0
            num = 0
            while cumulative_time < time_horizon:
                num += 1
                np.random.seed(num)
                cumulative_time += np.random.exponential(1 / (Lambda * frac_j[j]))
                arrival_event.append((cumulative_time, j))
        arrival_event = sorted(arrival_event, key=lambda x: x[0], reverse=False)  # Sort all arrivals
        arrival_event = [i for i in arrival_event if
                         i[0] <= time_horizon]  # Delete those arrive after the end of simulation

        q_nj = np.zeros([K, N])
        rho = np.zeros(N)
        busy_unit = []  # every element is a tuple (unit_i, service_end_time, service_time, call_type)
        num = 0
        for arrival in arrival_event:
            # e.g. arrival = (arrival_time, atom_j, call_type) = (114.514, 13, 2)

            # 1. Find all units that finished call before this arrival and after former arrival
            finished_units = [busy for busy in busy_unit if busy[1] <= arrival[0]]
            for finish in finished_units:
                rho[finish[0]] += finish[2]

            # 2. End services and update free_units
            # Delete all units that end the service before this arrival and after former arrival
            busy_unit = [busy for busy in busy_unit if busy[1] > arrival[0]]
            # Update current free units
            free_unit = [i for i in range(N) if all(i != busy[0] for busy in busy_unit)]

            # 3. Respond to new arrival call
            pre = pre_list[arrival[1]]
            for unit in pre:
                if unit in free_unit:
                    num += 1
                    np.random.seed(num)
                    service_time = np.random.exponential(1 / Mu)
                    service_end_time = service_time + arrival[0]
                    busy_unit.append((unit, service_end_time, service_time))
                    q_nj[arrival[1]][unit] += 1
                    break

        rho /= time_horizon
        q_nj /= np.sum(q_nj)
        MRT = np.sum(q_nj * t_mat)
        return rho, MRT

def SumOfProduct(arr, k):  # calculates the sum product of all combanitions in arr given size k
    n = len(arr)
    # Initialising all the values to 0
    dp = [[0 for x in range(n + 1)] for y in range(n + 1)]
    # To store the answer for
    # current value of k
    cur_sum = 0
    # For k = 1, the answer will simply
    # be the sum of all the elements
    for i in range(1, n + 1):
        dp[1][i] = arr[i - 1]
        cur_sum += arr[i - 1]
        # Filling the table in bottom up manner
    for i in range(2, k + 1):
        # To store the elements of the current
        # row so that we will be able to use this sum
        # for subsequent values of k
        temp_sum = 0
        for j in range(1, n + 1):
            # We will subtract previously computed value
            # so as to get the sum of elements from j + 1
            # to n in the (i - 1)th row
            cur_sum -= dp[i - 1][j]

            dp[i][j] = arr[j - 1] * cur_sum
            temp_sum += dp[i][j]
        cur_sum = temp_sum
    sumprod_vec = np.array(dp).sum(axis=1)
    return sumprod_vec

def _weibull_cv(k: float) -> float:
    # CV of a unit-scale Weibull distribution.
    m1 = math.gamma(1.0 + 1.0 / k)
    m2 = math.gamma(1.0 + 2.0 / k)
    return math.sqrt(m2 - m1*m1) / m1

def _solve_weibull_k_from_cv(target_cv: float, iters: int = 50) -> float:
    lo, hi = 1e-3, 1e3
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if _weibull_cv(mid) > target_cv:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

def Get_Random_Sample(Lambda, type="exp", para=1.0):
    if Lambda <= 0:
        raise ValueError("Lambda must be > 0")

    if type == "exp":
        return np.random.exponential(scale=1.0 / Lambda)
    elif type == "gamma":
        alpha = 1.0 / (para**2)
        scale = 1.0 / (Lambda * alpha)  # mean = alpha*scale = 1/Lambda
        return np.random.gamma(shape=alpha, scale=scale)
    elif type == "lognormal":
        # CV^2 = exp(sigma^2) - 1  -> sigma = sqrt(log(1+CV^2))
        sigma = math.sqrt(math.log(1.0 + para**2))
        mu = math.log(1.0 / Lambda) - 0.5 * sigma * sigma  # mean = exp(mu + sigma^2/2) = 1/Lambda
        return np.random.lognormal(mean=mu, sigma=sigma)
    elif type == "weibull":
        mean_unit = math.gamma(1.0 + 1.0 / para)  # mean when scale=1
        scale = (1.0 / Lambda) / mean_unit
        return np.random.weibull(a=para) * scale
    elif type == "pareto":
        cv = para
        alpha = 1.0 + math.sqrt(1.0 + 1.0 / (cv ** 2))  # > 2
        xm = (alpha - 1.0) / (alpha * Lambda)           # enforce mean = alpha*xm/(alpha-1)=1/Lambda
        y = np.random.pareto(alpha)
        return xm * (1.0 + y)
    else:
        raise ValueError(f"Unknown type: {type}")


class Multi_State_Hypercube():
    def __init__(self, data_dict=None):
        self.keys_1 = ['N', 'N_1', 'N_2', 'N_3', 'K', 'Lambda_1', 'Mu_1', 'frac_j_1', 't_mat_1', 'pre_list_1']
        self.keys_2 = ['N', 'N_1', 'N_2', 'N_3', 'K', 'Lambda_2', 'Mu_2', 'frac_j_2', 't_mat_2', 'pre_list_2']
        self.keys_3 = ['N', 'N_1', 'N_2', 'N_3', 'K', 'Lambda_3', 'Mu_3', 'frac_j_3', 't_mat_3', 'pre_list_3']
        self.data_dict_1 = dict.fromkeys(self.keys_1, None)
        self.data_dict_2 = dict.fromkeys(self.keys_2, None)
        self.data_dict_3 = dict.fromkeys(self.keys_3, None)
        if data_dict is not None:
            for k, v in data_dict.items():
                if k in self.keys_1:
                    self.data_dict_1[k] = v
                if k in self.keys_2:
                    self.data_dict_2[k] = v
                if k in self.keys_3:
                    self.data_dict_3[k] = v
        self.time_linearalpha = None
        self.alpha_mat = None


    def Update_Parameters(self, **kwargs):
        for k, v in kwargs.items():
            if k in self.keys_1:
                self.data_dict_1[k] = v
            if k in self.keys_2:
                self.data_dict_2[k] = v
            if k in self.keys_3:
                self.data_dict_3[k] = v


    def Update_alpha(self, subsystem):
        if subsystem not in (1, 2, 3):
            raise ValueError(f"Subsystem must be 1, 2 or 3, got {subsystem!r}.")
        N_1, N_2, N_3 = [self.data_dict_1[key] for key in ('N_1', 'N_2', 'N_3')]
        rho_sub1, rho_sub2, rho_sub3 = self.sub1.rho_approx, self.sub2.rho_approx, self.sub3.rho_approx

        alpha_mat = self.alpha_mat
        for i in range(len(alpha_mat)):
            rho_i = [rho_sub1[i+N_1], rho_sub2[i+N_2], rho_sub3[i+N_3]]
            for m in range(3):
                denominator = np.sum(rho_i)
                for n in range(3):
                    if m != n:
                        alpha_mat[i, m, n] = rho_i[n] / (denominator - rho_i[m] + (1-rho_i[3-m-n]) * (1 - np.sum(alpha_mat[i, 3-m-n])))
        subsys_nxt = subsystem % 3
        subsys_nxtnxt = (subsystem + 1) % 3
        dedicated_counts = (N_1, N_2, N_3)
        N_nxt, N_nxtnxt = dedicated_counts[subsys_nxt], dedicated_counts[subsys_nxtnxt]
        alpha_nxt = np.array([0] * N_nxt + list(alpha_mat[:, subsys_nxt, :].sum(axis=-1)))
        alpha_nxtnxt = np.array([0] * N_nxtnxt + list(alpha_mat[:, subsys_nxtnxt, :].sum(axis=-1)))
        return alpha_nxt, alpha_nxtnxt


    def Creat_Three_Subsystems(self):
        """Create three subsystems for the linear-alpha approximation."""
        self.sub1 = self.Subsystem(
            dict((key[:-2], value) for (key, value) in self.data_dict_1.items() if len(key) > 3))  # take _1 off
        self.sub2 = self.Subsystem(
            dict((key[:-2], value) for (key, value) in self.data_dict_2.items() if len(key) > 3))  # take _2 off
        self.sub3 = self.Subsystem(
            dict((key[:-2], value) for (key, value) in self.data_dict_3.items() if len(key) > 3))
        N_sub1 = self.data_dict_1['N'] - self.data_dict_1['N_2'] - self.data_dict_1['N_3']
        N_sub2 = self.data_dict_2['N'] - self.data_dict_2['N_1'] - self.data_dict_2['N_3']
        N_sub3 = self.data_dict_3['N'] - self.data_dict_3['N_1'] - self.data_dict_3['N_2']
        K = self.data_dict_1['K']
        self.sub1.Update_Parameters(N=N_sub1, K=K)
        self.sub2.Update_Parameters(N=N_sub2, K=K)
        self.sub3.Update_Parameters(N=N_sub3, K=K)
        self.Reset_Alpha()

    def Reset_Alpha(self):
        N_cross = self.data_dict_1['N'] - self.data_dict_1['N_1'] - self.data_dict_1['N_2'] - self.data_dict_1['N_3']
        self.alpha_mat = np.zeros((N_cross, 3, 3))
        for subsystem in (self.sub1, self.sub2, self.sub3):
            eligible_units = subsystem.data_dict['N']
            subsystem.alpha = np.zeros(eligible_units)
            subsystem.rho_approx = np.zeros(eligible_units)
            subsystem.rho_total_approx = None
            subsystem.P_n = None
            subsystem.q_nj = None

    def Linear_Alpha(self, use_effective_lambda=True, normalize=False, epsilon=0.0001):
        """
        Main algorithm for estimating utilization
        :param use_effective_lambda: if use effective lambda or not
        :param normalize: if normalize or not
        :return: runtime
        """
        if normalize:
            self.Cal_P_b()
        for subsystem in (self.sub1, self.sub2, self.sub3):
            subsystem.P_n = None
            subsystem.q_nj = None
        ite = 0
        run = True

        # Check how heterogeneous the mu is
        if self.sub1.data_dict['Mu_vec'] is not None:
            flag_diff_mu = 1
        elif self.sub1.data_dict['Mu_mat'] is not None:
            flag_diff_mu = 2
        else:
            flag_diff_mu = 0

        start_time = time.time()
        while run:
            ite += 1
            # subsystem 1
            if flag_diff_mu == 2:
                self.sub1.Larson_Approx_Mu_nj()
            else:
                self.sub1.Larson_Approx(use_effective_lambda=use_effective_lambda, normalize=normalize, flag_diff_mu=flag_diff_mu)
            alpha_2, alpha_3 = self.Update_alpha(subsystem=1)
            self.sub2.alpha = alpha_2
            self.sub3.alpha = alpha_3

            # subsystem 2
            if flag_diff_mu == 2:
                self.sub2.Larson_Approx_Mu_nj()
            else:
                self.sub2.Larson_Approx(use_effective_lambda=use_effective_lambda, normalize=normalize, flag_diff_mu=flag_diff_mu)
            alpha_3, alpha_1 = self.Update_alpha(subsystem=2)
            self.sub3.alpha = alpha_3
            self.sub1.alpha = alpha_1

            # subsystem 3
            if flag_diff_mu == 2:
                self.sub3.Larson_Approx_Mu_nj()
            else:
                self.sub3.Larson_Approx(use_effective_lambda=use_effective_lambda, normalize=normalize, flag_diff_mu=flag_diff_mu)
            alpha_1, alpha_2 = self.Update_alpha(subsystem=3)

            if max(abs(alpha_1 - self.sub1.alpha)) < epsilon or ite > 100:
                run = False

            self.sub1.alpha = alpha_1
            self.sub2.alpha = alpha_2

        self.time_linearalpha = time.time() - start_time
        self.ite = ite
        return time.time() - start_time

    def Cal_P_b(self):
        keys = ['N', 'N_1', 'N_2', 'N_3']
        N, N_1, N_2, N_3 = [self.data_dict_1.get(key) for key in keys]
        keys_sub = ['Lambda', 'Mu']
        Lambda_1, Mu_1 = [self.sub1.data_dict.get(key) for key in keys_sub]
        Lambda_2, Mu_2 = [self.sub2.data_dict.get(key) for key in keys_sub]
        Lambda_3, Mu_3 = [self.sub3.data_dict.get(key) for key in keys_sub]

        if N_1 == N_2 == N_3 == 0:  # all cross-trained
            P_b = ErlangLoss(Lambda_1 + Lambda_2 + Lambda_3, (Lambda_1 + Lambda_2 + Lambda_3) / (Lambda_1 / Mu_1 + Lambda_2 / Mu_2 + Lambda_3 / Mu_3), N)[
                -1]  # blocking probability
            self.sub1.P_b, self.sub2.P_b, self.sub3.P_b = P_b, P_b, P_b
        else:
            P_b1_1, P_b1_2, P_b1_3 = P_b1(Lambda_1, Lambda_2, Lambda_3, Mu_1, Mu_2, Mu_3, N_1, N_2, N_3, N)
            P_b2_1, P_b2_2, P_b2_3 = P_b2(Lambda_1, Lambda_2, Lambda_3, Mu_1, Mu_2, Mu_3, N_1, N_2, N_3, N)
            P_b_1, P_b_2, P_b_3 = (P_b1_1 + P_b2_1) / 2, (P_b1_2 + P_b2_2) / 2, (P_b1_3 + P_b2_3) / 2
            self.sub1.P_b, self.sub2.P_b, self.sub3.P_b = P_b_1, P_b_2, P_b_3

    def Get_MRT_Approx_multistate(self):
        """Return overall and per-region mean response times for the three call types."""
        N_1, N_2, N_3 = [self.data_dict_1[key] for key in ('N_1', 'N_2', 'N_3')]
        rho_1_approx = self.sub1.rho_approx
        rho_2_approx = self.sub2.rho_approx
        rho_3_approx = self.sub3.rho_approx

        self.sub1.rho_total_approx = rho_1_approx + np.append(np.zeros(N_1), rho_2_approx[N_2:]) + np.append(np.zeros(N_1), rho_3_approx[N_3:])
        self.sub2.rho_total_approx = rho_2_approx + np.append(np.zeros(N_2), rho_1_approx[N_1:]) + np.append(np.zeros(N_2), rho_3_approx[N_3:])
        self.sub3.rho_total_approx = rho_3_approx + np.append(np.zeros(N_3), rho_1_approx[N_1:]) + np.append(np.zeros(N_3), rho_2_approx[N_2:])

        MRT_1, MRT_1_j = self.sub1.Get_MRT_Approx()
        MRT_2, MRT_2_j = self.sub2.Get_MRT_Approx()
        MRT_3, MRT_3_j = self.sub3.Get_MRT_Approx()
        return MRT_1, MRT_2, MRT_3, MRT_1_j, MRT_2_j, MRT_3_j

    def Get_PCT_Approx_multistate(self, threshold_1, threshold_2, threshold_3):
        if any(subsystem.q_nj is None for subsystem in (self.sub1, self.sub2, self.sub3)):
            self.Get_MRT_Approx_multistate()
        PCT_1, PCT_1_j = self.sub1.Get_PCT_Approx(threshold_1)
        PCT_2, PCT_2_j = self.sub2.Get_PCT_Approx(threshold_2)
        PCT_3, PCT_3_j = self.sub3.Get_PCT_Approx(threshold_3)
        return PCT_1, PCT_2, PCT_3, PCT_1_j, PCT_2_j, PCT_3_j

    def Simulator_Mu_nj(self, type, seed=9001, time_horizon=50000000, time_limit=500, cv=1.0, time_threshold_1=10,
                        time_threshold_2=10, time_threshold_3=10):
        """
        Do simulation of heterogeneous mu
        :param type: "mat" for mu_ij; "vec" for mu_i (among units)
        :param seed: random seed
        :param time_horizon: time of simulation
        :return: MRT_1, MRT_2, MRT_3, rho_total/time_horizon

        Regional metrics are NaN for regions with no accepted calls of that type.
        """
        start_time_init = time.time()
        np.random.seed(seed)
        keys = ['N', 'N_1', 'N_2', 'N_3', 'K']
        N, N_1, N_2, N_3, K = [self.data_dict_1.get(key) for key in keys]
        keys_sub = ['Lambda', 'Mu', 'frac_j', 'pre_list', 't_mat']
        Lambda_1, Mu_1, frac_j_1, pre_list_1, t_mat_1 = [self.sub1.data_dict.get(key) for key in keys_sub]
        Lambda_2, Mu_2, frac_j_2, pre_list_2, t_mat_2 = [self.sub2.data_dict.get(key) for key in keys_sub]
        Lambda_3, Mu_3, frac_j_3, pre_list_3, t_mat_3 = [self.sub3.data_dict.get(key) for key in keys_sub]
        if type == "mat":
            Mu_mat_1, Mu_mat_2, Mu_mat_3 = self.sub1.data_dict['Mu_mat'], self.sub2.data_dict['Mu_mat'], self.sub3.data_dict['Mu_mat']
        elif type == "vec":
            Mu_vec_1, Mu_vec_2, Mu_vec_3 = self.sub1.data_dict['Mu_vec'], self.sub2.data_dict['Mu_vec'], self.sub3.data_dict['Mu_vec']

        # change preference list to incorporate separate units
        pre_list_1_simu = pre_list_1.copy()
        pre_list_1_simu[pre_list_1_simu >= N_1] += (N_2 + N_3)
        pre_list_2_simu = pre_list_2.copy()
        pre_list_2_simu += N_1
        pre_list_2_simu[pre_list_2 >= N_2] += N_3
        pre_list_3_simu = pre_list_3.copy()
        pre_list_3_simu += (N_1 + N_2)

        # Generate the arrivals in each atom, stored as (arrival_time, atom_number, arrival_type)
        arrival_event = []
        for j in range(K):
            Lambda = Lambda_1 * frac_j_1[j] + Lambda_2 * frac_j_2[j] + Lambda_3 * frac_j_3[
                j]  # Total arrival rate in atom j
            if Lambda == 0:
                continue
            p = np.array([Lambda_1 * frac_j_1[j], Lambda_2 * frac_j_2[j], Lambda_3 * frac_j_3[j]]) / Lambda
            cumulative_time = 0
            while cumulative_time < time_horizon:
                cumulative_time += np.random.exponential(1 / Lambda)
                arrival_type = np.random.random()
                if arrival_type < p[0]:
                    arrival_event.append((cumulative_time, j, 1))
                elif arrival_type < p[0] + p[1]:
                    arrival_event.append((cumulative_time, j, 2))
                else:
                    arrival_event.append((cumulative_time, j, 3))
        arrival_event = sorted(arrival_event, key=lambda x: x[0], reverse=False)  # Sort all arrivals
        arrival_event = [i for i in arrival_event if
                         i[0] <= time_horizon]  # Delete those arrive after the end of simulation

        start_time = time.time()
        rho_sub1 = np.zeros(N)
        rho_sub2 = np.zeros(N)
        rho_sub3 = np.zeros(N)
        rho_total = np.zeros(N)
        q_nj_1 = np.zeros([K, N])
        q_nj_2 = np.zeros([K, N])
        q_nj_3 = np.zeros([K, N])
        q1 = 0
        q2 = 0
        q3 = 0
        busy_unit = []  # every element is a tuple (unit_i, service_end_time, service_time, call_type)
        for arrival in arrival_event:
            # For all arrivals, where arrival = (arrival_time, atom_j, call_type)

            # 0. Check time stop
            if time.time() - start_time > time_limit:
                time_horizon = arrival[0]
                break

            # 1. Find all units that finished call before this arrival and after former arrival
            finished_units = [busy for busy in busy_unit if busy[1] <= arrival[0]]
            for finish in finished_units:
                rho_total[finish[0]] += finish[2]
                if finish[3] == 1:
                    rho_sub1[finish[0]] += finish[2]
                elif finish[3] == 2:
                    rho_sub2[finish[0]] += finish[2]
                elif finish[3] == 3:
                    rho_sub3[finish[0]] += finish[2]

            # 2. End services and update free_units
            # Delete all units that end the service before this arrival and after former arrival
            busy_unit = [busy for busy in busy_unit if busy[1] > arrival[0]]
            # Update current free units
            free_unit = [i for i in range(N) if all(i != busy[0] for busy in busy_unit)]

            # 3. Respond to new arrival call
            # Get preference list
            if arrival[2] == 1:
                q1 += 1
                pre = pre_list_1_simu[arrival[1]]
            elif arrival[2] == 2:
                q2 += 1
                pre = pre_list_2_simu[arrival[1]]
            else:
                q3 += 1
                pre = pre_list_3_simu[arrival[1]]
            for unit in pre:
                if unit in free_unit:
                    # find the first free unit in prefer list
                    if arrival[2] == 1:
                        if unit < N_1 + N_2 + N_3:
                            u = unit  # Separate
                        else:
                            u = unit - (N_2 + N_3)  # joint
                        if type == "mat":
                            mu_eff = Mu_mat_1[arrival[1]][u]
                        elif type == "vec":
                            mu_eff = Mu_vec_1[u]
                        else:
                            mu_eff = Mu_1
                        service_time = np.random.exponential(scale=1.0 / mu_eff)
                        q_nj_1[arrival[1]][unit] += 1
                    elif arrival[2] == 2:
                        if unit < N_1 + N_2 + N_3:
                            u = unit - N_1  # Separate
                        else:
                            u = unit - N_1 - N_3  # joint
                        if type == "mat":
                            mu_eff = Mu_mat_2[arrival[1]][u]
                        elif type == "vec":
                            mu_eff = Mu_vec_2[u]
                        else:
                            mu_eff = Mu_2
                        service_time = np.random.exponential(scale=1.0 / mu_eff)
                        q_nj_2[arrival[1]][unit] += 1
                    else:
                        u = unit - N_1 - N_2
                        if type == "mat":
                            mu_eff = Mu_mat_3[arrival[1]][u]
                        elif type == "vec":
                            mu_eff = Mu_vec_3[u]
                        else:
                            mu_eff = Mu_3
                        service_time = np.random.exponential(scale=1.0 / mu_eff)
                        q_nj_3[arrival[1]][unit] += 1
                    service_end_time = service_time + arrival[0]
                    busy_unit.append((unit, service_end_time, service_time, arrival[2]))
                    break
                
        rho_sim_1 = [i for i in rho_sub1 / time_horizon if i != 0]
        rho_sim_2 = [i for i in rho_sub2 / time_horizon if i != 0]
        rho_sim_3 = [i for i in rho_sub3 / time_horizon if i != 0]
        q_nj_1 = np.hstack((q_nj_1[:, :N_1], q_nj_1[:, N_1 + N_2 + N_3:]))
        q_nj_2 = np.hstack((q_nj_2[:, N_1:N_1 + N_2], q_nj_2[:, N_1 + N_2 + N_3:]))
        q_nj_3 = np.hstack((q_nj_3[:, N_1 + N_2:N_1 + N_2 + N_3], q_nj_3[:, N_1 + N_2 + N_3:]))
        t_mat_in_threshold_1 = (t_mat_1 < time_threshold_1).astype(int)
        t_mat_in_threshold_2 = (t_mat_2 < time_threshold_2).astype(int)
        t_mat_in_threshold_3 = (t_mat_3 < time_threshold_3).astype(int)
        with np.errstate(invalid='ignore'):
            q_nj_1 /= np.sum(q_nj_1)
            q_nj_2 /= np.sum(q_nj_2)
            q_nj_3 /= np.sum(q_nj_3)
            MRT_1_j = np.sum(q_nj_1 / np.sum(q_nj_1, axis=1, keepdims=True) * t_mat_1, axis=1)
            MRT_2_j = np.sum(q_nj_2 / np.sum(q_nj_2, axis=1, keepdims=True) * t_mat_2, axis=1)
            MRT_3_j = np.sum(q_nj_3 / np.sum(q_nj_3, axis=1, keepdims=True) * t_mat_3, axis=1)
            PCT_1_j = np.sum(q_nj_1 * t_mat_in_threshold_1, axis=1) / np.sum(q_nj_1, axis=1)
            PCT_2_j = np.sum(q_nj_2 * t_mat_in_threshold_2, axis=1) / np.sum(q_nj_2, axis=1)
            PCT_3_j = np.sum(q_nj_3 * t_mat_in_threshold_3, axis=1) / np.sum(q_nj_3, axis=1)
        MRT_1 = np.sum(q_nj_1 * t_mat_1)
        MRT_2 = np.sum(q_nj_2 * t_mat_2)
        MRT_3 = np.sum(q_nj_3 * t_mat_3)
        PCT_1 = np.sum(q_nj_1 * t_mat_in_threshold_1)
        PCT_2 = np.sum(q_nj_2 * t_mat_in_threshold_2)
        PCT_3 = np.sum(q_nj_3 * t_mat_in_threshold_3)

        return MRT_1, MRT_2, MRT_3, rho_total / time_horizon, rho_sim_1, rho_sim_2, rho_sim_3, time.time() - start_time_init, MRT_1_j, MRT_2_j, MRT_3_j, PCT_1, PCT_2, PCT_3, PCT_1_j, PCT_2_j, PCT_3_j


    class Subsystem(
        Two_State_Hypercube):
        def __init__(self, data_dict=None):
            super().__init__(data_dict=data_dict)
            self.alpha = None
            self.rho_total_approx = None

        def Cal_Trans(self):  # This contains alpha. Overwrites the original function in parental class
            keys = ['N', 'K', 'Lambda', 'Mu', 'pre_list', 'frac_j']
            N, K, Lambda, Mu, pre_list, frac_j = [self.data_dict.get(key) for key in keys]
            alpha = self.alpha

            Num_state = 2 ** N
            A = np.zeros([Num_state, Num_state])

            # Calculate upward transition
            for s in range(Num_state - 1):
                for j in range(K):
                    pre_list_j = pre_list[j]
                    alpha_prod = 1
                    for k in range(N):  # find states in which kth preferred unit is free
                        unit = pre_list_j[k]
                        if not s & (1 << unit):  # 1 << unit <=> 2**unit, a bitwise operation
                            # if it is free
                            s_ = s ^ (1 << unit)  # The state it transitions to
                            A[s, s_] += Lambda * frac_j[j] * alpha_prod * (1 - alpha[unit])
                            alpha_prod *= alpha[unit]
                            A[s_, s] = Mu
            return A

        def Cal_P_n(self):
            '''
                :Lambda_v, Mu_v, alpha: Inputs
                "Output: P_n
                This one assumes every combination is with equal probability. Getting the steady state probability P_n
            '''
            keys = ['N', 'Lambda', 'Mu']
            N, Lambda, Mu = [self.data_dict.get(key) for key in keys]

            Lambda_BD = np.ones(N) * Lambda  # Lambdas of the birth and death chain
            sumprod_vec = SumOfProduct(self.alpha, N)  # Sum of alpha products by combination size.
            for i in range(N):
                num_comb = comb(N, i + 1)  # Number of ways to choose i + 1 busy units.
                Lambda_BD[N - i - 1] = Lambda / num_comb * (num_comb - sumprod_vec[
                    i + 1])  # Effective arrival rate under the equally likely state assumption.
                # Stop updating once the effective rate is close to the original arrival rate.
                if Lambda - Lambda_BD[N - i - 1] < 0.001:
                    break
            Mu_BD = Mu * (np.array(range(N)) + 1)
            P_n = ErlangLoss(Lambda_BD, Mu_BD)
            return P_n

        def Get_MRT_Hypercube(
                self):
            keys = ['N', 'K', 'pre_list', 'frac_j', 't_mat', 'Mu']
            N, K, pre_list, frac_j, t_mat, Mu = [self.data_dict.get(key) for key in keys]
            alpha = self.alpha
            prob_dist = self.prob_dist
            Num_state = 2 ** N

            q_nj = np.zeros([K, N])  # probability of assigning unit i to node j
            for s in range(Num_state - 1):
                for j in range(K):
                    pre_list_j = pre_list[j]
                    alpha_prod = 1
                    for k in range(N):  # find states in which kth preferred unit is free
                        unit = pre_list_j[k]
                        if not s & (1 << unit):  # if it is free
                            q_nj[j, unit] += frac_j[j] * alpha_prod * (1 - alpha[unit]) * prob_dist[s]
                            alpha_prod *= alpha[
                                unit]  # this is to capture states that has 1 there so it will not be dispatched
            q_nj /= q_nj.sum()  # this is the same as divide by (1-P_allbusy)
            MRT = np.sum(q_nj * t_mat)
            MRT_j = np.sum(q_nj * t_mat, axis=1) / np.sum(q_nj, axis=1)
            return MRT, MRT_j
