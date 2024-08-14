# simulation.py
import numpy as np
import traceback
from scipy.special import expit

def sigmoid(x, x0, k):
    return expit(k * (x - x0))

def simulate_trajectory(t_max, length, rate_vec, peri_vec, r_vec, first_index_in_column, last_index_in_column, peri_vec_2pi):
    try:
        pos_par = np.zeros(t_max, dtype=int)
        pos_perp = np.zeros(t_max, dtype=int)
        pos_perp_x = np.zeros(t_max)
        pos_perp_y = np.zeros(t_max)
        pos_theta = np.zeros(t_max)

        loc_zero = np.random.randint(last_index_in_column[-1] + 1)

        pos_par[0] = np.searchsorted(last_index_in_column, loc_zero)
        pos_perp[0] = loc_zero - first_index_in_column[pos_par[0]]
        pos_theta[0] = peri_vec_2pi[pos_par[0]] * pos_perp[0]
        pos_perp_x[0] = r_vec[pos_par[0]] * np.sin(pos_theta[0])
        pos_perp_y[0] = r_vec[pos_par[0]] * np.cos(pos_theta[0])

        for j in range(1, t_max):
            P = rate_vec[pos_par[j-1]]
            probabilities = [P, 1-2*P, P]
            steps = np.random.choice([-1, 0, 1], size=2, p=probabilities)

            pos_par[j] = pos_par[j-1] + steps[0]
            if pos_par[j] >= length:
                pos_par[j] = length
            elif pos_par[j] < 0:
                pos_par[j] = 0
            elif pos_perp[j-1] >= peri_vec[pos_par[j]]:
                pos_par[j] = pos_par[j-1]

            pos_perp[j] = pos_perp[j-1] + steps[1]
            if pos_perp[j] >= peri_vec[pos_par[j]]:
                pos_perp[j] = 0
            elif pos_perp[j] < 0:
                pos_perp[j] = peri_vec[pos_par[j]] - 1

            pos_theta[j] = peri_vec_2pi[pos_par[j]] * pos_perp[j]
            pos_perp_x[j] = r_vec[pos_par[j]] * np.sin(pos_theta[j])
            pos_perp_y[j] = r_vec[pos_par[j]] * np.cos(pos_theta[j])

        return pos_par, pos_perp_x, pos_perp_y
    except Exception as e:
        print(f"Exception occurred: {e}")
        traceback.print_exc()
        return None