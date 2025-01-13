import os
import sys

path_to_rep =  'multicellular_dynamics/Inference'
sys.path.append(path_to_rep)
path_to_ULI = 'multicellular_dynamics/Inference/SIFI_markov_memory_v0.3.1/'
sys.path.append(path_to_ULI)

import numpy as np
import dill as pickle

from data_processing import Multicellular_data
from analysis import StatisticCalculator
from helper_functions import mkdir
from plot_summary_fig import Plotter
from infer_simulate import InferencePerformer
from evaluate_statistics import Evaluate
import SIFI_bases
from numpy.random import default_rng
import matplotlib.pyplot as plt
from scipy.stats import norm
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

from pathos.multiprocessing import Pool

inference_ID = 'basis_reduction_complete'

experimental_stats_directory = 'inference_results/experimental_statistics'
mkdir(experimental_stats_directory)

inference_results_directory = "inference_results" 
mkdir(inference_results_directory)

basis_directory = "inference_results/basis_"+inference_ID  
mkdir(basis_directory)

inferred_model_directory = "inference_results/inferred_models_"+inference_ID 
mkdir(inferred_model_directory)

inferred_model_directory_bootstrapp = "inference_results/inferred_models_"+inference_ID+'/bootstrapping' 
mkdir(inferred_model_directory_bootstrapp)

predicted_statistics_directory = "inference_results/predicted_statistics_"+inference_ID 
mkdir(predicted_statistics_directory)

predicted_statistics_directory_bootstrapp = "inference_results/predicted_statistics_"+inference_ID+'/bootstrapping'
mkdir(predicted_statistics_directory_bootstrapp)

predicted_trajectories_directory = "inference_results/predicted_trajectories_"+inference_ID 
mkdir(predicted_trajectories_directory)

plot_results_directory = "inference_results/plot_results_"+inference_ID 
mkdir(plot_results_directory)

evaluation_directory = "inference_results/evaluation_results_"+inference_ID 
mkdir(evaluation_directory)


def kernel_function_poly_dx(r0,exponents):
    return lambda r: np.exp(-(np.abs(r) / r0))*np.power(r, exponents[0])

def kernel_function_poly_v(r0,exponents):
    return lambda r, v: np.exp(-(np.abs(r) / r0))*np.power(v, exponents[0])

def kernel_function_poly_dx_dv(r0,exponents):
    return lambda r, vij: np.exp(-(np.abs(r) / r0))*np.power(r, exponents[1])*np.power(vij, exponents[0])

def kernel_function_poly_dx_vi(r0,exponents):
    return lambda r, v: np.exp(-(np.abs(r) / r0))*np.power(r, exponents[1])*np.power(v, exponents[0])

def kernel_function_poly_dx_dv_vi(r0,exponents):
    return lambda r, vij, v: np.exp(-(np.abs(r) / r0))*np.power(v, exponents[0])*np.power(r, exponents[2])*np.power(vij, exponents[1])
 
all_kernel_functions = [kernel_function_poly_dx, kernel_function_poly_v, kernel_function_poly_dx_dv, kernel_function_poly_dx_vi, kernel_function_poly_dx_dv_vi]
   
    
def partial_inference_simulation(iteration):
        
    iteration, kernels_2, cell_type, force_type, factor_divide, dim, inferred_model_directory, order, single_cell_order, N_exp, percentile, decay, tau_inf, factor, identifyer, N_particles, oversample, repeats, bins_v, bins_v2, bins_r, mode_simulate = tasks[iteration]
    
    data_path = f"experimental_data/lanes_{cell_type}/Data_full.npy"
    Data_full_exp = np.load(data_path)
    deltat_exp = 1/6
    kernels_1 = []
  
    Data_exp = Multicellular_data(Data_full_exp, deltat_exp, tau_inf, factor, factor_divide)
    processed_ULI_data, processed_ULI_data_mem, T_data, boundary_centre, processed_data_mem_zero, v0 = Data_exp.convert_data_to_ULI(percentile)
        
    if force_type == "g(dx,vij,vj)_poly":
        basis_type = 'twocell_general_basis_dx_dv_vj'
    elif force_type == "g(dx,vij,vi)_poly":
        basis_type = 'twocell_general_basis_dx_dv_vi'
    elif force_type == "g(dx,vj)_poly":
        basis_type = 'twocell_general_basis_dx_vj'
    elif force_type == "g(dx,vi)_poly":
        basis_type = 'twocell_general_basis_dx_vi'
    elif force_type == "g(dx,dv)_poly":
        basis_type = 'twocell_general_basis_dx_dv'
    elif force_type == "g(vj)_poly":
        basis_type = 'twocell_general_basis_vj'
    elif force_type == "g(vi)_poly":
        basis_type = 'twocell_general_basis_vi'
    elif force_type == "g(dv)_poly":
        basis_type = 'twocell_general_basis_dv'
    elif force_type == "g(dx)_poly":
        basis_type = 'twocell_general_basis_dx'
    
    basis = {
         'type': basis_type,
         'dim': dim,
         'functions_single': SIFI_bases.velocity_symmetric_1D_gen_order(single_cell_order),
         'boundary': SIFI_bases.boundary_basis(1, 21, boundary_centre/factor_divide),
         'kernels_cohesion': kernels_1,
         'kernels_alignment': kernels_2,
         'cutoff': v0/factor_divide,
         'decay': decay/factor_divide
    }
   
    # Inference of dynamics
    Inference = InferencePerformer(Data_exp, basis, single_cell_order, dim, bootstrapped = True)
    
    # Inference of dynamics
    Inference.perform_inference()
    coef_kernel2, coef_kernel1, boundary_coef, single_cell_coef = Inference.coef_kernel2, Inference.coef_kernel1, Inference.boundary_coef, Inference.single_cell_coef
    coef_kernel2_mem, coef_kernel1_mem, boundary_coef_mem, single_cell_coef_mem = Inference.coef_kernel2_mem, Inference.coef_kernel1_mem, Inference.boundary_coef_mem, Inference.single_cell_coef_mem
    all_inference_results_no = [Inference.partial_information_no, coef_kernel2, coef_kernel1, boundary_coef, single_cell_coef]    
    all_inference_results_mem = [Inference.partial_information_mem, coef_kernel2_mem, coef_kernel1_mem, boundary_coef_mem, single_cell_coef_mem]
    Inference_results = Inference.inference_results
    
    f = open(inferred_model_directory + '/inference_results_' + identifyer +".pickle",'wb')
    pickle.dump(Inference_results, f)
    f.close()
    
    f = open(basis_directory + '/' + identifyer +".pickle",'wb')
    pickle.dump(basis, f)
    f.close()
    
    f = open(inferred_model_directory_bootstrapp + '/' + identifyer +f"_no_{iteration}.pickle",'wb')
    pickle.dump(all_inference_results_no, f)
    f.close()
    
    f = open(inferred_model_directory_bootstrapp + '/' + identifyer +f"_mem_{iteration}.pickle",'wb')
    pickle.dump(all_inference_results_mem, f)
    f.close()
    
    if mode_simulate:
  
        # Simulation of inferred dynamics
        Data_array_sim_no, Data_array_sim_mem, time_sim, time_sim_oversampled = Inference.perform_simulations(N_particles, oversample, repeats, factor_divide)
        Data_array_sim_no_oversampled = Data_array_sim_no[:,::oversample]*factor_divide
        Data_array_sim_mem_oversampled = Data_array_sim_mem[:,::oversample]*factor_divide
        
        Data_sim_no = Multicellular_data(Data_array_sim_no_oversampled, Inference.dt_sim*oversample, tau_inf, factor, factor_divide)
        Data_sim_mem = Multicellular_data(Data_array_sim_mem_oversampled, Inference.dt_sim*oversample, tau_inf, factor, factor_divide)
        
        # Calculation of predicted statistics
        cutoff = v0
        
        Simulation_statistics_no = StatisticCalculator(Data_sim_no, True, False, N_boot)
        autocorrelation_results_sim_no,velocity_correlation_sim_no,distance_distribution_sim_no,velocity_pdf_sim_no,sliding_statistics_sim_no,velocity_correlation_vel_sim_no = Simulation_statistics_no.run_statistic_calculation(bins_r, bins_v, bins_v2, cutoff)
        
        Simulation_statistics_mem = StatisticCalculator(Data_sim_mem, True, False, N_boot)
        autocorrelation_results_sim_mem,velocity_correlation_sim_mem,distance_distribution_sim_mem,velocity_pdf_sim_mem,sliding_statistics_sim_mem,velocity_correlation_vel_sim_mem = Simulation_statistics_mem.run_statistic_calculation(bins_r, bins_v, bins_v2, cutoff)
        
        #save simulated statistics
        f = open(predicted_statistics_directory_bootstrapp + '/Stats_inferred_no_'+identifyer+f'_{iteration}.pickle','wb')
        pickle.dump([autocorrelation_results_sim_no,velocity_correlation_sim_no,distance_distribution_sim_no,velocity_pdf_sim_no,sliding_statistics_sim_no,velocity_correlation_vel_sim_no], f)
        f.close()
        
        f = open(predicted_statistics_directory_bootstrapp + '/Stats_inferred_mem_'+identifyer+f'_{iteration}.pickle','wb')
        pickle.dump([autocorrelation_results_sim_mem,velocity_correlation_sim_mem,distance_distribution_sim_mem,velocity_pdf_sim_mem,sliding_statistics_sim_mem,velocity_correlation_vel_sim_mem], f)
        f.close()
        
        f = open(predicted_trajectories_directory + '/Trajectories_inferred_no_' + identifyer +".pickle",'wb')
        pickle.dump(Data_array_sim_no_oversampled[:3], f)
        f.close()
        
        f = open(predicted_trajectories_directory + '/Trajectories_inferred_mem_' + identifyer +".pickle",'wb')
        pickle.dump(Data_array_sim_mem_oversampled[:3], f)
        f.close()
        

def compute_kernels(force_type, all_terms, all_kernel_functions):
    
    if force_type == "g(dx,vij,vj)_poly":
        function = all_kernel_functions[4]
    elif force_type == "g(dx,vij,vi)_poly":
        function = all_kernel_functions[4]
    elif force_type == "g(dx,vj)_poly":
        function = all_kernel_functions[3]
    elif force_type == "g(dx,vi)_poly":
        function = all_kernel_functions[3]
    elif force_type == "g(dx,dv)_poly":
        function = all_kernel_functions[2]
    elif force_type == "g(vj)_poly":
        function = all_kernel_functions[1]
    elif force_type == "g(vi)_poly":
        function = all_kernel_functions[1]
    elif force_type == "g(dv)_poly":
        function = all_kernel_functions[1]
    elif force_type == "g(dx)_poly":
        function = all_kernel_functions[0]
    
    kernels = []
    for n in range(len(all_terms)):
        exponents = all_terms[n][0]
        r0 = all_terms[n][1]
        kernels.append(function(r0, exponents))
    
    return kernels


def generate_labels(force_type, terms):
    
    latex_labels = []
    for term in terms:
        
        label = ""  
        
        if force_type == "g(dx,vij,vi)_poly":
            i, j, k = term[0]
            if k > 0:
                label += "$\\Delta x$" if k == 1 else f"$\\Delta x^{k}$"
            if j > 0:
                label += " $\\Delta v$" if j == 1 else f" $\\Delta v^{j}$" if label else f"$\\Delta v^{j}$"
            if i > 0:
                label += " $v_{{i}}$" if i == 1 else f" $v_{{i}}^{i}$" if label else f"$v_{{i}}^{i}$"
                    
        elif force_type == "g(dx,vij,vj)_poly":
            i, j, k = term[0]
            if k > 0:
                label += "$\\Delta x$" if k == 1 else f"$\\Delta x^{k}$"
            if j > 0:
                label += " $\\Delta v$" if j == 1 else f" $\\Delta v^{j}$" if label else f"$\\Delta v^{j}$"
            if i > 0:
                label += " $v_{{i}}$" if i == 1 else f" $v_{{j}}^{i}$" if label else f"$v_{{j}}^{i}$"
            
        elif force_type == "g(dx,dv)_poly":
            i, j = term[0]
            if j > 0:
                label += "$\\Delta x$" if j == 1 else f"$\\Delta x^{j}$"
            if i > 0:
                label += " $\\Delta v$" if i == 1 else f" $\\Delta v^{i}$" if label else f"$\\Delta v^{i}$"
                
        elif force_type == "g(dx,vj)_poly":
            i, j = term[0]
            if j > 0:
                label += "$\\Delta x$" if j == 1 else f"$\\Delta x^{j}$"
            if i > 0:
                label += " $v$" if i == 1 else f" $v^{i}$" if label else f"$v^{i}$"
                
        elif force_type == "g(dx,vi)_poly":
            i, j = term[0]
            if j > 0:
                label += "$\\Delta x$" if j == 1 else f"$\\Delta x^{j}$"
            if i > 0:
                label += " $v$" if i == 1 else f" $v^{i}$" if label else f"$v^{i}$"
                
        elif force_type == "g(dv)_poly":
            i, = term[0]
            if i > 0:
                label += " $\\Delta v$" if i == 1 else f" $\\Delta v^{i}$" if label else f"$\\Delta v^{i}$"
            
        elif force_type == "g(dx)_poly":
            i, = term[0]
            if i > 0:
                label += " $\\Delta x$" if i == 1 else f" $\\Delta x^{i}$" if label else f"$\\Delta x^{i}$"
                
        elif force_type == "g(vi)_poly":
            i, = term[0]
            if i > 0:
                label += " $v_{{i}}$" if i == 1 else f" $v_{{i}}^{i}$" if label else f"$v_{{i}}^{i}$"
                
        elif force_type == "g(vj)_poly":
            i, = term[0]
            if i > 0:
                label += " $v_{{i}}$" if i == 1 else f" $v_{{j}}^{i}$" if label else f"$v_{{j}}^{i}$"
        
        latex_labels.append(label.strip())
        
    return latex_labels


def generate_labels_forces(force_type):
            
    if force_type == "g(dx,vij,vi)_poly":
        label = "$G(\Delta x, \Delta v, v_{i})$"
                
    elif force_type == "g(dx,vij,vj)_poly":
        label = "$G(\Delta x, \Delta v, v_{j})$"
        
    elif force_type == "g(dx,dv)_poly":
        label = "$G(\Delta x, \Delta v)$"
            
    elif force_type == "g(dx,vj)_poly":
        label = "$G(\Delta x, v_{j})$"
            
    elif force_type == "g(dx,vi)_poly":
        label = "$G(\Delta x, v_{i})$"
            
    elif force_type == "g(dv)_poly":
        label = "$G(\Delta v)$"
        
    elif force_type == "g(dx)_poly":
        label = "$G(\Delta x)$"
            
    elif force_type == "g(vi)_poly":
        label = "$G(v_i)$"
        
    elif force_type == "g(vj)_poly":
        label = "$G(v_j)$"
                
    return label


single_cell_order = 1
cell_types = ['MCF10A', 'MDA-MB-231']    
dim = 1
factor_divide = 500
bootstrapp = True
N_boot = 1
    
percentiles = np.array([95,99,100])
n_percentiles = len(percentiles)

decay = 5

all_force_types = ["g(dx)_poly", "g(dv)_poly", "g(vi)_poly", "g(vj)_poly", "g(dx,dv)_poly", "g(dx,vi)_poly", "g(dx,vj)_poly", "g(dx,vij,vi)_poly"]
n_forces = len(all_force_types)

max_order = 3
all_orders = np.arange(1,max_order+1,2)

N_exp = 5
exponentials = {1: np.array([25])/factor_divide,
                2: np.array([15,45])/factor_divide,
                3: np.array([15,25,45])/factor_divide,
                4: np.array([5,15,25,45])/factor_divide,
                5: np.array([5,15,25,45,55])/factor_divide,
                6: np.array([5,15,25,45,55,65])/factor_divide}

r0s = exponentials[N_exp]

bins_v = np.arange(0, 110, 10)
bins_v2 = np.arange(0, 110, 5)
bins_r = np.arange(0, 112, 12)


i = 1                
cell_type = cell_types[i]
j = 7
force_type = all_force_types[j]
k = 1
order = all_orders[k]
l = 0
percentile = percentiles[l]  

if cell_type == "MCF10A":
    tau_inf = 0.5
    factor = 2.5
if cell_type == "MDA-MB-231":
    tau_inf = 1
    factor = 1.25
    
data_path = f"experimental_data/lanes_{cell_type}/Data_full.npy"
Data_full_exp = np.load(data_path)
deltat_exp = 1/6

Data_exp = Multicellular_data(Data_full_exp, deltat_exp, tau_inf, factor, factor_divide)
processed_ULI_data, processed_ULI_data_mem, T_data, boundary_centre, processed_data_mem_zero, v0 = Data_exp.convert_data_to_ULI(percentile)

Nb = 18
                                           
identifyer = f'cell_type={cell_type}_force_type={force_type}_order={order}_N_exp={N_exp}_percentile_{percentile}_tau_{tau_inf}_beta_{factor}_Nb_{Nb}'

f = open(inferred_model_directory + '/final_reduced_inference_results_' + identifyer+".pickle",'rb')
average_coefficients,error_coefficients,average_information,error_information,average_boundary,average_single_cell,all_terms_reduced = pickle.load(f)
f.close()

f = open(inferred_model_directory + '/inference_results_' + identifyer +".pickle",'rb')
Inference_results = pickle.load(f)
f.close()

f = open(basis_directory + '/' + identifyer +".pickle",'rb')
basis = pickle.load(f)
f.close()
        
latex_labels = generate_labels(force_type,all_terms_reduced)             
kernels_1 = []
kernels = compute_kernels(force_type, all_terms_reduced, all_kernel_functions)

N_particles = 7
repeats = 5

Timesteps = 300
deltat = 1/6
oversample = 30
dt_sim = deltat / oversample  # Time step size
N_steps = Timesteps * oversample  # Number of time steps

D = Inference_results[-1][0][0]
noise_std = np.sqrt(2 * D) * (1 / np.sqrt(dt_sim)) 
epsilon = Inference_results[4]
boundary_centre_sim = boundary_centre/factor_divide
gamma = Inference_results[5][0]
decay = 5/factor_divide
cutoff = v0/factor_divide

single_cell_term = SIFI_bases.velocity_symmetric_1D_gen_order(single_cell_order)
boundary_term = SIFI_bases.boundary_basis(1, 21, boundary_centre_sim)

def interaction(X, V):
    # X is a Nparticles x dim - shaped array.
    Xij = -X + X[:, None]
    Vi = V[:, None]  # Expand V to Nparticles x 1 x dim
    Vj = np.swapaxes(V[:, None],0,1)
    Vij = -V + V[:,None]
    np.einsum('iij->ij', Xij)[...] = 10000
    np.einsum('iij->ij',Vij)[...] = 10000
    dome = ((-1/(1+np.exp(-(np.abs(Vi)-cutoff)/decay)))+1)*((-1/(1+np.exp(-(np.abs(Vj)-cutoff)/decay)))+1)
    g_Rij_Vi_Vj = np.array([dome*f(Xij, Vij, Vi) for f in kernels])
    f = np.einsum('fijm->fim', g_Rij_Vi_Vj)
    return np.einsum('fim->ifm', f)

v_stat_list = np.zeros((repeats, N_steps, N_particles, dim))
pos_stat_list = np.zeros((repeats, N_steps, N_particles, dim))

for repeat in range(repeats):
    print(repeat)
    max_memory_steps = 10 * int(tau_inf / dt_sim)
    memory_kernel_values = np.exp(-1 * np.arange(max_memory_steps) * dt_sim / tau_inf)
    cutoff_value = 0.001
    cutoff_index = np.argmax(memory_kernel_values < cutoff_value)
    if cutoff_index == 0:
        cutoff_index = max_memory_steps
    memory_kernel_values_cutoff = memory_kernel_values[:cutoff_index]

    
    pos_x = np.random.uniform(20,460, size = (N_particles, dim))/factor_divide
    vel_x = np.zeros((N_particles, dim))
    v_memory_list = np.zeros((N_steps, N_particles, dim))

    pos_x_list = np.zeros((N_steps, N_particles, dim))
    pos_x_list[0] = pos_x

    vel_x_list = np.zeros((N_steps, N_particles, dim))
    v_memory_list_total = np.zeros((N_steps, N_particles, dim))

    for i in range(1, N_steps):
        if i < cutoff_index:
            memory_effect_range = memory_kernel_values_cutoff[:i]
        else:
            memory_effect_range = memory_kernel_values_cutoff

        memory_force = np.sum(v_memory_list[i-len(memory_effect_range):i][::-1] * memory_effect_range[:, None, None] * dt_sim, axis=0)

        noise = np.random.normal(scale=noise_std, size=(N_particles, dim))

        Interaction = np.zeros((N_particles,dim))
        for l,coeff in enumerate(Inference_results[2]):
            Interaction += coeff*interaction(pos_x, vel_x)[:,l,:]

        acc = gamma*single_cell_term(pos_x, vel_x) + epsilon*boundary_term(pos_x, vel_x) + Interaction + factor * memory_force + noise

        vel_x += acc * dt_sim
        pos_x += vel_x * dt_sim

        v_memory_list[i] = vel_x

        pos_x_list[i] = pos_x
        vel_x_list[i] = vel_x
        v_memory_list_total[i] = factor * memory_force


    v_stat_list[repeat] = vel_x_list
    pos_stat_list[repeat] = pos_x_list
    

Data_sim = Multicellular_data(pos_stat_list[:,::oversample]*factor_divide, deltat, tau_inf, factor, factor_divide)
Simulation_statistics = StatisticCalculator(Data_sim, True, False, 1)
autocorrelation_results_sim_no,velocity_correlation_sim_no,distance_distribution_sim_no,velocity_pdf_sim_no,sliding_statistics_sim_no,velocity_correlation_vel_sim_no = Simulation_statistics.run_statistic_calculation(bins_r, bins_v, bins_v2, cutoff*factor_divide)


plotter = Plotter(Simulation_statistics, None, None, Simulation_statistics, Simulation_statistics, 'MCF10A', factor_divide, cutoff)
plotter.cell_color = 'dimgrey'

plt.style.use('default')

s = 14
r = 27
c = 56 

fig = plt.figure()
fig.set_figheight(1.4 * s / (c / r))
fig.set_figwidth(1.4 * s)

ax1a1 = plt.subplot2grid(shape=(r, c), loc=(0, 0), colspan=9, rowspan=5)
ax1a2 = plt.subplot2grid(shape=(r, c), loc=(5, 0), colspan=9, rowspan=5)
ax1a3 = plt.subplot2grid(shape=(r, c), loc=(10, 0), colspan=9, rowspan=5)
ax1b1 = plt.subplot2grid(shape=(r, c), loc=(0, 9), colspan=9, rowspan=5)
ax1b2 = plt.subplot2grid(shape=(r, c), loc=(5, 9), colspan=9, rowspan=5)
ax1b3 = plt.subplot2grid(shape=(r, c), loc=(10, 9), colspan=9, rowspan=5)
ax1c1 = plt.subplot2grid(shape=(r, c), loc=(0, 18), colspan=9, rowspan=5)
ax1c2 = plt.subplot2grid(shape=(r, c), loc=(5, 18), colspan=9, rowspan=5)
ax1c3 = plt.subplot2grid(shape=(r, c), loc=(10, 18), colspan=9, rowspan=5)

ax2 = plt.subplot2grid(shape=(r, c), loc=(0, 34), colspan=13, rowspan=13)

ax5 = plt.subplot2grid(shape=(r, c), loc=(18, 0), colspan=7, rowspan=7)
ax6 = plt.subplot2grid(shape=(r, c), loc=(18, 12), colspan=7, rowspan=7)
ax7 = plt.subplot2grid(shape=(r, c), loc=(18, 24), colspan=7, rowspan=7)
ax8 = plt.subplot2grid(shape=(r, c), loc=(18, 36), colspan=7, rowspan=7)
ax9 = plt.subplot2grid(shape=(r, c), loc=(18, 48), colspan=7, rowspan=7)

x = np.linspace(-100,100,100)/factor_divide
y = np.linspace(-100,100,100)/factor_divide
z = np.linspace(-50,50,50)/factor_divide    
X, Y, Z = np.meshgrid(x, y, z, indexing='ij')    
F = sum(c * f(X, Y, Z) for f, c in zip(kernels, average_coefficients))*factor_divide
z_val = 0/factor_divide  
z_idx = np.argmin(np.abs(z - z_val))
F_slice = F[:, :, z_idx]
F_slice = F_slice.T
z_min = np.min(Z)
z_max = np.max(Z)
limit = 100

c = ax2.imshow(F_slice, aspect='auto', cmap='coolwarm', extent=(x.min()*factor_divide, x.max()*factor_divide, y.min()*factor_divide, y.max()*factor_divide), origin='lower', vmin=-limit, vmax=limit)
ax2.tick_params(labelsize=20, length=10, width=1.5)
ax2.hlines(0, -100, 100, color="grey")
ax2.vlines(0, -100, 100, color="grey")
ax2.set_xlim(min(x)*factor_divide, max(x)*factor_divide)
ax2.set_ylim(min(y)*factor_divide, max(y)*factor_divide)
ax2.set_xlabel('$r_{ij}$', fontsize = 30)
ax2.set_ylabel('$v_{ij}$', fontsize = 30)
ax2.spines['top'].set_linewidth(1.5)
ax2.spines['bottom'].set_linewidth(1.5)
ax2.spines['left'].set_linewidth(1.5)
ax2.spines['right'].set_linewidth(1.5)
cbaxes = fig.add_axes([0.85, 0.42, 0.02, 0.1])
box = ax2.get_position()
box.x0 = box.x1 + 0.02
box.x1 = box.x1 + 0.07
box.y1 = box.y1
box.y0 = box.y0 
cbaxes.set_position(box)  
cbar = plt.colorbar(c, ticks = [-limit, 0 , limit], cax = cbaxes)
cbar.ax.tick_params(labelsize= 20, length = 10, width = 1.5)
cbar.set_label(r"$ G(r_{ij}, v_{ij}, v_i)$", fontsize = 30)
cbar.outline.set_linewidth(1.5)

plotter.plot_data_trajectories([ax1a1, ax1a2, ax1a3, ax1b1, ax1b2, ax1b3, ax1c1, ax1c2, ax1c3], plotter.time_exp_list, plotter.Data_array, plotter.cell_type, plotter.cell_color)
plotter.plot_velocity_pdf(ax5, plotter.velocity_pdf, plotter.cell_type, plotter.cell_color)
plotter.plot_auto_correlation(ax6, plotter.autocorrelation_results, plotter.cell_type, plotter.cell_color, ylabel = '$\\Phi(t)/\\Phi(0)$', ylim=(np.e**-3, 1), xlim=(0, 3))
plotter.plot_velocity_correlation_vs_distance(ax7, plotter.velocity_correlation, plotter.cell_type, plotter.cell_color)
plotter.plot_distance_distribution(ax8, plotter.distance_distribution, plotter.cell_type, plotter.cell_color)
plotter.plot_sliding_statistics(ax9, plotter.sliding_statistics, plotter.cell_type, plotter.cell_color, x = 0.5)

plt.show()