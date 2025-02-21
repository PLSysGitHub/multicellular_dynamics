import os
import sys
import time
import time

base_path_bram = "/Users/bramhoogland/Documents/PhD/MulticellularDynamics/" #change this path. DO NOT put your working directory inside the git repository
base_path_tom = "/Users/tom/Dropbox/PhD_code/Multicellular_dynamics/"
base_path = base_path_bram

os.chdir(base_path)
path_to_rep =  base_path + 'multicellular_dynamics/Inference'
sys.path.append(path_to_rep)
path_to_ULI = base_path + 'multicellular_dynamics/Inference/SIFI_markov_memory_v0.3.1/'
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
import warnings
import numpy as np
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

inference_ID = 'inference_results_single'


inference_results_directory = "inference_results" 
mkdir(inference_results_directory)

inferred_model_directory = "inference_results/inferred_models_"+inference_ID 
mkdir(inferred_model_directory)

predicted_statistics_directory = "inference_results/predicted_statistics_"+inference_ID 
mkdir(predicted_statistics_directory)

plot_results_directory = "inference_results/plot_results_"+inference_ID 
mkdir(plot_results_directory)

evaluation_directory = "inference_results/evaluation_results_"+inference_ID 
mkdir(evaluation_directory)


mode_calculate_experimental_statistics = True
mode_infer = True
mode_simulate = True
mode_plot = True
mode_evaluate = True

#############################################################################################################################
#                                                   Set Parameters 
#############################################################################################################################

single_cell_order = 1
cell_type = 'MCF10A'
force_type = "g(dx,dv)_poly"
dim = 1
factor_divide = 1

N_particles = 4
oversample = 30
repeats = 3

bootstrapp = False
N_boot = 1

percentile = 95
decay = 5
order = 1
N_exp = 4



#basis_type = 'constant_noise_dx'
basis_type = 'twocell_noint'


kernels_noise = []

r0 = np.array([5,15,25,35])/factor_divide

def kernel_function_poly_dx_noise(r0):
    return lambda r: np.exp(-(np.abs(r) / r0))

for i in range(len(r0)):
    kernels_noise.append(kernel_function_poly_dx_noise(r0[i]))
    
noise_funcs = SIFI_bases.velocity_symmetric_1D_first_order_noise()

#noise_funcs = SIFI_bases.twocell_general_basis_dx_noise(kernels_noise, 1)
noise_basis = { 'type' : basis_type, 'dim' : dim, 'functions': noise_funcs}
#noise_basis = { 'type' : basis_type, 'dim' : dim, 'functions': noise_funcs}

#noise_basis = None



exponentials = {1: np.array([15])/factor_divide,
                2: np.array([10,25])/factor_divide,
                3: np.array([5,15,25])/factor_divide,
                4: np.array([5,15,25,35])/factor_divide,
                5: np.array([5,15,25,35,45])/factor_divide,
                6: np.array([5,15,25,35,45,55])/factor_divide}

r0s = exponentials[N_exp]

start = time.time()

#############################################################################################################################
#                                           Data loading and processing
#############################################################################################################################

data_path = f"experimental_data/lanes_{cell_type}/Data_full.npy"
Data_full_exp = np.load(data_path)
deltat_exp = 1/6
N_part = Data_full_exp.shape[0]
timesteps = Data_full_exp.shape[1]
max_number_of_cells = Data_full_exp.shape[2]
tau_inf = 0.5
factor = 2.5
rate = 0.018

Data_exp = Multicellular_data(Data_full_exp, deltat_exp, tau_inf, factor, factor_divide)
processed_ULI_data, processed_ULI_data_mem, T_data, boundary_centre, processed_data_mem_zero, v0 = Data_exp.convert_data_to_ULI(percentile)

#############################################################################################################################
#                                           Calculating experimental statistics
#############################################################################################################################

thresh_distance = 50
n_cluster_thresh = 4
thresh_flocking = 0.5
thresh_vel = 10
dT = 5
bins_v = np.arange(0, 110, 10)
bins_v2 = np.arange(0, 110, 5)
bins_r = np.arange(0, 168, 12)
cutoff = v0

if mode_calculate_experimental_statistics:
    
    Experimental_statistics = StatisticCalculator(Data_exp, True, bootstrapp, N_boot)
    autocorrelation_results,velocity_correlation,distance_distribution,velocity_pdf,sliding_statistics,behavior_stats = Experimental_statistics.run_statistic_calculation(bins_r, bins_v, bins_v2, cutoff, thresh_distance, n_cluster_thresh, dT, thresh_flocking, thresh_vel)
        
    experimental_stats_directory = 'inference_results/experimental_statistics'
    mkdir(experimental_stats_directory)
    
    f = open(experimental_stats_directory+'/'+f'Experimental_statistics_cell_type_{cell_type}_v0_{v0}.pickle','wb')
    pickle.dump([autocorrelation_results,velocity_correlation,distance_distribution,velocity_pdf,sliding_statistics,behavior_stats], f)
    f.close()


#############################################################################################################################
#                                               Inference and Simulation
#############################################################################################################################


def kernel_function_poly_dx(r0,exponents):
    return lambda r: np.exp(-(np.abs(r) / r0))*np.power(r, exponents[0])

def kernel_function_poly_v(r0,exponents):
    return lambda r, v: np.exp(-(np.abs(r) / r0))*np.power(v, exponents[0])

def kernel_function_poly_dx_dv(r0,exponents):
    return lambda r, vij: np.exp(-(np.abs(r) / r0))*np.power(r, exponents[1])*np.power(vij, exponents[0])

def kernel_function_poly_dx_vi(r0,exponents):
    return lambda r, v: np.exp(-(np.abs(r) / r0))*np.power(r, exponents[1])*np.power(v, exponents[0])

def kernel_function_poly_dv_vi(r0,exponents):
    return lambda r, vij, v: np.exp(-(np.abs(r) / r0))*np.power(v, exponents[0])*np.power(vij, exponents[1])

def kernel_function_poly_dx_dv_vi(r0,exponents):
    return lambda r, vij, v: np.exp(-(np.abs(r) / r0))*np.power(v, exponents[0])*np.power(r, exponents[2])*np.power(vij, exponents[1])
 
all_kernel_functions = [kernel_function_poly_dx, kernel_function_poly_v, kernel_function_poly_dx_dv, kernel_function_poly_dx_vi, kernel_function_poly_dv_vi, kernel_function_poly_dx_dv_vi]
 

identifyer = f'cell_type={cell_type}_force_type={force_type}_order={order}_N_exp={N_exp}_v0_{v0}_tau_{tau_inf}_beta_{factor}'

 

def compute_kernels(force_type, all_terms, all_kernel_functions):
    
    if force_type == "g(dx,vij,vj)_poly":
        function = all_kernel_functions[5]
    elif force_type == "g(dx,vij,vi)_poly":
        function = all_kernel_functions[5]
    elif force_type == "g(vij,vj)_poly":
        function = all_kernel_functions[4]
    elif force_type == "g(vij,vi)_poly":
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

if force_type == "g(dx,vij,vj)_poly":
    basis_type = 'twocell_general_basis_dx_dv_vj'
    all_term = [[(i,j,k),r0] for i in range(order+1) for j in range(order+1) for k in range(order+1) for r0 in r0s if (i+j+k) in list(np.arange(1,order+1,2)) and k in (0,1)]
elif force_type == "g(dx,vij,vi)_poly":
    basis_type = 'twocell_general_basis_dx_dv_vi'
    all_terms = [[(i,j,k),r0] for i in range(order+1) for j in range(order+1) for k in range(order+1) for r0 in r0s if (i+j+k) in list(np.arange(1,order+1,2)) and k in (0,1)]
elif force_type == "g(vij,vj)_poly":
    basis_type = 'twocell_general_basis_dv_vj'
    all_terms = [[(i,j),r0] for i in range(order+1) for j in range(order+1) for r0 in r0s if (i+j) in list(np.arange(1,order+1,2))]
elif force_type == "g(vij,vi)_poly":
    basis_type = 'twocell_general_basis_dv_vi'
    all_terms = [[(i,j),r0] for i in range(order+1) for j in range(order+1) for r0 in r0s if (i+j) in list(np.arange(1,order+1,2))]
elif force_type == "g(dx,vj)_poly":
    basis_type = 'twocell_general_basis_dx_vj'
    all_terms = [[(i,k),r0] for i in range(order+1) for k in range(order+1) for r0 in r0s if (i+k) in list(np.arange(1,order+1,2)) and k in (0,1)]
elif force_type == "g(dx,vi)_poly":
    basis_type = 'twocell_general_basis_dx_vi'
    all_terms = [[(i,k),r0] for i in range(order+1) for k in range(order+1) for r0 in r0s if (i+k) in list(np.arange(1,order+1,2)) and k in (0,1)]
elif force_type == "g(dx,dv)_poly":
    basis_type = 'twocell_general_basis_dx_dv'
    all_terms = [[(i,k),r0] for i in range(order+1) for k in range(order+1) for r0 in r0s if (i+k) in list(np.arange(1,order+1,2)) and k in (0,1)]
elif force_type == "g(dv)_poly":
    basis_type = 'twocell_general_basis_dv'
    all_terms = [[(i,),r0] for i in range(order+1) for r0 in r0s if i in list(np.arange(1,order+1,2))]
elif force_type == "g(vi)_poly":
    basis_type = 'twocell_general_basis_vi'
    all_terms = [[(i,),r0] for i in range(order+1) for r0 in r0s if i in list(np.arange(1,order+1,2))]
elif force_type == "g(vj)_poly":
    basis_type = 'twocell_general_basis_vj'
    all_terms = [[(i,),r0] for i in range(order+1) for r0 in r0s if i in list(np.arange(1,order+1,2))]
elif force_type == "g(dx)_poly":
    basis_type = 'twocell_general_basis_dx'
    all_terms = [[(i,),r0] for i in range(order+1) for r0 in r0s if i in list(np.arange(1,order+1,2)) and i in (0,1)]
    print(all_terms)
    
    
kernels_1 = []
kernels_2 = compute_kernels(force_type, all_terms, all_kernel_functions)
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


if mode_infer:
    
    Inference = InferencePerformer(Data_exp, basis, single_cell_order, dim, bootstrapped = bootstrapp, memory = True, noise_basis=noise_basis)
    
    # Inference of dynamics
    Inference.perform_inference()
    coef_kernel2, coef_kernel1, boundary_coef, single_cell_coef, D_coef, D_average = Inference.coef_kernel2, Inference.coef_kernel1, Inference.boundary_coef, Inference.single_cell_coef, Inference.D_coefficients, Inference.D_average

    inference_results = Inference.inference_results
    
    #save inference results
    f = open(inferred_model_directory + '/' + identifyer +".pickle",'wb')
    pickle.dump(inference_results, f)
    f.close()
    

if noise_basis is not None:
    # Define r range for plotting
    r = np.linspace(0, 100, 1000)  # Updated range to 400
    
    kernel_noise_tot = [lambda r: np.ones_like(r)]
    kernel_noise_tot += kernels_noise
    
    # Compute the total sum of the kernels
    total_sum = np.zeros_like(r)
    for coef, kernel in zip(D_coef[0][0], kernel_noise_tot):
        total_sum += coef * kernel(r)
    
    # Compute sqrt(2 * total_sum)
    result = np.sqrt(2 * total_sum)
    
    plt.style.use("dark_background")
    
    plt.figure(figsize=(3, 2), dpi = 300)
    plt.plot(r, result, label='g(|dx|)')
    plt.hlines(np.sqrt(2 * D_average), r[0],r[-1], label='Constant Noise', color = "white", ls = "--")
    plt.xlabel('$\Delta x$')
    plt.ylabel(r'$\sigma$')
    plt.xlim(0,200)
    plt.ylim(0,100)
    plt.legend(frameon=False)
    plt.show()
        

if noise_basis is not None:
    # Define r range for plotting
    v = np.linspace(0,100,100)
    
    total_sum = D_coef[0][0][0] + D_coef[0][0][1]*v
    
    # Compute sqrt(2 * total_sum)
    result = np.sqrt(2 * total_sum)
    
    plt.style.use("dark_background")
    
    plt.figure(figsize=(3, 2), dpi = 300)
    plt.plot(v, result, label='g(|v|)')
    plt.hlines(np.sqrt(2 * D_average), v[0],v[-1], label='Constant Noise', color = "white", ls = "--")
    plt.xlabel('$\Delta x$')
    plt.ylabel(r'$\sigma$')
    plt.xlim(0,100)
    plt.ylim(0,100)
    plt.legend(frameon=False)
    plt.show()
        
        
if mode_simulate:
    
    # Simulation of inferred dynamics
    Data_array_sim, time_sim, time_sim_oversampled = Inference.perform_simulations(N_particles, oversample, repeats, factor_divide, rate)
    Data_array_sim_oversampled = Data_array_sim[:,::oversample]*factor_divide
    
    Data_sim = Multicellular_data(Data_array_sim_oversampled, Inference.dt_sim*oversample, tau_inf, factor, factor_divide)
    
    # Calculation of predicted statistics
    Simulation_statistics = StatisticCalculator(Data_sim, True, bootstrapp, N_boot)
    autocorrelation_results_sim,velocity_correlation_sim,distance_distribution_sim,velocity_pdf_sim,sliding_statistics_sim,behavior_stats_sim = Simulation_statistics.run_statistic_calculation(bins_r, bins_v, bins_v2, cutoff, thresh_distance, n_cluster_thresh, dT, thresh_flocking, thresh_vel)
    
    #save simulated statistics
    f = open(predicted_statistics_directory + '/Stats_inferred_' + identifyer +".pickle",'wb')
    pickle.dump(Simulation_statistics, f)
    f.close()
    
    

#############################################################################################################################
#                                                   Plotting the summary figure
#############################################################################################################################

if mode_plot:
    
    plotter = Plotter(Experimental_statistics, basis, inference_results, Simulation_statistics, cell_type, factor_divide, v0, x_lim = 100)
    
    save_path = plot_results_directory + f'/{cell_type}/{force_type}/order_{order}'
    mkdir(save_path)
    
    plotter.plot_summary_fig(force_type, save_path+f'/summary_fig_v0_{v0}_tau_{tau_inf}_beta_{factor}_N_{N_exp}.png', show = True)

#############################################################################################################################
#                                                            Evaluation
#############################################################################################################################

if mode_evaluate:
    
    # Initialize the Evaluate class
    evaluation = Evaluate(Experimental_statistics, Simulation_statistics, save_path)
    
    # Perform the evaluation
    evaluation.evaluate(print_results = False, title = f'/evaluation_v0_{v0}_tau_{tau_inf}_beta_{factor}_N_{N_exp}.png')
    R2_dic = evaluation.r2_results
    
    f = open(evaluation_directory + '/evaluation_' + identifyer +".pickle",'wb')
    pickle.dump(R2_dic, f)
    f.close()

end = time.time()

print(end-start)