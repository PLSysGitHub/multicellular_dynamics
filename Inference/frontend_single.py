import os
import sys
import time

base_path_bram = "/Users/bramhoogland/Documents/GitHub/multicellular_dynamics2/" #change this path. DO NOT put your working directory inside the git repository
base_path_tom = "C:/Users/tombr/Dropbox/PhD_code/Multicellular_dynamics/"
base_path = base_path_tom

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

inference_ID = 'dome_extended_detailed_compr_cutoff'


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
force_type = "g(dv)_poly"
dim = 1
factor_divide = 500

N_particles = 7
oversample = 30
repeats = 3

bootstrapp = False
N_boot = 2

percentile = 99
decay = 5
order = 1
N_exp = 1


exponentials = {1: np.array([25])/factor_divide,
                2: np.array([15,45])/factor_divide,
                3: np.array([15,25,45])/factor_divide,
                4: np.array([5,15,25,45])/factor_divide,
                5: np.array([5,15,25,45,55])/factor_divide,
                6: np.array([5,15,25,45,55,65])/factor_divide}

r0s = exponentials[N_exp]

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
factor = 1.5

Data_exp = Multicellular_data(Data_full_exp, deltat_exp, tau_inf, factor, factor_divide)
processed_ULI_data, processed_ULI_data_mem, T_data, boundary_centre, processed_data_mem_zero, v0 = Data_exp.convert_data_to_ULI(percentile)

#############################################################################################################################
#                                           Calculating experimental statistics
#############################################################################################################################

if mode_calculate_experimental_statistics:
    
    Experimental_statistics = StatisticCalculator(Data_exp, True, bootstrapp, N_boot)
    bins_v = np.arange(0, 110, 10)
    bins_v2 = np.arange(0, 110, 5)
    bins_r = np.arange(0, 110, 10)
    cutoff = v0
    autocorrelation_results,velocity_correlation,distance_distribution,velocity_pdf,sliding_statistics,velocity_correlation_vel = Experimental_statistics.run_statistic_calculation(bins_r, bins_v, bins_v2, cutoff)
    
    experimental_stats_directory = 'inference_results/experimental_statistics'
    mkdir(experimental_stats_directory)
    
    f = open(experimental_stats_directory+'/'+f'Experimental_statistics_cell_type_{cell_type}_v0_{v0}.pickle','wb')
    pickle.dump([autocorrelation_results,velocity_correlation,distance_distribution,velocity_pdf,sliding_statistics,velocity_correlation_vel], f)
    f.close()


#############################################################################################################################
#                                               Inference and Simulation
#############################################################################################################################


def kernel_function_poly_dx(r0,exponents):
    return lambda r: np.exp(-(np.abs(r) / r0))*np.power(r, exponents[0])

def kernel_function_poly_v(r0,exponents):
    return lambda r, v: np.exp(-(np.abs(r) / r0))*np.power(v, exponents[0])

def kernel_function_poly_dx_dv(r0,v0,decay,exponents):
    return lambda r, vij: np.exp(-(np.abs(r) / r0))*np.power(r, exponents[1])*np.power(vij, exponents[0])

def kernel_function_poly_dx_vi(r0,v0,decay,exponents):
    return lambda r, v: np.exp(-(np.abs(r) / r0))*np.power(r, exponents[1])*np.power(v, exponents[0])

def kernel_function_poly_dx_dv_vi(r0,v0,decay,exponents):
    return lambda r, vij, v: np.exp(-(np.abs(r) / r0))*np.power(v, exponents[0])*np.power(r, exponents[2])*np.power(vij, exponents[1])
 

identifyer = f'cell_type={cell_type}_force_type={force_type}_order={order}_N_exp={N_exp}_v0_{v0}_tau_{tau_inf}_beta_{factor}'

 
if force_type == "g(dx,vij,vj)_poly":
    all_exponents = [(i,j,k) for i in range(order+1) for j in range(order+1) for k in range(order+1) if (i+j+k) in list(np.arange(1,order+1,2))]
    N = len(all_exponents)
    kernels_1 = []
    kernels_2 = []
    for n in np.arange(N):
        for r0 in r0s:
            kernels_2.append(kernel_function_poly_dx_dv_vi(r0,v0,decay,all_exponents[n]))
    basis = {
         'type': 'twocell_general_basis_dx_dv_vj',
         'dim': dim,
         'functions_single': SIFI_bases.velocity_symmetric_1D_gen_order(single_cell_order),
         'boundary': SIFI_bases.boundary_basis(1, 21, boundary_centre/factor_divide),
         'kernels_cohesion': kernels_1,
         'kernels_alignment': kernels_2,
         'cutoff': v0/factor_divide,
         'decay': decay/factor_divide
    }
    
elif force_type == "g(dx,vij,vi)_poly":
    all_exponents = [(i,j,k) for i in range(order+1) for j in range(order+1) for k in range(order+1) if (i+j+k) in list(np.arange(1,order+1,2))]
    N = len(all_exponents)
    kernels_1 = []
    kernels_2 = []
    for n in np.arange(N):
        for r0 in r0s:
            kernels_2.append(kernel_function_poly_dx_dv_vi(r0,v0,decay,all_exponents[n]))
    basis = {
         'type': 'twocell_general_basis_dx_dv_vi',
         'dim': dim,
         'functions_single': SIFI_bases.velocity_symmetric_1D_gen_order(single_cell_order),
         'boundary': SIFI_bases.boundary_basis(1, 21, boundary_centre/factor_divide),
         'kernels_cohesion': kernels_1,
         'kernels_alignment': kernels_2,
         'cutoff': v0/factor_divide,
         'decay': decay/factor_divide
    }

elif force_type == "g(dx,vj)_poly":
    all_exponents = [(i,j) for i in range(order+1) for j in range(order+1) if (i+j) in list(np.arange(1,order+1,2))]
    N = len(all_exponents)
    kernels_1 = []
    kernels_2 = []
    for n in np.arange(N):
        for r0 in r0s:
            kernels_2.append(kernel_function_poly_dx_vi(r0,v0,decay,all_exponents[n]))
    basis = {
         'type': 'twocell_general_basis_dx_vj',
         'dim': dim,
         'functions_single': SIFI_bases.velocity_symmetric_1D_gen_order(single_cell_order),
         'boundary': SIFI_bases.boundary_basis(1, 21, boundary_centre/factor_divide),
         'kernels_cohesion': kernels_1,
         'kernels_alignment': kernels_2,
         'cutoff': v0/factor_divide,
         'decay': decay/factor_divide
        }
    
elif force_type == "g(dx,vi)_poly":
    all_exponents = [(i,j) for i in range(order+1) for j in range(order+1) if (i+j) in list(np.arange(1,order+1,2))]
    N = len(all_exponents)
    kernels_1 = []
    kernels_2 = []
    for n in np.arange(N):
        for r0 in r0s:
            kernels_2.append(kernel_function_poly_dx_vi(r0,v0,decay,all_exponents[n]))
    basis = {
         'type': 'twocell_general_basis_dx_vi',
         'dim': dim,
         'functions_single': SIFI_bases.velocity_symmetric_1D_gen_order(single_cell_order),
         'boundary': SIFI_bases.boundary_basis(1, 21, boundary_centre/factor_divide),
         'kernels_cohesion': kernels_1,
         'kernels_alignment': kernels_2,
         'cutoff': v0/factor_divide,
         'decay': decay/factor_divide
        }
    
elif force_type == "g(dx,dv)_poly":
    all_exponents = [(i,j) for i in range(order+1) for j in range(order+1) if (i+j) in list(np.arange(1,order+1,2))]
    N = len(all_exponents)
    kernels_1 = []
    kernels_2 = []
    for n in np.arange(N):
        for r0 in r0s:
            kernels_2.append(kernel_function_poly_dx_dv(r0,v0,decay,all_exponents[n]))
    basis = {
         'type': 'twocell_general_basis_dx_dv',
         'dim': dim,
         'functions_single': SIFI_bases.velocity_symmetric_1D_gen_order(single_cell_order),
         'boundary': SIFI_bases.boundary_basis(1, 21, boundary_centre/factor_divide),
         'kernels_cohesion': kernels_1,
         'kernels_alignment': kernels_2,
         'cutoff': v0/factor_divide,
         'decay': decay/factor_divide
        }
            
elif force_type == "g(dv)_poly":
    all_exponents = [(i,) for i in range(order+1) if i in list(np.arange(1,order+1,2))]
    N = len(all_exponents)
    kernels_1 = []
    kernels_2 = []
    for n in np.arange(N):
        for r0 in r0s:
            kernels_2.append(kernel_function_poly_v(r0,all_exponents[n]))
    basis = {
         'type': 'twocell_general_basis_dv',
         'dim': dim,
         'functions_single': SIFI_bases.velocity_symmetric_1D_gen_order(single_cell_order),
         'boundary': SIFI_bases.boundary_basis(1, 21, boundary_centre/factor_divide),
         'kernels_cohesion': kernels_1,
         'kernels_alignment': kernels_2,
         'cutoff': v0/factor_divide,
         'decay': decay/factor_divide
        }
    
elif force_type == "g(vi)_poly":
    all_exponents = [(i,) for i in range(order+1) if i in list(np.arange(1,order+1,2))]
    N = len(all_exponents)
    kernels_1 = []
    kernels_2 = []
    for n in np.arange(N):
        for r0 in r0s:
            kernels_2.append(kernel_function_poly_v(r0,all_exponents[n]))
    basis = {
         'type': 'twocell_general_basis_vi',
         'dim': dim,
         'functions_single': SIFI_bases.velocity_symmetric_1D_gen_order(single_cell_order),
         'boundary': SIFI_bases.boundary_basis(1, 21, boundary_centre/factor_divide),
         'kernels_cohesion': kernels_1,
         'kernels_alignment': kernels_2,
         'cutoff': v0/factor_divide,
         'decay': decay/factor_divide
        }
    
elif force_type == "g(vj)_poly":
    all_exponents = [(i,) for i in range(order+1) if i in list(np.arange(1,order+1,2))]
    N = len(all_exponents)
    kernels_1 = []
    kernels_2 = []
    for n in np.arange(N):
        for r0 in r0s:
            kernels_2.append(kernel_function_poly_v(r0,all_exponents[n]))
    basis = {
         'type': 'twocell_general_basis_vj',
         'dim': dim,
         'functions_single': SIFI_bases.velocity_symmetric_1D_gen_order(single_cell_order),
         'boundary': SIFI_bases.boundary_basis(1, 21, boundary_centre/factor_divide),
         'kernels_cohesion': kernels_1,
         'kernels_alignment': kernels_2,
         'cutoff': v0/factor_divide,
         'decay': decay/factor_divide
        }
    
elif force_type == "g(dx)_poly":
    all_exponents = [(i,) for i in range(order+1) if i in list(np.arange(1,order+1,2))]
    N = len(all_exponents)
    kernels_1 = []
    kernels_2 = []
    for n in np.arange(N):
        for r0 in r0s:
            kernels_2.append(kernel_function_poly_dx(r0,all_exponents[n]))
    basis = {
         'type': 'twocell_general_basis_dx',
         'dim': dim,
         'functions_single': SIFI_bases.velocity_symmetric_1D_gen_order(single_cell_order),
         'boundary': SIFI_bases.boundary_basis(1, 21, boundary_centre/factor_divide),
         'kernels_cohesion': kernels_1,
         'kernels_alignment': kernels_2,
         'cutoff': v0/factor_divide,
         'decay': decay/factor_divide
        }

if mode_infer:
    
    Inference = InferencePerformer(Data_exp, basis, single_cell_order, dim, bootstrapped = bootstrapp)
    
    # Inference of dynamics
    Inference.perform_inference()
    coef_kernel2, coef_kernel1, boundary_coef, single_cell_coef = Inference.coef_kernel2, Inference.coef_kernel1, Inference.boundary_coef, Inference.single_cell_coef
    coef_kernel2_mem, coef_kernel1_mem, boundary_coef_mem, single_cell_coef_mem = Inference.coef_kernel2_mem, Inference.coef_kernel1_mem, Inference.boundary_coef_mem, Inference.single_cell_coef_mem
    inference_results = Inference.inference_results
    
    #save inference results
    f = open(inferred_model_directory + '/' + identifyer +".pickle",'wb')
    pickle.dump(inference_results, f)
    f.close()
    
if mode_simulate:
    
    # Simulation of inferred dynamics
    Data_array_sim_no, Data_array_sim_mem, time_sim, time_sim_oversampled = Inference.perform_simulations(N_particles, oversample, repeats, factor_divide)
    Data_array_sim_no_oversampled = Data_array_sim_no[:,::oversample]*factor_divide
    Data_array_sim_mem_oversampled = Data_array_sim_mem[:,::oversample]*factor_divide
    
    Data_sim_no = Multicellular_data(Data_array_sim_no_oversampled, Inference.dt_sim*oversample, tau_inf, factor, factor_divide)
    Data_sim_mem = Multicellular_data(Data_array_sim_mem_oversampled, Inference.dt_sim*oversample, tau_inf, factor, factor_divide)
    
    # Calculation of predicted statistics
    Simulation_statistics_no = StatisticCalculator(Data_sim_no, True, bootstrapp, N_boot)
    autocorrelation_results_sim_no,velocity_correlation_sim_no,distance_distribution_sim_no,velocity_pdf_sim_no,sliding_statistics_sim_no,velocity_correlation_vel_sim_no = Simulation_statistics_no.run_statistic_calculation(bins_r, bins_v, bins_v2, cutoff)
    
    Simulation_statistics_mem = StatisticCalculator(Data_sim_mem, True, bootstrapp, N_boot)
    autocorrelation_results_sim_mem,velocity_correlation_sim_mem,distance_distribution_sim_mem,velocity_pdf_sim_mem,sliding_statistics_sim_mem,velocity_correlation_vel_sim_mem = Simulation_statistics_mem.run_statistic_calculation(bins_r, bins_v, bins_v2, cutoff)
    
    #save simulated statistics
    f = open(predicted_statistics_directory + '/Stats_inferred_no_' + identifyer +".pickle",'wb')
    pickle.dump(Simulation_statistics_no, f)
    f.close()
    
    f = open(predicted_statistics_directory + '/Stats_inferred_mem_' + identifyer +".pickle",'wb')
    pickle.dump(Simulation_statistics_mem, f)
    f.close()
    

#############################################################################################################################
#                                                   Plotting the summary figure
#############################################################################################################################

if mode_plot:
    
    plotter = Plotter(Experimental_statistics, basis, inference_results, Simulation_statistics_no, Simulation_statistics_mem, cell_type, factor_divide, v0)
    
    save_path = plot_results_directory + f'/{cell_type}/{force_type}/order_{order}'
    mkdir(save_path)
    
    plotter.plot_summary_fig(force_type, save_path+f'/summary_fig_v0_{v0}_tau_{tau_inf}_beta_{factor}_N_{N_exp}.png', show = True)

#############################################################################################################################
#                                                            Evaluation
#############################################################################################################################

if mode_evaluate:
    
    # Initialize the Evaluate class
    evaluation = Evaluate(Experimental_statistics, Simulation_statistics_no, Simulation_statistics_mem, save_path)
    
    # Perform the evaluation
    evaluation.evaluate(print_results = False, title = f'/evaluation_v0_{v0}_tau_{tau_inf}_beta_{factor}_N_{N_exp}.png')
    R2_dic = evaluation.r2_results
    
    f = open(evaluation_directory + '/evaluation_' + identifyer +".pickle",'wb')
    pickle.dump(R2_dic, f)
    f.close()
