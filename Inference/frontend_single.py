import os
import sys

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



#############################################################################################################################
#                                                   Set Parameters 
#############################################################################################################################

single_cell_order = 1
force_type = "g(dx,vij,vi)_poly"
cell_type = 'MCF10A'    
dim = 1

N_particles = 7
oversample = 20
repeats = 30


#############################################################################################################################
#                                           Data loading and processing
#############################################################################################################################

data_path = base_path + f"experimental_data/lanes_{cell_type}/Data_full.npy"
Data_full_exp = np.load(data_path)
deltat_exp = 1/6
N_part = Data_full_exp.shape[0]
timesteps = Data_full_exp.shape[1]
max_number_of_cells = Data_full_exp.shape[2]
tau_inf = 0.5
factor = 1.5

Data_exp = Multicellular_data(Data_full_exp, deltat_exp, tau_inf, factor)
Velocities_full_exp = Data_exp.Velocity_array
processed_ULI_data, processed_ULI_data_mem, T_data, boundary_centre, processed_data_mem_zero = Data_exp.convert_data_to_ULI()

#############################################################################################################################
#                                           Calculating experimental statistics
#############################################################################################################################

Experimental_statistics = StatisticCalculator(Data_exp)

print("Calculating the velocity autocorrelations")
autocorrelation_results = Experimental_statistics.velocity_autocorrelation()

print("Calculating the velocity correlations")
bins_vel_corr = np.arange(0, 110, 10)
velocity_correlation = Experimental_statistics.calculate_velocity_correlation_vs_distance(bins_vel_corr)

print("Calculating the distance distribution")
bins_dis = np.arange(0, 110, 10) 
distance_distribution = Experimental_statistics.calculate_distance_distribution(bins_dis)

print("Calculating the velocity distribution")
bins_vel = np.arange(0, 110, 5)
velocity_pdf = Experimental_statistics.calculate_velocity_pdf(bins_vel)

print("Calculating the sliding statistics")
sliding_statistics = Experimental_statistics.calculate_sliding_statistics(distance_threshold=30)


#############################################################################################################################
#                                               Inference and Simulation
#############################################################################################################################


def kernel_function_1(r0, sigma):
    return lambda r: np.exp(-(r - r0) ** 2 / (2 * sigma))

def kernel_function_2(r0):
    return lambda r: np.exp(-(np.abs(r) / r0))

def kernel_function(r0, v0, sigma_r, sigma_v):
    return lambda r, v: np.exp((-(r - r0) ** 2) / (2 * sigma_r) - ((v - v0) ** 2) / (2 * sigma_v))

def kernel_function_3d(r0, vij0, vi0, sigma_r, sigma_vij, sigma_vi):
    return lambda r, vij, vi: np.exp((-(r - r0) ** 2) / (2 * sigma_r) - ((vij - vij0) ** 2) / (2 * sigma_vij)- ((vi - vi0) ** 2) / (2 * sigma_vi))

def kernel_function_poly2(r0,vij0,exponents):
    return lambda r, vij: np.exp(-(np.abs(r) / r0))*np.exp(-(np.abs(vij) / vij0))*np.power(r, exponents[1])*np.power(vij, exponents[0])

def kernel_function_poly3(r0,vij0,v0,exponents):
    return lambda r, vij, v: np.exp(-(np.abs(r) / r0))*np.exp(-(np.abs(vij) / vij0))*np.power(v, exponents[0])*np.power(r, exponents[2])*np.power(vij, exponents[1])
  
   
if force_type == "g(r)r+h(r)dv":
    
    N = 6
    
    print(f"Inferring {cell_type} with {force_type} and single cell term of order {single_cell_order} with {N} number of basis functions")
          
    xmax_inference = 80
    linspaced_values = np.linspace(1, xmax_inference, N)
    kernels_1 = [kernel_function_2(r0) for r0 in linspaced_values]
    kernels_2 = [kernel_function_2(r0) for r0 in linspaced_values]
    basis = {
        'type': 'twocell_cohesion_allignment_boundary',
        'dim': dim,
        'functions_single': SIFI_bases.velocity_symmetric_1D_gen_order(single_cell_order),
        'boundary': SIFI_bases.boundary_basis(1, 41, boundary_centre),
        'kernels_cohesion': kernels_1,
        'kernels_alignment': kernels_2
    }

elif force_type == "g(r)r+h(r,dv)dv":

    size = 20
    N = 6
    Npts_1 = 12
    
    print(f"Inferring {cell_type} with {force_type} and single cell term of order {single_cell_order} with {N} number of basis functions")
      
    linspaced_values = np.linspace(1, 80, Npts_1)
    kernels_1 = [kernel_function_2(r0) for r0 in linspaced_values]
    xmax = 3 * size
    vmax = 5 * size
    sigma = size * size / N
    r0_list = np.linspace(0, xmax, N)
    r_sigma_list = np.ones(N) * sigma
    v0_list = np.linspace(0, vmax, N)
    v_sigma_list = np.ones(N) * sigma
    kernels_2 = [kernel_function(r0, v0, sigma_r, sigma_v) for r0, sigma_r in zip(r0_list, r_sigma_list) for v0, sigma_v in zip(v0_list, v_sigma_list)]
    basis = {
        'type': 'twocell_cohesion_allignment_basis_vij_extended',
        'dim': dim,
        'functions_single': SIFI_bases.velocity_symmetric_1D_gen_order(single_cell_order),
        'boundary': SIFI_bases.boundary_basis(1, 41, boundary_centre),
        'kernels_cohesion': kernels_1,
        'kernels_alignment': kernels_2
        }

elif force_type == "g(dx,dv)":
    
    size = 40
    N = 5
    
    print(f"Inferring {cell_type} with {force_type} and single cell term of order {single_cell_order} with {N} number of basis functions")
      
    size = 40
    xmax = 1.5 * size
    vmax = 2.5 * size
    sigma = size * size / N
    r0_list = np.linspace(-xmax, xmax, N)
    r_sigma_list = np.ones(N) * sigma
    v0_list = np.linspace(-vmax, vmax, N)
    v_sigma_list = np.ones(N) * sigma
    kernels_1 = []
    kernels_2 = [kernel_function(r0, v0, sigma_r, sigma_v) for r0, sigma_r in zip(r0_list, r_sigma_list) for v0, sigma_v in zip(v0_list, v_sigma_list)]
    basis = {
        'type': 'twocell_general_basis_tom',
        'dim': dim,
        'functions_single': SIFI_bases.velocity_symmetric_1D_gen_order(single_cell_order),
        'boundary': SIFI_bases.boundary_basis(1, 41, boundary_centre),
        'kernels': kernels_2,
        'kernels_cohesion': kernels_1,
        'kernels_alignment': kernels_2
    }
    
elif force_type == "g(dx,dv)_poly":
    
    r0 = 10
    vij0 = 10
    order = 3
    all_exponents = [(i,j) for i in range(order+1) for j in range(order+1) if (i+j) in list(np.arange(1,order+1,2))]
    N = len(all_exponents)
    kernels_1 = []
    kernels_2 = []
    for n in np.arange(N):
        kernels_2.append(kernel_function_poly2(r0,vij0,all_exponents[n]))
    basis = {
        'type': 'twocell_general_basis_tom',
        'dim': dim,
        'functions_single': SIFI_bases.velocity_symmetric_1D_gen_order(single_cell_order),
        'boundary': SIFI_bases.boundary_basis(1, 41, boundary_centre),
        'kernels': kernels_2,
        'kernels_cohesion': kernels_1,
        'kernels_alignment': kernels_2
        }
    
elif force_type == "g(dx,vij)+h(dx,vi)":
    
    size = 40

    print(f"Inferring {cell_type} with {force_type} and single cell term of order {single_cell_order} with {N} number of basis functions")
         
    xmax = 1.5 * size
    vmax = 2.5 * size
    sigma = size * size / N
    r0_list = np.linspace(-xmax, xmax, N)
    r_sigma_list = np.ones(N) * sigma
    v0_list = np.linspace(-vmax, vmax, N)
    v_sigma_list = np.ones(N) * sigma
    kernels_1 = [kernel_function(r0, v0, sigma_r, sigma_v) for r0, sigma_r in zip(r0_list, r_sigma_list) for v0, sigma_v in zip(v0_list, v_sigma_list)]
    kernels_2 = [kernel_function(r0, v0, sigma_r, sigma_v) for r0, sigma_r in zip(r0_list, r_sigma_list) for v0, sigma_v in zip(v0_list, v_sigma_list)]
    basis = {
        'type': 'towcell_general_basis_chase',
        'dim': dim,
        'functions_single': SIFI_bases.velocity_symmetric_1D_gen_order(single_cell_order),
        'boundary': SIFI_bases.boundary_basis(1, 41, boundary_centre),
        'kernels_cohesion': kernels_1,
        'kernels_alignment': kernels_2,
        'kernels_vij': kernels_1,
        'kernels_plus': kernels_2
    }

elif force_type == "g(dx,vij,vi)":
    
    size = 40
    N = 7
    print(f"Inferring {cell_type} with {force_type} and single cell term of order {single_cell_order} with {N} number of basis functions")
      
    xmax = 1.5 * size
    vjmax = 2.5 * size
    vimax = 1.25 * size
    sigma = size * size / N
    r0_list = np.linspace(-xmax, xmax, N)
    r_sigma_list = np.ones(N) * sigma
    vj0_list = np.linspace(-vjmax, vjmax, N)
    vj_sigma_list = np.ones(N) * sigma
    vi0_list = np.linspace(-vimax, vimax, N)
    vi_sigma_list = np.ones(N) * sigma * 0.5
    kernels_1 = []
    kernels_2 = [kernel_function_3d(r0, vj0, vi0, sigma_r, sigma_vj, sigma_vi) for r0, sigma_r in zip(r0_list, r_sigma_list) for vj0, sigma_vj in zip(vj0_list, vj_sigma_list) for vi0, sigma_vi in zip(vi0_list, vi_sigma_list)]
    basis = {
        'type': 'twocell_general_basis_vj_vi',
        'dim': dim,
        'functions_single': SIFI_bases.velocity_symmetric_1D_gen_order(single_cell_order),
        'boundary': SIFI_bases.boundary_basis(1, 41, boundary_centre),
        'kernels': kernels_2,
        'kernels_cohesion': kernels_1,
        'kernels_alignment': kernels_2
    }
        
elif force_type == "g(dx,vij,vi)_poly":
    
    r0 = 10
    vij0 = 10
    v0 = 20
    order = 3
    all_exponents = [(i,j,k) for i in range(order+1) for j in range(order+1) for k in range(order+1) if (i+j+k) in list(np.arange(1,order+1,2))]
    N = len(all_exponents)
    
    kernels_1 = []
    kernels_2 = []
    for n in np.arange(N):
        kernels_2.append(kernel_function_poly3(r0,vij0,v0,all_exponents[n]))
    basis = {
        'type': 'twocell_general_basis_bram',
        'dim': dim, 
        'functions_single': SIFI_bases.velocity_symmetric_1D_gen_order(single_cell_order),
        'boundary': SIFI_bases.boundary_basis(1, 41, boundary_centre),
        'kernels': kernels_2,
        'kernels_cohesion': kernels_1,
        'kernels_alignment': kernels_2
    }
    
elif force_type == "g(dx,vj,vi)":
    
    size = 40
    N = 6
    
    print(f"Inferring {cell_type} with {force_type} and single cell term of order {single_cell_order} with {N} number of basis functions")
      
    xmax = 1.5 * size
    vjmax = 2.5 * size
    vimax = 1.25 * size
    sigma = size * size / N
    r0_list = np.linspace(-xmax, xmax, N)
    r_sigma_list = np.ones(N) * sigma
    vj0_list = np.linspace(-vjmax, vjmax, N)
    vj_sigma_list = np.ones(N) * sigma
    vi0_list = np.linspace(-vimax, vimax, N)
    vi_sigma_list = np.ones(N) * sigma * 0.5
    kernels_1 = []
    kernels_2 = [kernel_function_3d(r0, vj0, vi0, sigma_r, sigma_vj, sigma_vi) for r0, sigma_r in zip(r0_list, r_sigma_list) for vj0, sigma_vj in zip(vj0_list, vj_sigma_list) for vi0, sigma_vi in zip(vi0_list, vi_sigma_list)]
    basis = {
        'type': 'twocell_general_basis_vj_vi',
        'dim': dim,
        'functions_single': SIFI_bases.velocity_symmetric_1D_gen_order(single_cell_order),
        'boundary': SIFI_bases.boundary_basis(1, 41, boundary_centre),
        'kernels': kernels_2,
        'kernels_cohesion': kernels_1,
        'kernels_alignment': kernels_2
    }
    



Inference = InferencePerformer(Data_exp, basis, single_cell_order, dim)

# Inference of dynamics
print("Performing inference")
Inference.perform_inference()
coef_kernel2, coef_kernel1, boundary_coef, single_cell_coef = Inference.coef_kernel2, Inference.coef_kernel1, Inference.boundary_coef, Inference.single_cell_coef
coef_kernel2_mem, coef_kernel1_mem, boundary_coef_mem, single_cell_coef_mem = Inference.coef_kernel2_mem, Inference.coef_kernel1_mem, Inference.boundary_coef_mem, Inference.single_cell_coef_mem
inference_results = Inference.inference_results

# Simulation of inferred dynamics
print("Simulating the inferred equation of motion")
Data_array_sim_no, Data_array_sim_mem, time_sim, time_sim_oversampled = Inference.perform_simulations(N_particles, oversample, repeats)
Data_array_sim_no_oversampled = Data_array_sim_no[:,::oversample]
Data_array_sim_mem_oversampled = Data_array_sim_mem[:,::oversample]

Data_sim_no = Multicellular_data(Data_array_sim_no_oversampled, Inference.dt_sim*oversample, tau_inf, factor)
Data_sim_mem = Multicellular_data(Data_array_sim_mem_oversampled, Inference.dt_sim*oversample, tau_inf, factor)

# Calculation of predicted statistics
print("Calculating the predicted statistics")
Simulation_statistics_no = StatisticCalculator(Data_sim_no)
autocorrelation_results_sim_no = Simulation_statistics_no.velocity_autocorrelation()
velocity_correlation_sim_no = Simulation_statistics_no.calculate_velocity_correlation_vs_distance(bins_vel_corr)
distance_distribution_sim_no = Simulation_statistics_no.calculate_distance_distribution(bins_dis)
velocity_pdf_sim_no = Simulation_statistics_no.calculate_velocity_pdf(bins_vel)
sliding_statistics_sim_no = Simulation_statistics_no.calculate_sliding_statistics(distance_threshold=30)

Simulation_statistics_mem = StatisticCalculator(Data_sim_mem)
autocorrelation_results_sim_mem = Simulation_statistics_mem.velocity_autocorrelation()
velocity_correlation_sim_mem = Simulation_statistics_mem.calculate_velocity_correlation_vs_distance(bins_vel_corr)
distance_distribution_sim_mem = Simulation_statistics_mem.calculate_distance_distribution(bins_dis)
velocity_pdf_sim_mem = Simulation_statistics_mem.calculate_velocity_pdf(bins_vel)
sliding_statistics_sim_mem = Simulation_statistics_mem.calculate_sliding_statistics(distance_threshold=30)

#############################################################################################################################
#                                                   Saving results
#############################################################################################################################

inference_results_directory = base_path + "inference_results" 
mkdir(inference_results_directory)

inferred_model_directory = base_path + "inference_results/inferred_models" 
mkdir(inferred_model_directory)

predicted_statistics_directory = base_path + "inference_results/predicted_statistics" 
mkdir(predicted_statistics_directory)

plot_results_directory = base_path + "inference_results/plot_results" 
mkdir(plot_results_directory)

evaluation_directory = base_path + "inference_results/evaluation_results" 
mkdir(evaluation_directory)

save = True
identifyer = f'cell_type={cell_type}_force_type={force_type}_number_of_basis_functions={N}_single_cell_order={single_cell_order}'

if save:

        
    f = open(inference_results_directory+f'/Experimental_statistics_cell_type={cell_type}'+".pickle",'wb')
    pickle.dump(Experimental_statistics, f)
    f.close()
    
    f = open(inferred_model_directory + '/' + identifyer +".pickle",'wb')
    pickle.dump(inference_results, f)
    f.close()
    
    f = open(predicted_statistics_directory + '/Stats_inferred_no_' + identifyer +".pickle",'wb')
    pickle.dump(Simulation_statistics_no, f)
    f.close()
    
    f = open(predicted_statistics_directory + '/Stats_inferred_mem_' + identifyer +".pickle",'wb')
    pickle.dump(Simulation_statistics_mem, f)
    f.close()

else:
    
    f = open(inference_results_directory+f'/Experimental_statistics_cell_type={cell_type}'+".pickle",'rb')
    Experimental_statistics = pickle.load(f)
    f.close()
    
    f = open(inferred_model_directory + '/' + identifyer +".pickle",'rb')
    inference_results = pickle.load(f)
    f.close()
    
    f = open(predicted_statistics_directory + '/Stats_inferred_no_' + identifyer +".pickle",'rb')
    Simulation_statistics_no = pickle.load(f)
    f.close()
    
    f = open(predicted_statistics_directory + '/Stats_inferred_mem_' + identifyer +".pickle",'rb')
    Simulation_statistics_mem = pickle.load(f)
    f.close()

#############################################################################################################################
#                                                   Plotting the summary figure
#############################################################################################################################

plotter = Plotter(Experimental_statistics, basis, inference_results, Simulation_statistics_no, Simulation_statistics_mem, cell_type)

save_path = plot_results_directory + f'/{cell_type}/order_{single_cell_order}/{force_type}'
mkdir(save_path)

plotter.plot_summary_fig(force_type, save_path+f'/summary_fig_N_{N}.png', show = True)

#############################################################################################################################
#                                                            Evaluation
#############################################################################################################################

# Initialize the Evaluate class
evaluation = Evaluate(Experimental_statistics, Simulation_statistics_no, Simulation_statistics_mem, save_path, N)

# Perform the evaluation
evaluation.evaluate(print_results = False, title = f'/evaluation_N_{N}.png')

f = open(evaluation_directory + '/evaluation_' + identifyer +".pickle",'wb')
pickle.dump(evaluation, f)
f.close()

