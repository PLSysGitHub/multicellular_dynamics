import os
import sys
from pathlib import Path

base_path_bram = "/Users/bramhoogland/Documents/GitHub/multicellular_dynamics2/" #change this path. DO NOT put your working directory inside the git repository
base_path_tom = "C:/Users/tombr/Dropbox/PhD_code/Multicellular_dynamics/"
base_path_tom_linux = "/home/tom/Dropbox/PhD_code/Multicellular_dynamics/"
base_path = base_path_tom_linux

os.chdir(base_path)
path_to_rep =  base_path + 'multicellular_dynamics/Inference'
sys.path.append(path_to_rep)
path_to_ULI = base_path + 'multicellular_dynamics/Inference/SIFI_markov_memory_v0.3.1/'
sys.path.append(path_to_ULI)

import warnings
warnings.filterwarnings('ignore')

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
warnings.filterwarnings("ignore", category=RuntimeWarning)
from pathos.multiprocessing import Pool

     
factor_divide = 500
N_boot = 10

inference_ID = 'basis_reduction_complete_short_range_behavior'
predicted_trajectories_directory = "inference_results/predicted_trajectories_"+inference_ID 
mkdir(predicted_trajectories_directory)

predicted_statistics_directory = "inference_results/predicted_statistics_"+inference_ID 
mkdir(predicted_statistics_directory)

cell_type = 'MDA-MB-231'
percentile = 99
N_exp = 5  
order = 1
force_type = "g(vij,vi)_poly"

if cell_type == "MCF10A":
    tau_inf = 0.5
    factor = 2.5
    N_particles = 4
    N_max = 14
    rate = 0.013
elif cell_type == "MDA-MB-231":
    tau_inf = 1
    factor = 1.25
    N_particles = 3
    N_max = 10
    rate = 0.016

                                           
identifyer_check = f'cell_type={cell_type}_force_type={force_type}_order={order}_N_exp={N_exp}_percentile_{percentile}_tau_{tau_inf}_beta_{factor}'

f = open(predicted_trajectories_directory + '/Trajectories_inferred_' + identifyer_check +".pickle",'rb')
Data_array_sim_oversampled = pickle.load(f)
f.close()

Data_full = Data_array_sim_oversampled
deltat = 1/6  
Data = Multicellular_data(Data_full, deltat, tau_inf, factor, factor_divide)
processed_ULI_data, processed_ULI_data_mem, T_data, boundary_centre, processed_data_mem_zero, v0 = Data.convert_data_to_ULI(percentile)



Simulation_statistics_true = StatisticCalculator(Data, True, False, N_boot)

f = open(predicted_statistics_directory+'/bootstrapped_sim_stats_' + identifyer_check +".pickle",'rb')
autocorrelation_results_sim_bootstrapped,velocity_correlation_sim_bootstrapped,distance_distribution_sim_bootstrapped,velocity_pdf_sim_bootstrapped,sliding_statistics_sim_bootstrapped,behavior_stats_sim_bootstrapped = pickle.load(f)
f.close()

Simulation_statistics_true.autocorrelation_results = autocorrelation_results_sim_bootstrapped
Simulation_statistics_true.velocity_correlation = velocity_correlation_sim_bootstrapped
Simulation_statistics_true.distance_distribution = distance_distribution_sim_bootstrapped
Simulation_statistics_true.velocity_pdf = velocity_pdf_sim_bootstrapped
Simulation_statistics_true.sliding_statistics = sliding_statistics_sim_bootstrapped
Simulation_statistics_true.behavior_stats = behavior_stats_sim_bootstrapped




inference_ID = f'basis_reduction_complete_short_range_behavior_self_consistency_{identifyer_check}'

inference_results_directory = "inference_results/self_consistency" 
mkdir(inference_results_directory)

basis_directory = "inference_results/self_consistency/basis_"+inference_ID  
mkdir(basis_directory)

inferred_model_directory = "inference_results/self_consistency/inferred_models_"+inference_ID 
mkdir(inferred_model_directory)

inferred_model_directory_bootstrapp = "inference_results/self_consistency/inferred_models_"+inference_ID+'/bootstrapping' 
mkdir(inferred_model_directory_bootstrapp)

predicted_statistics_directory = "inference_results/self_consistency/predicted_statistics_"+inference_ID 
mkdir(predicted_statistics_directory)

predicted_statistics_directory_bootstrapp = "inference_results/self_consistency/predicted_statistics_"+inference_ID+'/bootstrapping'
mkdir(predicted_statistics_directory_bootstrapp)

predicted_trajectories_directory = "inference_results/self_consistency/predicted_trajectories_"+inference_ID 
mkdir(predicted_trajectories_directory)

plot_results_directory = "inference_results/self_consistency/plot_results_"+inference_ID 
mkdir(plot_results_directory)

evaluation_directory = "inference_results/self_consistency/evaluation_results_"+inference_ID 
mkdir(evaluation_directory)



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
   
    
   
def partial_inference_simulation(iteration):
        
    iteration, kernels_2, cell_type, force_type, factor_divide, dim, inferred_model_directory, order, single_cell_order, N_exp, percentile, decay, tau_inf, factor, identifyer, N_particles, oversample, repeats, bins_v, bins_v2, bins_r, thresh_distance, n_cluster_thresh, thresh_flocking, thresh_vel, dT, mode_simulate, rate, N_max, memory = tasks[iteration]
    
    Data_full = Data_array_sim_oversampled
    deltat = 1/6
    kernels_1 = []
  
    Data = Multicellular_data(Data_full, deltat, tau_inf, factor, factor_divide)
    processed_ULI_data, processed_ULI_data_mem, T_data, boundary_centre, processed_data_mem_zero, v0 = Data.convert_data_to_ULI(percentile)
    
    if force_type == "g(dx,vi,vj)_poly":
        basis_type = 'twocell_general_basis_dx_vi_vj'
    elif force_type == "g(dx,vij,vj)_poly":
        basis_type = 'twocell_general_basis_dx_dv_vj'
    elif force_type == "g(dx,vij,vi)_poly":
        basis_type = 'twocell_general_basis_dx_dv_vi'
    elif force_type == "g(vi,vj)_poly":
        basis_type = 'twocell_general_basis_vi_vj'
    elif force_type == "g(vij,vj)_poly":
        basis_type = 'twocell_general_basis_dv_vj'
    elif force_type == "g(vij,vi)_poly":
        basis_type = 'twocell_general_basis_dv_vi'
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
    Inference = InferencePerformer(Data, basis, single_cell_order, dim, bootstrapped = True, memory = memory)
    
    # Inference of dynamics
    Inference.perform_inference()
    coef_kernel2, coef_kernel1, boundary_coef, single_cell_coef = Inference.coef_kernel2, Inference.coef_kernel1, Inference.boundary_coef, Inference.single_cell_coef
 
    all_inference_results = [Inference.partial_information, coef_kernel2, coef_kernel1, boundary_coef, single_cell_coef]    

    Inference_results = Inference.inference_results
    
    f = open(inferred_model_directory + '/inference_results_' + identifyer +".pickle",'wb')
    pickle.dump(Inference_results, f)
    f.close()
    
    f = open(basis_directory + '/' + identifyer +".pickle",'wb')
    pickle.dump(basis, f)
    f.close()
    
    f = open(inferred_model_directory_bootstrapp + '/' + identifyer +f"_{iteration}.pickle",'wb')
    pickle.dump(all_inference_results, f)
    f.close()
    
    
    if mode_simulate:
    
        # Simulation of inferred dynamics
        Data_array_sim, time_sim, time_sim_oversampled = Inference.perform_simulations(N_particles, oversample, repeats, factor_divide, rate, N_max)
        Data_array_sim_oversampled = Data_array_sim[:,::oversample]*factor_divide
        
        Data_sim = Multicellular_data(Data_array_sim_oversampled, Inference.dt_sim*oversample, tau_inf, factor, factor_divide)
        
        # Calculation of predicted statistics
        cutoff = v0
        
        Simulation_statistics = StatisticCalculator(Data_sim, True, False, N_boot)
        autocorrelation_results_sim,velocity_correlation_sim,distance_distribution_sim,velocity_pdf_sim,sliding_statistics_sim,behavior_stats_sim = Simulation_statistics.run_statistic_calculation(bins_r, bins_v, bins_v2, cutoff, thresh_distance, n_cluster_thresh, dT, thresh_flocking, thresh_vel)
        
        #save simulated statistics
        f = open(predicted_statistics_directory_bootstrapp + '/Stats_inferred_'+identifyer+f'_{iteration}.pickle','wb')
        pickle.dump([autocorrelation_results_sim,velocity_correlation_sim,distance_distribution_sim,velocity_pdf_sim,sliding_statistics_sim,behavior_stats_sim], f)
        f.close()
        
        f = open(predicted_trajectories_directory + '/Trajectories_inferred_' + identifyer +".pickle",'wb')
        pickle.dump(Data_array_sim_oversampled, f)
        f.close()


def compute_kernels(force_type, all_terms, all_kernel_functions):
    
    if force_type == "g(dx,vi,vj)_poly":
        function = all_kernel_functions[5]
    elif force_type == "g(dx,vij,vj)_poly":
        function = all_kernel_functions[5]
    elif force_type == "g(dx,vij,vi)_poly":
        function = all_kernel_functions[5]
    elif force_type == "g(vi,vj)_poly":
        function = all_kernel_functions[4]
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


def load_data(path, N_boot):
    
    data = []

    for iteration in range(N_boot):
        
        f = open(path+f"_{iteration}.pickle",'rb')
        all_inference_results = pickle.load(f)
        f.close()
        data.append(all_inference_results)
        
        os.remove(path+f"_{iteration}.pickle")
        
    return data


def load_statistics(path, N_boot):
    
    all_autocorrelation_results = []
    all_velocity_correlation = []
    all_distance_distribution = []
    all_velocity_pdf = []
    all_sliding_statistics = []
    all_behavior_stats = []
    
    for iteration in range(N_boot):
        
        f = open(path + f'_{iteration}.pickle','rb')
        [autocorrelation_results,velocity_correlation,distance_distribution,velocity_pdf,sliding_statistics, behavior_stats] = pickle.load(f)
        f.close()
        
        all_autocorrelation_results.append(autocorrelation_results[1])
        all_velocity_correlation.append(velocity_correlation[1])
        all_distance_distribution.append(distance_distribution[1])
        all_velocity_pdf.append(velocity_pdf[1])
        all_sliding_statistics.append(sliding_statistics[0])
        all_behavior_stats.append(behavior_stats[0])
        
        os.remove(path + f'_{iteration}.pickle')
        
    all_autocorrelation_results = np.stack(all_autocorrelation_results)
    all_velocity_correlation = np.stack(all_velocity_correlation)
    all_distance_distribution = np.stack(all_distance_distribution)
    all_velocity_pdf = np.stack(all_velocity_pdf)
    all_sliding_statistics = np.stack(all_sliding_statistics)
    all_behavior_stats = np.stack(all_behavior_stats)
    
    return all_autocorrelation_results, all_velocity_correlation, all_distance_distribution, all_velocity_pdf, all_sliding_statistics, all_behavior_stats

    
          
single_cell_order = 1       
dim = 1
factor_divide = 500
memory = True
oversample = 30
repeats = 30
N_boot = 10
decay = 5

all_force_types = ["g(dx)_poly", "g(dv)_poly", "g(vi)_poly", "g(vj)_poly", "g(dx,dv)_poly", "g(dx,vi)_poly", "g(dx,vj)_poly", "g(vij,vi)_poly", "g(dx,vij,vi)_poly"]
n_forces = len(all_force_types)

all_orders = np.array([1])

N_exps = np.array([2,3,4])
exponentials = {1: np.array([15])/factor_divide,
                2: np.array([10,25])/factor_divide,
                3: np.array([5,15,25])/factor_divide,
                4: np.array([5,15,25,35])/factor_divide,
                5: np.array([5,15,25,35,45])/factor_divide,
                6: np.array([5,15,25,35,45,55])/factor_divide}


bins_v = np.arange(0, 110, 10)
bins_v2 = np.arange(0, 110, 5)
bins_r = np.arange(0,240,12)

thresh_distance = 60
n_cluster_thresh = 3
thresh_flocking = 0.5
thresh_vel = 0
dT = 5

for k,order in enumerate(all_orders):
    for j,force_type in enumerate(all_force_types):
        for N_exp in N_exps:
            
            print(f"Starting self consistency check for order {order}, N_exp {N_exp}, {force_type}, {cell_type}, and {percentile}!")
            
            r0s = exponentials[N_exp]

            if force_type == "g(dx,vi,vj)_poly":
                all_terms_start = [[(i,j,k),r0] for i in range(order+1) for j in range(order+1) for k in range(order+1) for r0 in r0s if (i+j+k) in list(np.arange(1,order+1,2)) and k in (0,1)]
            elif force_type == "g(dx,vij,vj)_poly":
                all_terms_start = [[(i,j,k),r0] for i in range(order+1) for j in range(order+1) for k in range(order+1) for r0 in r0s if (i+j+k) in list(np.arange(1,order+1,2)) and k in (0,1)]
            elif force_type == "g(dx,vij,vi)_poly":
                all_terms_start = [[(i,j,k),r0] for i in range(order+1) for j in range(order+1) for k in range(order+1) for r0 in r0s if (i+j+k) in list(np.arange(1,order+1,2)) and k in (0,1)]
            elif force_type == "g(vi,vj)_poly":
                all_terms_start = [[(i,j),r0] for i in range(order+1) for j in range(order+1) for r0 in r0s if (i+j) in list(np.arange(1,order+1,2))]
            elif force_type == "g(vij,vj)_poly":
                all_terms_start = [[(i,j),r0] for i in range(order+1) for j in range(order+1) for r0 in r0s if (i+j) in list(np.arange(1,order+1,2))]
            elif force_type == "g(vij,vi)_poly":
                all_terms_start = [[(i,j),r0] for i in range(order+1) for j in range(order+1) for r0 in r0s if (i+j) in list(np.arange(1,order+1,2))]
            elif force_type == "g(dx,vj)_poly":
                all_terms_start = [[(i,k),r0] for i in range(order+1) for k in range(order+1) for r0 in r0s if (i+k) in list(np.arange(1,order+1,2)) and k in (0,1)]
            elif force_type == "g(dx,vi)_poly":
                all_terms_start = [[(i,k),r0] for i in range(order+1) for k in range(order+1) for r0 in r0s if (i+k) in list(np.arange(1,order+1,2)) and k in (0,1)]
            elif force_type == "g(dx,dv)_poly":
                all_terms_start = [[(i,k),r0] for i in range(order+1) for k in range(order+1) for r0 in r0s if (i+k) in list(np.arange(1,order+1,2)) and k in (0,1)]
            elif force_type == "g(dv)_poly":
                all_terms_start = [[(i,),r0] for i in range(order+1) for r0 in r0s if i in list(np.arange(1,order+1,2))]
            elif force_type == "g(vi)_poly":
                all_terms_start = [[(i,),r0] for i in range(order+1) for r0 in r0s if i in list(np.arange(1,order+1,2))]
            elif force_type == "g(vj)_poly":
                all_terms_start = [[(i,),r0] for i in range(order+1) for r0 in r0s if i in list(np.arange(1,order+1,2))]
            elif force_type == "g(dx)_poly":
                all_terms_start = [[(i,),r0] for i in range(order+1) for r0 in r0s if i in list(np.arange(1,order+1,2)) and i in (0,1)]

            all_terms_reduced = all_terms_start

            converged = False
            count = 0

            while converged == False:

                kernels_2 = compute_kernels(force_type, all_terms_reduced, all_kernel_functions)

                identifyer = f'force_type={force_type}_order={order}_N_exp={N_exp}_self_consistency'

                mode_simulate = False
                tasks = [(i, kernels_2, cell_type, force_type, factor_divide, dim, inferred_model_directory, order, single_cell_order, N_exp, percentile, decay, tau_inf, factor, identifyer, N_particles, oversample, repeats,
                          bins_v, bins_v2, bins_r, thresh_distance, n_cluster_thresh, thresh_flocking, thresh_vel, dT, mode_simulate, rate, N_max, memory) for i in range(N_boot)]

                with Pool(processes=N_boot) as p:
                    p.map(partial_inference_simulation, np.arange(N_boot))

                # Load data                    
                data = load_data(inferred_model_directory_bootstrapp + '/' + identifyer, N_boot)

                # Average the bootstrapped results                       
                average_coefficients = np.nanmean(np.array([data[i][1] for i in range(N_boot)]), axis = 0)
                error_coefficients = np.nanstd(np.array([data[i][1] for i in range(N_boot)]), axis = 0) 
                signal_to_noise_coefficients = np.abs(average_coefficients)/error_coefficients
                average_information = np.nanmean(np.array([data[i][0] for i in range(N_boot)]), axis = 0)
                error_information = np.nanstd(np.array([data[i][0] for i in range(N_boot)]), axis = 0) 
                average_boundary = np.nanmean(np.array([data[i][3] for i in range(N_boot)]), axis = 0)
                average_single_cell = np.nanmean(np.array([data[i][4] for i in range(N_boot)]), axis = 0)

                Nb = len(kernels_2)
                f = open(inferred_model_directory + '/final_reduced_inference_results_self_consistency' + identifyer+".pickle",'wb')
                pickle.dump([average_coefficients,error_coefficients,average_information,error_information,average_boundary,average_single_cell,all_terms_reduced,len(kernels_2)], f)
                f.close()

                if np.min(signal_to_noise_coefficients)<3:
                    min_index = np.argmin(signal_to_noise_coefficients)
                    removed_term = all_terms_reduced.pop(min_index)
                    count += 1
                    if len(all_terms_reduced) > 0:
                        continue
                    else:
                        converged = True
                        flag = 'not_converged'
                else: 
                    converged = True
                    flag = 'converged'
                    
            f = open(inferred_model_directory + '/inference_results_' + identifyer +".pickle",'rb')
            inference_results = pickle.load(f)
            f.close()

            f = open(basis_directory + '/' + identifyer +".pickle",'rb')
            basis = pickle.load(f)
            f.close()

            mode_simulate = True
            tasks = [(i, kernels_2, cell_type, force_type, factor_divide, dim, inferred_model_directory, order, single_cell_order, N_exp, percentile, decay, tau_inf, factor, identifyer, N_particles, oversample, repeats,
                      bins_v, bins_v2, bins_r, thresh_distance, n_cluster_thresh, thresh_flocking, thresh_vel, dT, mode_simulate, rate, N_max, memory) for i in range(N_boot)]

            with Pool(processes=N_boot) as p:
                p.map(partial_inference_simulation, np.arange(N_boot))

            data = load_data(inferred_model_directory_bootstrapp + '/' + identifyer, N_boot)

            #############################################################################################################################
            #                     Initiate the simulation statistics objects with simulated trajectories
            #############################################################################################################################

            f = open(predicted_trajectories_directory + '/Trajectories_inferred_' + identifyer +".pickle",'rb')
            Data_array_sim_oversampled = pickle.load(f)
            f.close()

            Data_sim = Multicellular_data(Data_array_sim_oversampled, 1/6, tau_inf, factor, factor_divide)
            cutoff = v0
            Simulation_statistics = StatisticCalculator(Data_sim, True, False, N_boot)
            autocorrelation_results_sim,velocity_correlation_sim,distance_distribution_sim,velocity_pdf_sim,sliding_statistics_sim,behavior_stats_sim = Simulation_statistics.run_statistic_calculation(bins_r, bins_v, bins_v2, cutoff, thresh_distance, n_cluster_thresh, dT, thresh_flocking, thresh_vel)


            #############################################################################################################################
            #                                         Load all bootstrapped simulation results
            #############################################################################################################################

            all_autocorrelation_results_sim, all_velocity_correlation_sim, all_distance_distribution_sim, all_velocity_pdf_sim, all_sliding_statistics_sim, all_behavior_stats_sim = load_statistics(predicted_statistics_directory_bootstrapp + '/Stats_inferred_'+identifyer, N_boot)

            autocorrelation_results_sim_bootstrapped = [autocorrelation_results_sim[0], np.nanmean(all_autocorrelation_results_sim, axis = 0), np.nanstd(all_autocorrelation_results_sim, axis = 0)]
            velocity_correlation_sim_bootstrapped = [velocity_correlation_sim[0], np.nanmean(all_velocity_correlation_sim, axis = 0), np.nanstd(all_velocity_correlation_sim, axis = 0)]
            distance_distribution_sim_bootstrapped = [distance_distribution_sim[0], np.nanmean(all_distance_distribution_sim, axis = 0), np.nanstd(all_distance_distribution_sim, axis = 0)]
            velocity_pdf_sim_bootstrapped = [velocity_pdf_sim[0], np.nanmean(all_velocity_pdf_sim, axis = 0), np.nanstd(all_velocity_pdf_sim, axis = 0)]
            sliding_statistics_sim_bootstrapped = [np.nanmean(all_sliding_statistics_sim, axis = 0), sliding_statistics_sim[1], sliding_statistics_sim[2], sliding_statistics_sim[3], np.nanstd(all_sliding_statistics_sim, axis = 0)]
            behavior_stats_sim_bootstrapped = [np.nanmean(all_behavior_stats_sim, axis = 0), behavior_stats_sim[1], behavior_stats_sim[2], np.nanstd(all_behavior_stats_sim, axis = 0)]

            Simulation_statistics.autocorrelation_results = autocorrelation_results_sim_bootstrapped
            Simulation_statistics.velocity_correlation = velocity_correlation_sim_bootstrapped
            Simulation_statistics.distance_distribution = distance_distribution_sim_bootstrapped
            Simulation_statistics.velocity_pdf = velocity_pdf_sim_bootstrapped
            Simulation_statistics.sliding_statistics = sliding_statistics_sim_bootstrapped
            Simulation_statistics.behavior_stats = behavior_stats_sim_bootstrapped
            
            f = open(predicted_statistics_directory+'/bootstrapped_sim_stats_' + identifyer +".pickle",'wb')
            pickle.dump([autocorrelation_results_sim_bootstrapped,velocity_correlation_sim_bootstrapped,distance_distribution_sim_bootstrapped,velocity_pdf_sim_bootstrapped,sliding_statistics_sim_bootstrapped,behavior_stats_sim_bootstrapped], f)
            f.close()
            
            x_lim = 200

            plotter = Plotter(Simulation_statistics_true, basis, inference_results, Simulation_statistics, cell_type, factor_divide, v0, x_lim)
            save_path = plot_results_directory + f'/{cell_type}/{force_type}/order_{order}'
            mkdir(save_path)
            plotter.plot_summary_fig(force_type, save_path+f'/summary_fig_percentile_{percentile}_tau_{tau_inf}_beta_{factor}_N_{N_exp}_Nb_{Nb}_cell_division_{flag}_self_consistency.png', show = True)


            # Initialize the Evaluate class
            evaluation = Evaluate(Simulation_statistics_true, Simulation_statistics, save_path)

            # Perform the evaluation
            evaluation.evaluate(print_results = False, title = f'/evaluation_percentile_{percentile}_tau_{tau_inf}_beta_{factor}_N_{N_exp}_Nb_{Nb}_{flag}_self_consistency.png')
            R2_dic = evaluation.r2_results

            f = open(evaluation_directory + '/evaluation_weighted_' + identifyer +".pickle",'wb')
            pickle.dump(R2_dic, f)
            f.close()

                    