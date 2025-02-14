import os
import sys

base_path_bram = "/Users/bramhoogland/Documents/GitHub/multicellular_dynamics2/" #change this path. DO NOT put your working directory inside the git repository
base_path_tom = "C:/Users/tombr/Dropbox/PhD_code/Multicellular_dynamics/"
base_path_tom_linux = "/home/tom/Dropbox/PhD_code/Multicellular_dynamics/"
base_path = base_path_tom_linux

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
from numpy.random import default_rng
import matplotlib.pyplot as plt
from scipy.stats import norm
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

from pathos.multiprocessing import Pool

inference_ID = 'basis_reduction_complete_short_range_behavior'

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

def kernel_function_poly_dv_vi(r0,exponents):
    return lambda r, vij, v: np.exp(-(np.abs(r) / r0))*np.power(v, exponents[0])*np.power(vij, exponents[1])

def kernel_function_poly_dx_dv_vi(r0,exponents):
    return lambda r, vij, v: np.exp(-(np.abs(r) / r0))*np.power(v, exponents[0])*np.power(r, exponents[2])*np.power(vij, exponents[1])
 
all_kernel_functions = [kernel_function_poly_dx, kernel_function_poly_v, kernel_function_poly_dx_dv, kernel_function_poly_dx_vi, kernel_function_poly_dv_vi, kernel_function_poly_dx_dv_vi]
   
    
   
def partial_inference_simulation(iteration):
        
    iteration, kernels_2, cell_type, force_type, factor_divide, dim, inferred_model_directory, order, single_cell_order, N_exp, percentile, decay, tau_inf, factor, identifyer, N_particles, oversample, repeats, bins_v, bins_v2, bins_r, thresh_distance, n_cluster_thresh, thresh_flocking, thresh_vel, dT, mode_simulate, rate = tasks[iteration]
    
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
        Data_array_sim_no, Data_array_sim_mem, time_sim, time_sim_oversampled = Inference.perform_simulations(N_particles, oversample, repeats, factor_divide, rate)
        Data_array_sim_no_oversampled = Data_array_sim_no[:,::oversample]*factor_divide
        Data_array_sim_mem_oversampled = Data_array_sim_mem[:,::oversample]*factor_divide
        
        Data_sim_no = Multicellular_data(Data_array_sim_no_oversampled, Inference.dt_sim*oversample, tau_inf, factor, factor_divide)
        Data_sim_mem = Multicellular_data(Data_array_sim_mem_oversampled, Inference.dt_sim*oversample, tau_inf, factor, factor_divide)
        
        # Calculation of predicted statistics
        cutoff = v0
        
        Simulation_statistics_no = StatisticCalculator(Data_sim_no, True, False, N_boot)
        autocorrelation_results_sim_no,velocity_correlation_sim_no,distance_distribution_sim_no,velocity_pdf_sim_no,sliding_statistics_sim_no,velocity_correlation_vel_sim_no,behavior_stats_sim_no = Simulation_statistics_no.run_statistic_calculation(bins_r, bins_v, bins_v2, cutoff, thresh_distance, n_cluster_thresh, dT, thresh_flocking, thresh_vel)
        
        Simulation_statistics_mem = StatisticCalculator(Data_sim_mem, True, False, N_boot)
        autocorrelation_results_sim_mem,velocity_correlation_sim_mem,distance_distribution_sim_mem,velocity_pdf_sim_mem,sliding_statistics_sim_mem,velocity_correlation_vel_sim_mem,behavior_stats_sim_mem = Simulation_statistics_mem.run_statistic_calculation(bins_r, bins_v, bins_v2, cutoff, thresh_distance, n_cluster_thresh, dT, thresh_flocking, thresh_vel)
        
        #save simulated statistics
        f = open(predicted_statistics_directory_bootstrapp + '/Stats_inferred_no_'+identifyer+f'_{iteration}.pickle','wb')
        pickle.dump([autocorrelation_results_sim_no,velocity_correlation_sim_no,distance_distribution_sim_no,velocity_pdf_sim_no,sliding_statistics_sim_no,velocity_correlation_vel_sim_no,behavior_stats_sim_no], f)
        f.close()
        
        f = open(predicted_statistics_directory_bootstrapp + '/Stats_inferred_mem_'+identifyer+f'_{iteration}.pickle','wb')
        pickle.dump([autocorrelation_results_sim_mem,velocity_correlation_sim_mem,distance_distribution_sim_mem,velocity_pdf_sim_mem,sliding_statistics_sim_mem,velocity_correlation_vel_sim_mem,behavior_stats_sim_mem], f)
        f.close()
        
        f = open(predicted_trajectories_directory + '/Trajectories_inferred_no_' + identifyer +".pickle",'wb')
        pickle.dump(Data_array_sim_no_oversampled, f)
        f.close()
        
        f = open(predicted_trajectories_directory + '/Trajectories_inferred_mem_' + identifyer +".pickle",'wb')
        pickle.dump(Data_array_sim_mem_oversampled, f)
        f.close()
        

def compute_experimental_statistics(i):
    
    iteration, cell_type, percentile, tau_inf, factor, factor_divide = tasks_exp_stat[i]
    
    data_path = f"experimental_data/lanes_{cell_type}/Data_full.npy"
    Data_full_exp = np.load(data_path)
    deltat_exp = 1/6
    Data_exp = Multicellular_data(Data_full_exp, deltat_exp, tau_inf, factor, factor_divide)
    processed_ULI_data, processed_ULI_data_mem, T_data, boundary_centre, processed_data_mem_zero,v0 = Data_exp.convert_data_to_ULI(percentile)
    cutoff = v0
     
    Experimental_statistics = StatisticCalculator(Data_exp, True, True, N_boot)
    autocorrelation_results,velocity_correlation,distance_distribution,velocity_pdf,sliding_statistics,velocity_correlation_vel, behavior_stats = Experimental_statistics.run_statistic_calculation(bins_r, bins_v, bins_v2, cutoff, thresh_distance, n_cluster_thresh, dT, thresh_flocking, thresh_vel)
    
    f = open(experimental_stats_directory+'/'+f'Experimental_statistics_cell_type_{cell_type}_v0_{v0}_{iteration}.pickle','wb')
    pickle.dump([autocorrelation_results,velocity_correlation,distance_distribution,velocity_pdf,sliding_statistics,velocity_correlation_vel, behavior_stats], f)
    f.close()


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


def load_data(path, N_boot):
    data_mem = []
    data_no = []
    for iteration in range(N_boot):
        
        f = open(path+f"_no_{iteration}.pickle",'rb')
        all_inference_results_no = pickle.load(f)
        f.close()
        data_no.append(all_inference_results_no)
        
        f = open(path+f"_mem_{iteration}.pickle",'rb')
        all_inference_results_mem = pickle.load(f)
        f.close()
        data_mem.append(all_inference_results_mem)
        
        os.remove(path+f"_no_{iteration}.pickle")
        os.remove(path+f"_mem_{iteration}.pickle")
        
    return data_mem, data_no


def load_statistics(path, N_boot):
    
    all_autocorrelation_results = []
    all_velocity_correlation = []
    all_distance_distribution = []
    all_velocity_pdf = []
    all_sliding_statistics = []
    all_velocity_correlation_vel = []
    all_behavior_stats = []
    
    for iteration in range(N_boot):
        
        f = open(path + f'_{iteration}.pickle','rb')
        [autocorrelation_results,velocity_correlation,distance_distribution,velocity_pdf,sliding_statistics,velocity_correlation_vel, behavior_stats] = pickle.load(f)
        f.close()
        
        all_autocorrelation_results.append(autocorrelation_results[1])
        all_velocity_correlation.append(velocity_correlation[1])
        all_distance_distribution.append(distance_distribution[1])
        all_velocity_pdf.append(velocity_pdf[1])
        all_sliding_statistics.append(sliding_statistics[0])
        all_velocity_correlation_vel.append(velocity_correlation_vel[2])
        all_behavior_stats.append(behavior_stats[0])
        
        os.remove(path + f'_{iteration}.pickle')
        
    all_autocorrelation_results = np.stack(all_autocorrelation_results)
    all_velocity_correlation = np.stack(all_velocity_correlation)
    all_distance_distribution = np.stack(all_distance_distribution)
    all_velocity_pdf = np.stack(all_velocity_pdf)
    all_sliding_statistics = np.stack(all_sliding_statistics)
    all_velocity_correlation_vel = np.stack(all_velocity_correlation_vel)
    all_behavior_stats = np.stack(all_behavior_stats)
    
    return all_autocorrelation_results, all_velocity_correlation, all_distance_distribution, all_velocity_pdf, all_sliding_statistics, all_velocity_correlation_vel, all_behavior_stats



single_cell_order = 1
cell_types = ["MCF10A", 'MDA-MB-231']     
dim = 1
factor_divide = 500

oversample = 30
repeats = 30

N_boot = 100
    
percentiles = np.array([95,99,100])
n_percentiles = len(percentiles)

decay = 5

all_force_types = ["g(dx)_poly", "g(dv)_poly", "g(vi)_poly", "g(vj)_poly", "g(dx,dv)_poly", "g(dx,vi)_poly", "g(dx,vj)_poly", "g(vij,vi)_poly", "g(dx,vij,vi)_poly"]
#all_force_types = ["g(dx)_poly", "g(dv)_poly", "g(dx,dv)_poly", "g(vij,vi)_poly"]
n_forces = len(all_force_types)

all_orders = np.array([1,3])

N_exps = np.array([1,2,3,4])
exponentials = {1: np.array([15])/factor_divide,
                2: np.array([15,25])/factor_divide,
                3: np.array([5,15,25])/factor_divide,
                4: np.array([5,15,25,35])/factor_divide,
                5: np.array([5,15,25,35,45])/factor_divide,
                6: np.array([5,15,25,45,55,65])/factor_divide}

bins_v = np.arange(0, 110, 10)
bins_v2 = np.arange(0, 110, 5)
bins_r = np.arange(0,200,12)

thresh_distance = 40
n_cluster_thresh = 5
thresh_flocking = 0.5
thresh_vel = 0
dT = 5


#############################################################################################################################################################################
#                                                                 Reduce the basis to a final inferrable basis
#############################################################################################################################################################################

for k,order in enumerate(all_orders):
    for i,cell_type in enumerate(cell_types):
        for j,force_type in enumerate(all_force_types):
            for l,percentile in enumerate(percentiles):
                for N_exp in enumerate(N_exps):
                
                    if cell_type == "MCF10A":
                        tau_inf = 0.5
                        factor = 2.5
                        N_particles = 4
                        rate = 0.015
                    elif cell_type == "MDA-MB-231":
                        tau_inf = 1
                        factor = 1.25
                        N_particles = 3
                        rate = 0.015
                    elif cell_type == "HT1080":
                        tau_inf = 0.5
                        factor = 0
                    
                    r0s = exponentials[N_exp]
                    
                    if force_type == "g(dx,vij,vj)_poly":
                        all_terms_start = [[(i,j,k),r0] for i in range(order+1) for j in range(order+1) for k in range(order+1) for r0 in r0s if (i+j+k) in list(np.arange(1,order+1,2)) and k in (0,1)]
                    elif force_type == "g(dx,vij,vi)_poly":
                        all_terms_start = [[(i,j,k),r0] for i in range(order+1) for j in range(order+1) for k in range(order+1) for r0 in r0s if (i+j+k) in list(np.arange(1,order+1,2)) and k in (0,1)]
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
                        
                        print(f"Inferring for order {order}, N_exp {N_exp}, {force_type}, {cell_type}, {percentile}, {count}")
                        
                        kernels_2 = compute_kernels(force_type, all_terms_reduced, all_kernel_functions)
                        identifyer = f'cell_type={cell_type}_force_type={force_type}_order={order}_N_exp={N_exp}_percentile_{percentile}_tau_{tau_inf}_beta_{factor}'
                        mode_simulate = False
                        tasks = [(i, kernels_2, cell_type, force_type, factor_divide, dim, inferred_model_directory, order, single_cell_order, N_exp, percentile, decay, tau_inf, factor, identifyer, N_particles, oversample, repeats, 
                                  bins_v, bins_v2, bins_r, thresh_distance, n_cluster_thresh, thresh_flocking, thresh_vel, dT, mode_simulate, rate) for i in range(N_boot)]
    
                        with Pool(processes=N_boot) as p:
                            p.map(partial_inference_simulation, np.arange(N_boot))
                            
                        # Load data                    
                        data_mem, data_no = load_data(inferred_model_directory_bootstrapp + '/' + identifyer, N_boot)
                        
                        # Average the bootstrapped results                       
                        mem_id = 'mem'
                        data = data_mem
                        average_coefficients = np.nanmean(np.array([data[i][1] for i in range(N_boot)]), axis = 0)
                        error_coefficients = np.nanstd(np.array([data[i][1] for i in range(N_boot)]), axis = 0) 
                        signal_to_noise_coefficients = np.abs(average_coefficients)/error_coefficients
                        average_information = np.nanmean(np.array([data[i][0] for i in range(N_boot)]), axis = 0)
                        error_information = np.nanstd(np.array([data[i][0] for i in range(N_boot)]), axis = 0) 
                        average_boundary = np.nanmean(np.array([data[i][3] for i in range(N_boot)]), axis = 0)
                        average_single_cell = np.nanmean(np.array([data[i][4] for i in range(N_boot)]), axis = 0)
                        
                        # Save all bootstrapped results
                        #f = open(inferred_model_directory + '/reduced_inference_results_' + identifyer+f"_{mem_id}"+".pickle",'wb')
                        #pickle.dump([average_coefficients,error_coefficients,average_information,error_information,average_boundary,average_single_cell,all_terms_reduced,len(kernels_2)], f)
                        #f.close()
                                            
                        if np.min(signal_to_noise_coefficients)<3:
                            min_index = np.argmin(signal_to_noise_coefficients)
                            removed_term = all_terms_reduced.pop(min_index)
                            print(rf"Not converged yet, removed the term {str(removed_term)} with uncertainty of {signal_to_noise_coefficients[min_index]} sigma")
                            count += 1
                                            
                        else: 
                            converged = True
                            print("All the coefficients can be significantly inferred!")
                            
                            f = open(inferred_model_directory + '/final_reduced_inference_results_' + identifyer+".pickle",'wb')
                            pickle.dump([average_coefficients,error_coefficients,average_information,error_information,average_boundary,average_single_cell,all_terms_reduced,len(kernels_2)], f)
                            f.close()
                                                                        
           
#############################################################################################################################################################################
#                                                       predict dynamics of final reduced model
#############################################################################################################################################################################


mode_calculate_experimental_statistics = True
mode_resimulate = True
mode_evaluate = True
mode_plotting = True

print('All candidate models have been reduced to a final set of basis functions. Starting the evaluation of the model now ...')

for i,cell_type in enumerate(cell_types):
    for l,percentile in enumerate(percentiles):
        
        if cell_type == "MCF10A":
            tau_inf = 0.5
            factor = 2.5
            N_particles = 4
            rate = 0.013
        elif cell_type == "MDA-MB-231":
            tau_inf = 1
            factor = 1.25
            N_particles = 3
            rate = 0.018
        elif cell_type == "HT1080":
            tau_inf = 0.5
            factor = 0
            
        #############################################################################################################################
        #                                           Load or calculating experimental statistics
        #############################################################################################################################
        
        data_path = f"experimental_data/lanes_{cell_type}/Data_full.npy"
        Data_full_exp = np.load(data_path)
        deltat_exp = 1/6
        Data_exp = Multicellular_data(Data_full_exp, deltat_exp, tau_inf, factor, factor_divide)
        processed_ULI_data, processed_ULI_data_mem, T_data, boundary_centre, processed_data_mem_zero,v0 = Data_exp.convert_data_to_ULI(percentile)
        cutoff = v0
        Experimental_statistics = StatisticCalculator(Data_exp, True, False, N_boot)
        
        if mode_calculate_experimental_statistics:
            
            tasks_exp_stat = [(iteration, cell_type, percentile, tau_inf, factor, factor_divide) for iteration in range(N_boot)]
            
            with Pool(processes=N_boot) as p:
                p.map(compute_experimental_statistics, np.arange(N_boot))
            
            autocorrelation_results,velocity_correlation,distance_distribution,velocity_pdf,sliding_statistics,velocity_correlation_vel,behavior_stats = Experimental_statistics.run_statistic_calculation(bins_r, bins_v, bins_v2, cutoff, thresh_distance, n_cluster_thresh, dT, thresh_flocking, thresh_vel)
            all_autocorrelation_results, all_velocity_correlation, all_distance_distribution, all_velocity_pdf, all_sliding_statistics, all_velocity_correlation_vel, all_behavior_stats = load_statistics(experimental_stats_directory+'/'+f'Experimental_statistics_cell_type_{cell_type}_v0_{v0}', N_boot)
    
            autocorrelation_results_bootstrapped = [autocorrelation_results[0], np.nanmean(all_autocorrelation_results, axis = 0), np.nanstd(all_autocorrelation_results, axis = 0)]
            velocity_correlation_bootstrapped = [velocity_correlation[0], np.nanmean(all_velocity_correlation, axis = 0), np.nanstd(all_velocity_correlation, axis = 0)]
            distance_distribution_bootstrapped = [distance_distribution[0], np.nanmean(all_distance_distribution, axis = 0), np.nanstd(all_distance_distribution, axis = 0)]
            velocity_pdf_bootstrapped = [velocity_pdf[0], np.nanmean(all_velocity_pdf, axis = 0), np.nanstd(all_velocity_pdf, axis = 0)]
            sliding_statistics_bootstrapped = [np.nanmean(all_sliding_statistics, axis = 0), sliding_statistics[1], sliding_statistics[2], sliding_statistics[3], np.nanstd(all_sliding_statistics, axis = 0)]
            velocity_correlation_vel_bootstrapped = [velocity_correlation_vel[0], velocity_correlation_vel[1], np.nanmean(all_velocity_correlation_vel, axis = 0), np.nanstd(all_velocity_correlation_vel, axis = 0)]
            behavior_stats_bootstrapped = [np.nanmean(all_behavior_stats, axis = 0), behavior_stats[1], behavior_stats[2], np.nanstd(all_behavior_stats, axis = 0)]
            
            Experimental_statistics.autocorrelation_results = autocorrelation_results_bootstrapped
            Experimental_statistics.velocity_correlation = velocity_correlation_bootstrapped
            Experimental_statistics.distance_distribution = distance_distribution_bootstrapped
            Experimental_statistics.velocity_pdf = velocity_pdf_bootstrapped
            Experimental_statistics.sliding_statistics = sliding_statistics_bootstrapped
            Experimental_statistics.velocity_correlation_velocity = velocity_correlation_vel_bootstrapped
            Experimental_statistics.behavior_stats = behavior_stats_bootstrapped
            
            f = open(experimental_stats_directory+'/'+f'Experimental_statistics_cell_type_{cell_type}_v0_{v0}_bootstrapped.pickle','wb')
            pickle.dump([autocorrelation_results_bootstrapped,velocity_correlation_bootstrapped,distance_distribution_bootstrapped,velocity_pdf_bootstrapped,sliding_statistics_bootstrapped,velocity_correlation_vel_bootstrapped,behavior_stats_bootstrapped], f)
            f.close()
            
        else:
            
            f = open(experimental_stats_directory+'/'+f'Experimental_statistics_cell_type_{cell_type}_v0_{v0}_bootstrapped.pickle','rb')
            autocorrelation_results_bootstrapped,velocity_correlation_bootstrapped,distance_distribution_bootstrapped,velocity_pdf_bootstrapped,sliding_statistics_bootstrapped,velocity_correlation_vel_bootstrapped,behavior_stats_bootstrapped = pickle.load(f)
            f.close()
            
            Experimental_statistics.autocorrelation_results = autocorrelation_results_bootstrapped
            Experimental_statistics.velocity_correlation = velocity_correlation_bootstrapped
            Experimental_statistics.distance_distribution = distance_distribution_bootstrapped
            Experimental_statistics.velocity_pdf = velocity_pdf_bootstrapped
            Experimental_statistics.sliding_statistics = sliding_statistics_bootstrapped
            Experimental_statistics.velocity_correlation_velocity = velocity_correlation_vel_bootstrapped
            Experimental_statistics.behavior_stats = behavior_stats_bootstrapped
                        
        
        for k,order in enumerate(all_orders):
            for j,force_type in enumerate(all_force_types):
                for N_exp in enumerate(N_exps):
                
                
                    #############################################################################################################################
                    #                                         Perform inference and simulations for the final reduced model
                    #############################################################################################################################
                    
                    identifyer = f'cell_type={cell_type}_force_type={force_type}_order={order}_N_exp={N_exp}_percentile_{percentile}_tau_{tau_inf}_beta_{factor}'  
                    
                    f = open(inferred_model_directory + '/final_reduced_inference_results_' + identifyer+".pickle",'rb')
                    average_coefficients,error_coefficients,average_information,error_information,average_boundary,average_single_cell,all_terms_reduced,Nb = pickle.load(f)
                    f.close()
                    
                    kernels_2 = compute_kernels(force_type, all_terms_reduced, all_kernel_functions)
                    
                    f = open(inferred_model_directory + '/inference_results_' + identifyer +".pickle",'rb')
                    inference_results = pickle.load(f)
                    f.close()
                    
                    f = open(basis_directory + '/' + identifyer +".pickle",'rb')
                    basis = pickle.load(f)
                    f.close()
                    
                    if mode_resimulate:
                        
                        mode_simulate = True
                        tasks = [(i, kernels_2, cell_type, force_type, factor_divide, dim, inferred_model_directory, order, single_cell_order, N_exp, percentile, decay, tau_inf, factor, identifyer, N_particles, oversample, repeats,
                                  bins_v, bins_v2, bins_r, thresh_distance, n_cluster_thresh, thresh_flocking, thresh_vel, dT, mode_simulate, rate) for i in range(N_boot)]
        
                        with Pool(processes=N_boot) as p:
                            p.map(partial_inference_simulation, np.arange(N_boot))
                        
                        data_mem, data_no = load_data(inferred_model_directory_bootstrapp + '/' + identifyer, N_boot)
                        
                        #############################################################################################################################
                        #                     Initiate the simulation statistics objects with simulated trajectories
                        #############################################################################################################################
          
                        f = open(predicted_trajectories_directory + '/Trajectories_inferred_no_' + identifyer +".pickle",'rb')
                        Data_array_sim_no_oversampled = pickle.load(f)
                        f.close()
                        
                        f = open(predicted_trajectories_directory + '/Trajectories_inferred_mem_' + identifyer +".pickle",'rb')
                        Data_array_sim_mem_oversampled = pickle.load(f)
                        f.close()
                        
                        Data_sim_no = Multicellular_data(Data_array_sim_no_oversampled, 1/6, tau_inf, factor, factor_divide)
                        Data_sim_mem = Multicellular_data(Data_array_sim_mem_oversampled, 1/6, tau_inf, factor, factor_divide)
                        
                        Simulation_statistics_no = StatisticCalculator(Data_sim_no, True, False, N_boot)
                        autocorrelation_results_sim_no,velocity_correlation_sim_no,distance_distribution_sim_no,velocity_pdf_sim_no,sliding_statistics_sim_no,velocity_correlation_vel_sim_no,behavior_stats_sim_no = Simulation_statistics_no.run_statistic_calculation(bins_r, bins_v, bins_v2, cutoff, thresh_distance, n_cluster_thresh, dT, thresh_flocking, thresh_vel)
                        
                        Simulation_statistics_mem = StatisticCalculator(Data_sim_mem, True, False, N_boot)
                        autocorrelation_results_sim_mem,velocity_correlation_sim_mem,distance_distribution_sim_mem,velocity_pdf_sim_mem,sliding_statistics_sim_mem,velocity_correlation_vel_sim_mem,behavior_stats_sim_mem = Simulation_statistics_mem.run_statistic_calculation(bins_r, bins_v, bins_v2, cutoff, thresh_distance, n_cluster_thresh, dT, thresh_flocking, thresh_vel)
                        
                        
                        #############################################################################################################################
                        #                                         Load all bootstrapped simulation results
                        #############################################################################################################################
                        
                        all_autocorrelation_results_sim_no, all_velocity_correlation_sim_no, all_distance_distribution_sim_no, all_velocity_pdf_sim_no, all_sliding_statistics_sim_no, all_velocity_correlation_vel_sim_no, all_behavior_stats_sim_no = load_statistics(predicted_statistics_directory_bootstrapp + '/Stats_inferred_no_'+identifyer, N_boot)
                        
                        autocorrelation_results_sim_no_bootstrapped = [autocorrelation_results_sim_no[0], np.nanmean(all_autocorrelation_results_sim_no, axis = 0), np.nanstd(all_autocorrelation_results_sim_no, axis = 0)]
                        velocity_correlation_sim_no_bootstrapped = [velocity_correlation_sim_no[0], np.nanmean(all_velocity_correlation_sim_no, axis = 0), np.nanstd(all_velocity_correlation_sim_no, axis = 0)]
                        distance_distribution_sim_no_bootstrapped = [distance_distribution_sim_no[0], np.nanmean(all_distance_distribution_sim_no, axis = 0), np.nanstd(all_distance_distribution_sim_no, axis = 0)]
                        velocity_pdf_sim_no_bootstrapped = [velocity_pdf_sim_no[0], np.nanmean(all_velocity_pdf_sim_no, axis = 0), np.nanstd(all_velocity_pdf_sim_no, axis = 0)]
                        sliding_statistics_sim_no_bootstrapped = [np.nanmean(all_sliding_statistics_sim_no, axis = 0), sliding_statistics_sim_no[1], sliding_statistics_sim_no[2], sliding_statistics_sim_no[3], np.nanstd(all_sliding_statistics_sim_no, axis = 0)]
                        velocity_correlation_vel_sim_no_bootstrapped = [velocity_correlation_vel_sim_no[0], velocity_correlation_vel_sim_no[1], np.nanmean(all_velocity_correlation_vel_sim_no, axis = 0), np.nanstd(all_velocity_correlation_vel_sim_no, axis = 0)]
                        behavior_stats_sim_no_bootstrapped = [np.nanmean(all_behavior_stats_sim_no, axis = 0), behavior_stats_sim_no[1], behavior_stats_sim_no[2], np.nanstd(all_behavior_stats_sim_no, axis = 0)]
                        
                        Simulation_statistics_no.autocorrelation_results = autocorrelation_results_sim_no_bootstrapped
                        Simulation_statistics_no.velocity_correlation = velocity_correlation_sim_no_bootstrapped
                        Simulation_statistics_no.distance_distribution = distance_distribution_sim_no_bootstrapped
                        Simulation_statistics_no.velocity_pdf = velocity_pdf_sim_no_bootstrapped
                        Simulation_statistics_no.sliding_statistics = sliding_statistics_sim_no_bootstrapped
                        Simulation_statistics_no.velocity_correlation_velocity = velocity_correlation_vel_sim_no_bootstrapped
                        Simulation_statistics_no.behavior_stats = behavior_stats_sim_no_bootstrapped
                        
                        f = open(predicted_statistics_directory+'/bootstrapped_sim_stats_no_' + identifyer +".pickle",'wb')
                        pickle.dump([autocorrelation_results_sim_no_bootstrapped,velocity_correlation_sim_no_bootstrapped,distance_distribution_sim_no_bootstrapped,velocity_pdf_sim_no_bootstrapped,sliding_statistics_sim_no_bootstrapped,velocity_correlation_vel_sim_no_bootstrapped,behavior_stats_sim_no_bootstrapped], f)
                        f.close()
                        
                        all_autocorrelation_results_sim_mem, all_velocity_correlation_sim_mem, all_distance_distribution_sim_mem, all_velocity_pdf_sim_mem, all_sliding_statistics_sim_mem, all_velocity_correlation_vel_sim_mem, all_behavior_stats_sim_mem = load_statistics(predicted_statistics_directory_bootstrapp + '/Stats_inferred_mem_'+identifyer, N_boot)
                        
                        autocorrelation_results_sim_mem_bootstrapped = [autocorrelation_results_sim_mem[0], np.nanmean(all_autocorrelation_results_sim_mem, axis = 0), np.nanstd(all_autocorrelation_results_sim_mem, axis = 0)]
                        velocity_correlation_sim_mem_bootstrapped = [velocity_correlation_sim_mem[0], np.nanmean(all_velocity_correlation_sim_mem, axis = 0), np.nanstd(all_velocity_correlation_sim_mem, axis = 0)]
                        distance_distribution_sim_mem_bootstrapped = [distance_distribution_sim_mem[0], np.nanmean(all_distance_distribution_sim_mem, axis = 0), np.nanstd(all_distance_distribution_sim_mem, axis = 0)]
                        velocity_pdf_sim_mem_bootstrapped = [velocity_pdf_sim_mem[0], np.nanmean(all_velocity_pdf_sim_mem, axis = 0), np.nanstd(all_velocity_pdf_sim_mem, axis = 0)]
                        sliding_statistics_sim_mem_bootstrapped = [np.nanmean(all_sliding_statistics_sim_mem, axis = 0), sliding_statistics_sim_mem[1], sliding_statistics_sim_mem[2], sliding_statistics_sim_mem[3], np.nanstd(all_sliding_statistics_sim_mem, axis = 0)]
                        velocity_correlation_vel_sim_mem_bootstrapped = [velocity_correlation_vel_sim_mem[0], velocity_correlation_vel_sim_mem[1], np.nanmean(all_velocity_correlation_vel_sim_mem, axis = 0), np.nanstd(all_velocity_correlation_vel_sim_mem, axis = 0)]
                        behavior_stats_sim_mem_bootstrapped = [np.nanmean(all_behavior_stats_sim_mem, axis = 0), behavior_stats_sim_mem[1], behavior_stats_sim_mem[2], np.nanstd(all_behavior_stats_sim_mem, axis = 0)]
                        
                        Simulation_statistics_mem.autocorrelation_results = autocorrelation_results_sim_mem_bootstrapped
                        Simulation_statistics_mem.velocity_correlation = velocity_correlation_sim_mem_bootstrapped
                        Simulation_statistics_mem.distance_distribution = distance_distribution_sim_mem_bootstrapped
                        Simulation_statistics_mem.velocity_pdf = velocity_pdf_sim_mem_bootstrapped
                        Simulation_statistics_mem.sliding_statistics = sliding_statistics_sim_mem_bootstrapped
                        Simulation_statistics_mem.velocity_correlation_velocity = velocity_correlation_vel_sim_mem_bootstrapped
                        Simulation_statistics_mem.behavior_stats = behavior_stats_sim_mem_bootstrapped
                        
                        f = open(predicted_statistics_directory+'/bootstrapped_sim_stats_mem_' + identifyer +".pickle",'wb')
                        pickle.dump([autocorrelation_results_sim_mem_bootstrapped,velocity_correlation_sim_mem_bootstrapped,distance_distribution_sim_mem_bootstrapped,velocity_pdf_sim_mem_bootstrapped,sliding_statistics_sim_mem_bootstrapped,velocity_correlation_vel_sim_mem_bootstrapped,behavior_stats_sim_mem_bootstrapped], f)
                        f.close()
                    
                    else:
                        
                        f = open(predicted_trajectories_directory + '/Trajectories_inferred_no_' + identifyer +".pickle",'rb')
                        Data_array_sim_no_oversampled = pickle.load(f)
                        f.close()
                        
                        f = open(predicted_trajectories_directory + '/Trajectories_inferred_mem_' + identifyer +".pickle",'rb')
                        Data_array_sim_mem_oversampled = pickle.load(f)
                        f.close()
                        
                        Data_sim_no = Multicellular_data(Data_array_sim_no_oversampled, 1/6, tau_inf, factor, factor_divide)
                        Data_sim_mem = Multicellular_data(Data_array_sim_mem_oversampled, 1/6, tau_inf, factor, factor_divide)
                        
                        Simulation_statistics_no = StatisticCalculator(Data_sim_no, True, False, N_boot)
                        #autocorrelation_results_sim_no,velocity_correlation_sim_no,distance_distribution_sim_no,velocity_pdf_sim_no,sliding_statistics_sim_no,velocity_correlation_vel_sim_no,behavior_stats_sim_no = Simulation_statistics_no.run_statistic_calculation(bins_r, bins_v, bins_v2, cutoff, thresh_distance, n_cluster_thresh, dT, thresh_flocking, thresh_vel)
                        
                        Simulation_statistics_mem = StatisticCalculator(Data_sim_mem, True, False, N_boot)
                        #autocorrelation_results_sim_mem,velocity_correlation_sim_mem,distance_distribution_sim_mem,velocity_pdf_sim_mem,sliding_statistics_sim_mem,velocity_correlation_vel_sim_mem,behavior_stats_sim_mem = Simulation_statistics_mem.run_statistic_calculation(bins_r, bins_v, bins_v2, cutoff, thresh_distance, n_cluster_thresh, dT, thresh_flocking, thresh_vel)
                        
                        f = open(predicted_statistics_directory+'/bootstrapped_sim_stats_no_' + identifyer +".pickle",'rb')
                        autocorrelation_results_sim_no_bootstrapped,velocity_correlation_sim_no_bootstrapped,distance_distribution_sim_no_bootstrapped,velocity_pdf_sim_no_bootstrapped,sliding_statistics_sim_no_bootstrapped,velocity_correlation_vel_sim_no_bootstrapped,behavior_stats_sim_no_bootstrapped = pickle.load(f)
                        f.close()
                        
                        f = open(predicted_statistics_directory+'/bootstrapped_sim_stats_mem_' + identifyer +".pickle",'rb')
                        autocorrelation_results_sim_mem_bootstrapped,velocity_correlation_sim_mem_bootstrapped,distance_distribution_sim_mem_bootstrapped,velocity_pdf_sim_mem_bootstrapped,sliding_statistics_sim_mem_bootstrapped,velocity_correlation_vel_sim_mem_bootstrapped,behavior_stats_sim_mem_bootstrapped = pickle.load(f)
                        f.close()
                        
                        Simulation_statistics_no.autocorrelation_results = autocorrelation_results_sim_no_bootstrapped
                        Simulation_statistics_no.velocity_correlation = velocity_correlation_sim_no_bootstrapped
                        Simulation_statistics_no.distance_distribution = distance_distribution_sim_no_bootstrapped
                        Simulation_statistics_no.velocity_pdf = velocity_pdf_sim_no_bootstrapped
                        Simulation_statistics_no.sliding_statistics = sliding_statistics_sim_no_bootstrapped
                        Simulation_statistics_no.velocity_correlation_velocity = velocity_correlation_vel_sim_no_bootstrapped
                        Simulation_statistics_no.behavior_stats = behavior_stats_sim_no_bootstrapped
                        
                        Simulation_statistics_mem.autocorrelation_results = autocorrelation_results_sim_mem_bootstrapped
                        Simulation_statistics_mem.velocity_correlation = velocity_correlation_sim_mem_bootstrapped
                        Simulation_statistics_mem.distance_distribution = distance_distribution_sim_mem_bootstrapped
                        Simulation_statistics_mem.velocity_pdf = velocity_pdf_sim_mem_bootstrapped
                        Simulation_statistics_mem.sliding_statistics = sliding_statistics_sim_mem_bootstrapped
                        Simulation_statistics_mem.velocity_correlation_velocity = velocity_correlation_vel_sim_mem_bootstrapped
                        Simulation_statistics_mem.behavior_stats = behavior_stats_sim_mem_bootstrapped
                        
                    #############################################################################################################################
                    #                                                   Plotting the summary figure
                    #############################################################################################################################
                    
                    if mode_plotting:
                        
                        plotter = Plotter(Experimental_statistics, basis, inference_results, Simulation_statistics_no, Simulation_statistics_mem, cell_type, factor_divide, v0, x_lim = 150)
                        
                        save_path = plot_results_directory + f'/{cell_type}/{force_type}/order_{order}'
                        mkdir(save_path)
                        
                        plotter.plot_summary_fig(force_type, save_path+f'/summary_fig_percentile_{percentile}_tau_{tau_inf}_beta_{factor}_N_{Nb}_cell_division.png', show = True)
                        
                    
                    #############################################################################################################################
                    #                                                            Evaluation
                    #############################################################################################################################
                    
                    if mode_evaluate:
                        
                        # Initialize the Evaluate class
                        evaluation = Evaluate(Experimental_statistics, Simulation_statistics_no, Simulation_statistics_mem, save_path)
                        
                        # Perform the evaluation
                        evaluation.evaluate(print_results = False, title = f'/evaluation_percentile_{percentile}_tau_{tau_inf}_beta_{factor}_N_{Nb}.png')
                        R2_dic = evaluation.r2_results
                        
                        f = open(evaluation_directory + '/evaluation_weighted_' + identifyer +".pickle",'wb')
                        pickle.dump(R2_dic, f)
                        f.close()
                                            