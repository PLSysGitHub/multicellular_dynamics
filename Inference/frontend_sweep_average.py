"""Main sweep of the paper: infer, reduce, simulate and evaluate every interaction class.

For each cell type, interaction class, polynomial order and number of exponentials, the model is
inferred on 128 bootstrap resamplings, reduced to the basis functions with signal-to-noise ratio > 3,
re-inferred and simulated. Experimental and simulated behavior statistics are saved per bootstrap
realization for model selection (model_selection/). Settings can be overridden through environment
variables (see README).
"""

import os
import sys
from pathlib import Path

# One BLAS thread per worker process: the sweep forks 128 workers, and multithreaded BLAS
# deadlocks after fork (and would oversubscribe the cores).
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_key, "1")

# Data (experimental_data/) and results (inference_results/, log/) are in WORK_DIR, by default the
# repository root.
inference_code_path = Path(__file__).resolve().parent
base_path = os.environ.get("WORK_DIR", str(inference_code_path.parent))

os.chdir(base_path)
sys.path.append(str(inference_code_path))
sys.path.append(str(inference_code_path / "SIFI_markov_memory_v0.3.1"))

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import dill as pickle

from data_processing import Multicellular_data
from analysis import StatisticCalculator
from helper_functions import mkdir, experimental_movie_lengths, match_movie_durations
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
import multiprocess
# The workers read the module-level task list, which requires the fork start method
# (not the default everywhere, e.g. Python >= 3.14 on Linux; not available on Windows).
multiprocess.set_start_method("fork", force=True)
import glob
import logging
import datetime

def configure_logging(name):
    logger = logging.getLogger()
    if logger.hasHandlers():
        logger.handlers.clear()
    logger.setLevel(logging.INFO)
    time = datetime.datetime.now().strftime("%I:%M%p_on_%B_%d,%Y")
    os.makedirs("log", exist_ok=True)
    log_filename = f"log/process_{name}_{time}.log"
    log_file = Path(log_filename)
    if log_file.is_file():
        os.remove(log_filename)
    
    handler = logging.FileHandler(log_filename)
    formatter = logging.Formatter('%(asctime)s [Process %(processName)s] %(levelname)s: %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    
    return log_filename
    
     
# Output folder name and data location
inference_ID = os.environ.get('INFERENCE_ID', 'sweep_average')
data_root = os.environ.get('DATA_ROOT', 'experimental_data')

log_filename = configure_logging(inference_ID)
logger = logging.getLogger()

experimental_stats_directory = f'inference_results/{inference_ID}/experimental_statistics'
mkdir(experimental_stats_directory)

inference_results_directory = "inference_results" 
mkdir(inference_results_directory)

basis_directory = f"inference_results/{inference_ID}/basis"  
mkdir(basis_directory)

inferred_model_directory = f"inference_results/{inference_ID}/inferred_models"
mkdir(inferred_model_directory)

inferred_model_directory_bootstrapp = f"inference_results/{inference_ID}/inferred_models/bootstrapping"
mkdir(inferred_model_directory_bootstrapp)

predicted_statistics_directory = f"inference_results/{inference_ID}/predicted_statistics" 
mkdir(predicted_statistics_directory)

predicted_statistics_directory_bootstrapp = f"inference_results/{inference_ID}/predicted_statistics/bootstrapping"
mkdir(predicted_statistics_directory_bootstrapp)

predicted_trajectories_directory = f"inference_results/{inference_ID}/predicted_trajectories" 
mkdir(predicted_trajectories_directory)

plot_results_directory = f"inference_results/{inference_ID}/plot_results" 
mkdir(plot_results_directory)

evaluation_directory = f"inference_results/{inference_ID}/evaluation_results" 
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
        
    iteration, kernels_2, cell_type, force_type, factor_divide, dim, inferred_model_directory, order, single_cell_order, N_exp, percentile, decay, tau_inf, factor, identifyer, N_particles, oversample, repeats, bins_v, bins_v2, bins_r, thresh_distance, n_cluster_thresh, thresh_flocking, thresh_vel, dT, mode_simulate, rate, N_max, memory, density, N_cell, d_N, d_N_sim, N_cells_stats, d_N_stats = tasks[iteration]
    
    data_path = f"{data_root}/lanes_{cell_type}/Data_full.npy"
    Data_full_exp = np.load(data_path)
    movie_lengths = experimental_movie_lengths(Data_full_exp)  # before Multicellular_data modifies the array
    deltat_exp = 1/6
    kernels_1 = []
  
    Data_exp = Multicellular_data(Data_full_exp, deltat_exp, tau_inf, factor, factor_divide, density, N_cell, d_N)
    processed_ULI_data, processed_ULI_data_mem, T_data, boundary_centre, processed_data_mem_zero, v0 = Data_exp.convert_data_to_ULI(percentile)
    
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
    
    Inference = InferencePerformer(Data_exp, basis, single_cell_order, dim, bootstrapped = True, memory = memory)
    
    # Inference of dynamics
    Inference.perform_inference()
    coef_kernel2, coef_kernel1, boundary_coef, single_cell_coef = Inference.coef_kernel2, Inference.coef_kernel1, Inference.boundary_coef, Inference.single_cell_coef
 
    all_inference_results = [Inference.partial_information, coef_kernel2, coef_kernel1, boundary_coef, single_cell_coef]    

    Inference_results = Inference.inference_results
    
    # Files shared by all realizations are written by realization 0 only
    if iteration == 0:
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
        Data_array_sim, time_sim, time_sim_oversampled = Inference.perform_simulations(N_particles, oversample, repeats, factor_divide, rate, N_max, d_N_sim)
        Data_array_sim_oversampled = Data_array_sim[:,::oversample]*factor_divide
        # one simulated movie per experimental movie, each with the duration of its experimental counterpart
        Data_array_sim_oversampled = match_movie_durations(Data_array_sim_oversampled, movie_lengths)

        Data_sim = Multicellular_data(Data_array_sim_oversampled, Inference.dt_sim*oversample, tau_inf, factor, factor_divide, density, N_cell, d_N)
        
        # Calculation of predicted statistics
        cutoff = v0
        
        Simulation_statistics = StatisticCalculator(Data_sim, True, False, N_boot, N_cells_stats, d_N_stats)
        autocorrelation_results_sim,velocity_correlation_sim,distance_distribution_sim,velocity_pdf_sim,sliding_statistics_sim,behavior_stats_sim, flocking_speed_pdf_sim = Simulation_statistics.run_statistic_calculation(bins_r, bins_v, bins_v2, cutoff, thresh_distance, n_cluster_thresh, dT, thresh_flocking, thresh_vel)
        
        # Save simulated statistics
        f = open(predicted_statistics_directory_bootstrapp + '/Stats_inferred_'+identifyer+f'_{iteration}.pickle','wb')
        pickle.dump([autocorrelation_results_sim,velocity_correlation_sim,distance_distribution_sim,velocity_pdf_sim,sliding_statistics_sim,behavior_stats_sim,flocking_speed_pdf_sim], f)
        f.close()
        
        if iteration == 0:
            f = open(predicted_trajectories_directory + '/Trajectories_inferred_' + identifyer +".pickle",'wb')
            pickle.dump(Data_array_sim_oversampled, f)
            f.close()
        

def compute_experimental_statistics(i):
    
    iteration, cell_type, percentile, factor_divide, N_cell_inf, d_N_inf, N_cells_stats, d_N_stats, density = tasks_exp_stat[i]
    
    data_path = f"{data_root}/lanes_{cell_type}/Data_full.npy"
    Data_full_exp = np.load(data_path)
    deltat_exp = 1/6
    Data_exp = Multicellular_data(Data_full_exp, deltat_exp, 1, 0, factor_divide, density, N_cell_inf, d_N_inf)
    processed_ULI_data, processed_ULI_data_mem, T_data, boundary_centre, processed_data_mem_zero,v0 = Data_exp.convert_data_to_ULI(percentile)
    cutoff = v0
     
    Experimental_statistics = StatisticCalculator(Data_exp, True, True, N_boot, N_cells_stats, d_N_stats)
    autocorrelation_results,velocity_correlation,distance_distribution,velocity_pdf,sliding_statistics,behavior_stats,flocking_speed_pdf = Experimental_statistics.run_statistic_calculation(bins_r, bins_v, bins_v2, cutoff, thresh_distance, n_cluster_thresh, dT, thresh_flocking, thresh_vel)
    
    f = open(experimental_stats_directory+'/'+f'Experimental_statistics_cell_type_{cell_type}_v0_{v0}_N_cells_inf{N_cell_inf}_{iteration}.pickle','wb')
    pickle.dump([autocorrelation_results,velocity_correlation,distance_distribution,velocity_pdf,sliding_statistics, behavior_stats, flocking_speed_pdf], f)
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


def load_statistics(path, N_boot, keep_bootstrap_statistics=True):
    
    all_autocorrelation_results = []
    all_velocity_correlation = []
    all_average_velocity_correlation = []
    all_distance_distribution = []
    all_average_distance_distribution = []
    all_velocity_pdf = []
    all_sliding_statistics = []
    all_behavior_stats = []
    all_flocking_speed_pdf = []
    all_mean_flocking_speed = []
    
    for iteration in range(N_boot):
        
        f = open(path + f'_{iteration}.pickle','rb')
        [autocorrelation_results,velocity_correlation,distance_distribution,velocity_pdf,sliding_statistics, behavior_stats, flocking_speed_pdf] = pickle.load(f)
        f.close()
        
        all_autocorrelation_results.append(autocorrelation_results[1])
        all_velocity_correlation.append(velocity_correlation[1])
        all_average_velocity_correlation.append(velocity_correlation[4])
        all_distance_distribution.append(distance_distribution[1])
        all_average_distance_distribution.append(distance_distribution[3])
        all_velocity_pdf.append(velocity_pdf[1])
        all_sliding_statistics.append(sliding_statistics[0])
        all_behavior_stats.append(behavior_stats[0])
        all_flocking_speed_pdf.append(flocking_speed_pdf[1])
        all_mean_flocking_speed.append(flocking_speed_pdf[3])
        
        if not keep_bootstrap_statistics:
            os.remove(path + f'_{iteration}.pickle')
        
    all_autocorrelation_results = np.stack(all_autocorrelation_results)
    all_velocity_correlation = np.stack(all_velocity_correlation)
    all_average_velocity_correlation = np.stack(all_average_velocity_correlation)
    all_distance_distribution = np.stack(all_distance_distribution)
    all_average_distance_distribution = np.stack(all_average_distance_distribution)
    all_velocity_pdf = np.stack(all_velocity_pdf)
    all_sliding_statistics = np.stack(all_sliding_statistics)
    all_behavior_stats = np.stack(all_behavior_stats)
    all_flocking_speed_pdf = np.stack(all_flocking_speed_pdf)
    all_mean_flocking_speed = np.stack(all_mean_flocking_speed)
    
    return all_autocorrelation_results, all_velocity_correlation, all_distance_distribution, all_velocity_pdf, all_sliding_statistics, all_behavior_stats, all_flocking_speed_pdf, all_average_velocity_correlation, all_average_distance_distribution, all_mean_flocking_speed



single_cell_order = 1
cell_types = os.environ.get("CELL_TYPES", "MCF10A,MDA-MB-231,HT1080").split(",")    
dim = 1
factor_divide = 500
memory = True
density = True
cell_division = True

oversample = 10
N_boot = 128
    
percentiles = {"MCF10A": [99], "MDA-MB-231": [99], "HT1080": [95]}  # v0 is this percentile of |v|

decay = 5

all_force_types = os.environ.get("FORCE_TYPES", "g(dv)_poly;g(dx,dv)_poly;g(vj)_poly;g(dx,vj)_poly;g(vij,vi)_poly;g(dx,vij,vi)_poly;g(vi)_poly;g(dx,vi)_poly;g(dx)_poly").split(";")
n_forces = len(all_force_types)

all_orders = np.array([int(n) for n in os.environ.get("ORDERS", "1,3").split(",")])

N_exps = np.array([int(n) for n in os.environ.get("N_EXPS", "1,2,3,4,5").split(",")])

exponentials = {1: np.array([15])/factor_divide,
                2: np.array([10,25])/factor_divide,
                3: np.array([5,15,25])/factor_divide,
                4: np.array([5,15,25,35])/factor_divide,
                5: np.array([5,15,25,35,45])/factor_divide,
                6: np.array([5,15,25,35,45,55])/factor_divide}

all_memory_params = np.array([int(os.environ.get("MEMORY_PARAMS", "0"))])  # 0: memory parameters from multicellular data; 1: from isolated cells

# Changing these settings requires recomputing the experimental statistics
bins_v = np.arange(0, 110, 10)
bins_v2 = np.arange(0, 110, 5)
bins_r = np.arange(0,240,12)

thresh_distance = 60
n_cluster_thresh = 3
thresh_flocking = 0.5
thresh_vel = 0
dT = 5

mode_calculate_experimental_statistics = True
mode_resimulate = True
mode_evaluate = True
mode_plotting = True
mode_infer = True

number_of_iterations = len(cell_types)*len(all_memory_params)*len(N_exps)*len(all_orders)*len(all_force_types)
iter_count = 1

for i,cell_type in enumerate(cell_types):
    
    if cell_type == "MCF10A":
        d_N_stats = 1
        N_cells_stats = np.arange(3,11,2*d_N_stats) # statistics in bins of N_cells_stats ± d_N_stats cells
        N_cells_inf = [6] # inference from N_cells_inf ± d_N_inf cells
        d_N_inf = 4
        
    elif cell_type == "MDA-MB-231":
        d_N_stats = 1
        N_cells_stats = np.arange(3,9,2*d_N_stats)
        N_cells_inf = [5]
        d_N_inf = 3
        
    elif cell_type == "HT1080":
        d_N_stats = 1
        N_cells_stats = np.arange(4,8,2*d_N_stats)
        N_cells_inf = [5]
        d_N_inf = 3
        
    for l,percentile in enumerate(percentiles[cell_type]):
        
        for N_cell_inf in N_cells_inf:
            
            #############################################################################################################################
            #                                           Load or calculate experimental statistics
            #############################################################################################################################
            
            data_path = f"{data_root}/lanes_{cell_type}/Data_full.npy"
            Data_full_exp = np.load(data_path)
            repeats = Data_full_exp.shape[0]  # one simulated movie per experimental movie
            deltat_exp = 1/6
            Data_exp = Multicellular_data(Data_full_exp, deltat_exp, 1, 0, factor_divide, density, N_cell_inf, d_N_inf)
            
            if Data_exp.enough_data:
                
                processed_ULI_data, processed_ULI_data_mem, T_data, boundary_centre, processed_data_mem_zero, v0 = Data_exp.convert_data_to_ULI(percentile)
                cutoff = v0
                Experimental_statistics = StatisticCalculator(Data_exp, True, False, N_boot, N_cells_stats, d_N_stats)
                
                if mode_calculate_experimental_statistics:
                    
                    logging.info(f"Now calculating experimental statistics for {cell_type}, {percentile}th percentile, and {N_cell_inf} N_cells!")
                    
                    tasks_exp_stat = [(iteration, cell_type, percentile, factor_divide, N_cell_inf, d_N_inf, N_cells_stats, d_N_stats, density) for iteration in range(N_boot)]
                    
                    with Pool(processes=N_boot) as p:
                        p.map(compute_experimental_statistics, np.arange(N_boot))
                    
                    autocorrelation_results,velocity_correlation,distance_distribution,velocity_pdf,sliding_statistics,behavior_stats,flocking_speed_pdf = Experimental_statistics.run_statistic_calculation(bins_r, bins_v, bins_v2, cutoff, thresh_distance, n_cluster_thresh, dT, thresh_flocking, thresh_vel)
                    all_autocorrelation_results, all_velocity_correlation, all_distance_distribution, all_velocity_pdf, all_sliding_statistics, all_behavior_stats, all_flocking_speed_pdf, all_average_velocity_correlation, all_average_distance_distribution, all_mean_flocking_speed = load_statistics(experimental_stats_directory+'/'+f'Experimental_statistics_cell_type_{cell_type}_v0_{v0}_N_cells_inf{N_cell_inf}', N_boot)
            
                    autocorrelation_results_bootstrapped = [autocorrelation_results[0], np.nanmean(all_autocorrelation_results, axis = 0), np.nanstd(all_autocorrelation_results, axis = 0)]
                    velocity_correlation_bootstrapped = [velocity_correlation[0], np.nanmean(all_velocity_correlation, axis = 0), np.nanstd(all_velocity_correlation, axis = 0), velocity_correlation[3], np.nanmean(all_average_velocity_correlation, axis = 0), np.nanstd(all_average_velocity_correlation, axis = 0)]
                    distance_distribution_bootstrapped = [distance_distribution[0], np.nanmean(all_distance_distribution, axis = 0), np.nanstd(all_distance_distribution, axis = 0), np.nanmean(all_average_distance_distribution, axis = 0), np.nanstd(all_average_distance_distribution, axis = 0)]
                    velocity_pdf_bootstrapped = [velocity_pdf[0], np.nanmean(all_velocity_pdf, axis = 0), np.nanstd(all_velocity_pdf, axis = 0)]
                    sliding_statistics_bootstrapped = [np.nanmean(all_sliding_statistics, axis = 0), sliding_statistics[1], sliding_statistics[2], np.nanstd(all_sliding_statistics, axis = 0)]
                    behavior_stats_bootstrapped = [np.nanmean(all_behavior_stats, axis = 0), np.nanstd(all_behavior_stats, axis = 0)]
                    flocking_pdf_bootstrapped = [flocking_speed_pdf[0], np.nanmean(all_flocking_speed_pdf, axis = 0), np.nanstd(all_flocking_speed_pdf, axis = 0), np.nanmean(all_mean_flocking_speed, axis = 0), np.nanstd(all_mean_flocking_speed, axis = 0)]
                    
                    Experimental_statistics.autocorrelation_results = autocorrelation_results_bootstrapped
                    Experimental_statistics.velocity_correlation = velocity_correlation_bootstrapped
                    Experimental_statistics.distance_distribution = distance_distribution_bootstrapped
                    Experimental_statistics.velocity_pdf = velocity_pdf_bootstrapped
                    Experimental_statistics.sliding_statistics = sliding_statistics_bootstrapped
                    Experimental_statistics.behavior_stats = behavior_stats_bootstrapped
                    Experimental_statistics.flocking_speed_pdf = flocking_pdf_bootstrapped
                    
                    f = open(experimental_stats_directory+'/'+f'Experimental_statistics_cell_type_{cell_type}_v0_{v0}_N_cells_inf{N_cell_inf}_bootstrapped.pickle','wb')
                    pickle.dump([autocorrelation_results_bootstrapped,velocity_correlation_bootstrapped,distance_distribution_bootstrapped,velocity_pdf_bootstrapped,sliding_statistics_bootstrapped,behavior_stats_bootstrapped, flocking_pdf_bootstrapped], f)
                    f.close()
                    
                else:
                    
                    logging.info(f"Now loading experimental statistics for {cell_type}, and {percentile}th percentile!")
                    
                    f = open(experimental_stats_directory+'/'+f'Experimental_statistics_cell_type_{cell_type}_v0_{v0}_N_cells_inf{N_cell_inf}_bootstrapped.pickle','rb')
                    autocorrelation_results_bootstrapped,velocity_correlation_bootstrapped,distance_distribution_bootstrapped,velocity_pdf_bootstrapped,sliding_statistics_bootstrapped,behavior_stats_bootstrapped, flocking_pdf_bootstrapped = pickle.load(f)
                    f.close()
                    
                    Experimental_statistics.autocorrelation_results = autocorrelation_results_bootstrapped
                    Experimental_statistics.velocity_correlation = velocity_correlation_bootstrapped
                    Experimental_statistics.distance_distribution = distance_distribution_bootstrapped
                    Experimental_statistics.velocity_pdf = velocity_pdf_bootstrapped
                    Experimental_statistics.sliding_statistics = sliding_statistics_bootstrapped
                    Experimental_statistics.behavior_stats = behavior_stats_bootstrapped
                    Experimental_statistics.flocking_speed_pdf = flocking_pdf_bootstrapped       
                            
                for memory_params in all_memory_params:

                    if cell_type == "MCF10A":
                        
                        if memory_params == 0:
                            tau_inf = 0.5
                            factor = 2.5
                        elif memory_params == 1:
                            tau_inf = 0.8
                            factor = 1.75
                            
                        if cell_division:
                            N_particles = 4
                            d_N_sim = 1
                            N_max = 14
                            rate = 0.013
                        else:
                            N_particles = N_cell_inf
                            d_N_sim = d_N_inf
                            N_max = 15
                            rate = 0
                            
                    elif cell_type == "MDA-MB-231":
                        
                        if memory_params == 0:
                            tau_inf = 1
                            factor = 1.25
                        elif memory_params == 1:
                            tau_inf = 1.4
                            factor = 1.75
                            
                        if cell_division:
                            N_particles = 3
                            d_N_sim = 1
                            N_max = 10
                            rate = 0.016
                        else:
                            N_particles = N_cell_inf
                            d_N_sim = d_N_inf
                            N_max = 15
                            rate = 0
                        
                    elif cell_type == "HT1080":
                        
                        if memory_params == 0:
                            tau_inf = 0.8
                            factor = 0.9
                        elif memory_params == 1:
                            tau_inf = 1.3
                            factor = 1.0

                        if cell_division:
                            N_particles = 4
                            d_N_sim = 1
                            N_max = 7
                            rate = 0.015
                        else:
                            N_particles = N_cell_inf
                            d_N_sim = d_N_inf
                            N_max = 15
                            rate = 0
                    
                    # Memory parameters set explicitly, e.g. for the (tau, beta) grid of frontend_sweep_memory.py
                    if "MEMORY_TAU" in os.environ:
                        tau_inf = float(os.environ["MEMORY_TAU"])
                        factor = float(os.environ["MEMORY_BETA"])

                    for k,order in enumerate(all_orders):
                        for j,force_type in enumerate(all_force_types):
                            for N_exp in N_exps:
                                
                                if mode_infer:
                                    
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
                                    
                                    logging.info(f"Starting inference for order {order}, N_exp {N_exp}, {force_type}, {cell_type}, {percentile}, {memory_params}, and {N_cell_inf}!")
                                    
                                    while converged == False:
                                        
                                        logging.info(f"Inferring for order {order}, N_exp {N_exp}, {force_type}, {cell_type}, {percentile}, {memory_params}, {count}, {N_cell_inf}")
                                        
                                        kernels_2 = compute_kernels(force_type, all_terms_reduced, all_kernel_functions)
            
                                        identifyer = f'cell_type={cell_type}_force_type={force_type}_order={order}_N_exp={N_exp}_percentile_{percentile}_tau_{tau_inf}_beta_{factor}_N_cell_{N_cell_inf}'
                                        mode_simulate = False
                                        tasks = [(i, kernels_2, cell_type, force_type, factor_divide, dim, inferred_model_directory, order, single_cell_order, N_exp, percentile, decay, tau_inf, factor, identifyer, N_particles, oversample, repeats, 
                                                  bins_v, bins_v2, bins_r, thresh_distance, n_cluster_thresh, thresh_flocking, thresh_vel, dT, mode_simulate, rate, N_max, memory, density, N_cell_inf, d_N_inf, d_N_sim, N_cells_stats, d_N_stats) for i in range(N_boot)]
                    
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
                                        f = open(inferred_model_directory + '/final_reduced_inference_results_' + identifyer+".pickle",'wb')
                                        pickle.dump([np.array([data[i][1] for i in range(N_boot)]),average_coefficients,error_coefficients,average_information,error_information,average_boundary,average_single_cell,all_terms_reduced,len(kernels_2)], f)
                                        f.close()
                                        
                                        if np.min(signal_to_noise_coefficients)<3:
                                            min_index = np.argmin(signal_to_noise_coefficients)
                                            removed_term = all_terms_reduced.pop(min_index)
                                            logging.info(rf"Not converged yet, removed the term {str(removed_term)} with uncertainty of {signal_to_noise_coefficients[min_index]} sigma")
                                            count += 1
                                            
                                            if len(all_terms_reduced) > 0:
                                                continue
                                            else:
                                                converged = True
                                                logging.info("None of the coefficients can be inferred! Saving previous model as final model.")
                                                flag = 'not_converged'
                                                
                                                            
                                        else: 
                                            converged = True
                                            logging.info("All the coefficients can be significantly inferred!")
                                            flag = 'converged'
                                            
                                    
                                    f = open(inferred_model_directory + '/inference_results_' + identifyer +".pickle",'rb')
                                    inference_results = pickle.load(f)
                                    f.close()
                                    
                                    f = open(basis_directory + '/' + identifyer +".pickle",'rb')
                                    basis = pickle.load(f)
                                    f.close()
                                    
                                            
                                else:
                                    
                                    logging.info(f"Loading inference for order {order}, N_exp {N_exp}, {force_type}, {cell_type}, {percentile}, {memory_params}, and {N_cell_inf}!")
                                    
                                    identifyer = f'cell_type={cell_type}_force_type={force_type}_order={order}_N_exp={N_exp}_percentile_{percentile}_tau_{tau_inf}_beta_{factor}_N_cell_{N_cell_inf}'  
                                    
                                    f = open(inferred_model_directory + '/final_reduced_inference_results_' + identifyer+".pickle",'rb')
                                    all_coefficients, average_coefficients,error_coefficients,average_information,error_information,average_boundary,average_single_cell,all_terms_reduced,Nb = pickle.load(f)
                                    f.close()
                                    
                                    kernels_2 = compute_kernels(force_type, all_terms_reduced, all_kernel_functions)
                                    
                                    f = open(inferred_model_directory + '/inference_results_' + identifyer +".pickle",'rb')
                                    inference_results = pickle.load(f)
                                    f.close()
                                    
                                    f = open(basis_directory + '/' + identifyer +".pickle",'rb')
                                    basis = pickle.load(f)
                                    f.close()
                                
                                
                                #############################################################################################################################
                                #                                         Perform inference and simulations for the final reduced model
                                #############################################################################################################################
                                
                                try:
                                    flag
                                except NameError:
                                    flag = 'resimulate' 
                
                                if mode_resimulate:
                                    
                                    
                                    logging.info(f"Now starting the inference and simulation for the final model for order {order}, N_exp {N_exp}, {force_type}, {cell_type}, {percentile}, {memory_params}, and {N_cell_inf}!")
                                    
                                    mode_simulate = True
                                    tasks = [(i, kernels_2, cell_type, force_type, factor_divide, dim, inferred_model_directory, order, single_cell_order, N_exp, percentile, decay, tau_inf, factor, identifyer, N_particles, oversample, repeats,
                                              bins_v, bins_v2, bins_r, thresh_distance, n_cluster_thresh, thresh_flocking, thresh_vel, dT, mode_simulate, rate, N_max, memory, density, N_cell_inf, d_N_inf, d_N_sim, N_cells_stats, d_N_stats) for i in range(N_boot)]
                    
                                    with Pool(processes=N_boot) as p:
                                        p.map(partial_inference_simulation, np.arange(N_boot))
                                    
                                    data = load_data(inferred_model_directory_bootstrapp + '/' + identifyer, N_boot)
                                    
                                    #############################################################################################################################
                                    #                     Initiate the simulation statistics objects with simulated trajectories
                                    #############################################################################################################################
                      
                                    f = open(predicted_trajectories_directory + '/Trajectories_inferred_' + identifyer +".pickle",'rb')
                                    Data_array_sim_oversampled = pickle.load(f)
                                    f.close()
                                    
                                    Data_sim = Multicellular_data(Data_array_sim_oversampled, 1/6, tau_inf, factor, factor_divide, density, N_cell_inf, d_N_inf)
                                    
                                    Simulation_statistics = StatisticCalculator(Data_sim, True, False, N_boot, N_cells_stats, d_N_stats)
                                    autocorrelation_results_sim,velocity_correlation_sim,distance_distribution_sim,velocity_pdf_sim,sliding_statistics_sim,behavior_stats_sim, flocking_speed_pdf_sim = Simulation_statistics.run_statistic_calculation(bins_r, bins_v, bins_v2, cutoff, thresh_distance, n_cluster_thresh, dT, thresh_flocking, thresh_vel)
                                    
                                    
                                    #############################################################################################################################
                                    #                                         Load all bootstrapped simulation results
                                    #############################################################################################################################
                                    
                                    all_autocorrelation_results_sim, all_velocity_correlation_sim, all_distance_distribution_sim, all_velocity_pdf_sim, all_sliding_statistics_sim, all_behavior_stats_sim, all_flocking_speed_pdf_sim, all_average_velocity_correlation_sim, all_average_distance_distribution_sim, all_mean_flocking_speed_sim = load_statistics(predicted_statistics_directory_bootstrapp + '/Stats_inferred_'+identifyer, N_boot)
                                    
                                    autocorrelation_results_sim_bootstrapped = [autocorrelation_results_sim[0], np.nanmean(all_autocorrelation_results_sim, axis = 0), np.nanstd(all_autocorrelation_results_sim, axis = 0)]
                                    velocity_correlation_sim_bootstrapped = [velocity_correlation_sim[0], np.nanmean(all_velocity_correlation_sim, axis = 0), np.nanstd(all_velocity_correlation_sim, axis = 0), velocity_correlation_sim[3], np.nanmean(all_average_velocity_correlation_sim, axis = 0), np.nanstd(all_average_velocity_correlation_sim, axis = 0)]
                                    distance_distribution_sim_bootstrapped = [distance_distribution_sim[0], np.nanmean(all_distance_distribution_sim, axis = 0), np.nanstd(all_distance_distribution_sim, axis = 0), np.nanmean(all_average_distance_distribution_sim, axis = 0), np.nanstd(all_average_distance_distribution_sim, axis = 0)]
                                    velocity_pdf_sim_bootstrapped = [velocity_pdf_sim[0], np.nanmean(all_velocity_pdf_sim, axis = 0), np.nanstd(all_velocity_pdf_sim, axis = 0)]
                                    sliding_statistics_sim_bootstrapped = [np.nanmean(all_sliding_statistics_sim, axis = 0), sliding_statistics_sim[1], sliding_statistics_sim[2], np.nanstd(all_sliding_statistics_sim, axis = 0)]
                                    behavior_stats_sim_bootstrapped = [np.nanmean(all_behavior_stats_sim, axis = 0), np.nanstd(all_behavior_stats_sim, axis = 0)]
                                    flocking_pdf_bootstrapped = [flocking_speed_pdf_sim[0], np.nanmean(all_flocking_speed_pdf_sim, axis = 0), np.nanstd(all_flocking_speed_pdf_sim, axis = 0), np.nanmean(all_mean_flocking_speed_sim, axis = 0), np.nanstd(all_mean_flocking_speed_sim, axis = 0)]
                                    
                                    Simulation_statistics.autocorrelation_results = autocorrelation_results_sim_bootstrapped
                                    Simulation_statistics.velocity_correlation = velocity_correlation_sim_bootstrapped
                                    Simulation_statistics.distance_distribution = distance_distribution_sim_bootstrapped
                                    Simulation_statistics.velocity_pdf = velocity_pdf_sim_bootstrapped
                                    Simulation_statistics.sliding_statistics = sliding_statistics_sim_bootstrapped
                                    Simulation_statistics.behavior_stats = behavior_stats_sim_bootstrapped
                                    Simulation_statistics.flocking_speed_pdf = flocking_pdf_bootstrapped
                                    
                                    f = open(predicted_statistics_directory+'/bootstrapped_sim_stats_' + identifyer +".pickle",'wb')
                                    pickle.dump([autocorrelation_results_sim_bootstrapped,velocity_correlation_sim_bootstrapped,distance_distribution_sim_bootstrapped,velocity_pdf_sim_bootstrapped,sliding_statistics_sim_bootstrapped,behavior_stats_sim_bootstrapped, flocking_pdf_bootstrapped], f)
                                    f.close()
                                    
                                
                                else:
                                    
                                    logging.info(f"Now loading the inference and simulation for the final model for order {order}, N_exp {N_exp}, {force_type}, {cell_type}, {percentile}, {memory_params}, and {N_cell_inf}!")
                                    
                                    f = open(predicted_trajectories_directory + '/Trajectories_inferred_' + identifyer +".pickle",'rb')
                                    Data_array_sim_oversampled = pickle.load(f)
                                    f.close()
                                    
                                    Data_sim = Multicellular_data(Data_array_sim_oversampled, 1/6, tau_inf, factor, factor_divide, density, N_cell_inf, d_N_inf)
            
                                    Simulation_statistics = StatisticCalculator(Data_sim, True, False, N_boot, N_cells_stats, d_N_stats)
            
                                    f = open(predicted_statistics_directory+'/bootstrapped_sim_stats_' + identifyer +".pickle",'rb')
                                    autocorrelation_results_sim_bootstrapped,velocity_correlation_sim_bootstrapped,distance_distribution_sim_bootstrapped,velocity_pdf_sim_bootstrapped,sliding_statistics_sim_bootstrapped,behavior_stats_sim_bootstrapped, flocking_pdf_bootstrapped = pickle.load(f)
                                    f.close()
                                
                                    Simulation_statistics.autocorrelation_results = autocorrelation_results_sim_bootstrapped
                                    Simulation_statistics.velocity_correlation = velocity_correlation_sim_bootstrapped
                                    Simulation_statistics.distance_distribution = distance_distribution_sim_bootstrapped
                                    Simulation_statistics.velocity_pdf = velocity_pdf_sim_bootstrapped
                                    Simulation_statistics.sliding_statistics = sliding_statistics_sim_bootstrapped
                                    Simulation_statistics.behavior_stats = behavior_stats_sim_bootstrapped
                                    Simulation_statistics.flocking_speed_pdf = flocking_pdf_bootstrapped
                                    
                                    
                                #############################################################################################################################
                                #                                                   Plotting the summary figure
                                #############################################################################################################################
                                
                                save_path = plot_results_directory + f'/{cell_type}/{force_type}/order_{order}'
                                mkdir(save_path)
                                
                                if mode_plotting:
                                    
                                    plotter = Plotter(Experimental_statistics, basis, inference_results, Simulation_statistics, cell_type, factor_divide, v0, x_lim = 200, N_cells_stats = N_cells_stats)
                                    
                                    plotter.plot_summary_fig(force_type, save_path+f'/summary_fig_percentile_{percentile}_tau_{tau_inf}_beta_{factor}_N_{N_exp}_Nb_{Nb}_N_cell_{N_cell_inf}_{flag}.png', show = True)
                                    
                                
                                #############################################################################################################################
                                #                                                            Evaluation
                                #############################################################################################################################
                                
                                if mode_evaluate:
                                    
                                    # Initialize the Evaluate class
                                    evaluation = Evaluate(Experimental_statistics, Simulation_statistics, save_path, N_cells_stats)
                                    
                                    # Perform the evaluation
                                    evaluation.evaluate(print_results = False, title = f'/evaluation_percentile_{percentile}_tau_{tau_inf}_beta_{factor}_N_{N_exp}_Nb_{Nb}_N_cell_{N_cell_inf}_{flag}.png')
                                    R2_dic = evaluation.r2_results
                                    
                                    f = open(evaluation_directory + '/evaluation_weighted_' + identifyer +".pickle",'wb')
                                    pickle.dump(R2_dic, f)
                                    f.close()
                                    
                                logging.info("Done predicting, evaluating and plotting!")
                                
                                with open(log_filename[:-3]+'txt', "w") as text_file:
                                    text_file.write(f"At {str(iter_count)} of {str(number_of_iterations)} number of iterations!" )
                                iter_count += 1
                                
            else:
                logging.info("Not enough data!")
