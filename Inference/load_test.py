import os
import sys

base_path_bram = "/Users/bramhoogland/Documents/GitHub/multicellular_dynamics/" #change this path. DO NOT put your working directory inside the git repository
base_path_tom = "C:/Users/tombr/Dropbox/PhD_code/Multicellular_dynamics/"
base_path = base_path_tom

os.chdir(base_path)
path_to_rep =  base_path + 'multicellular_dynamics/Inference'
sys.path.append(path_to_rep)
path_to_ULI = base_path + 'multicellular_dynamics/Inference/SIFI_markov_memory_v0.3.1/'
sys.path.append(path_to_ULI)

import dill as pickle

from helper_functions import mkdir

single_cell_order = 1
force_type = "g(r)r+h(r)dv"
cell_type = 'MCF10A'
N = 6

inference_results_directory = base_path + "inference_results" 
mkdir(inference_results_directory)

inferred_model_directory = base_path + "inference_results/inferred_models" 
mkdir(inferred_model_directory)

identifyer = f'cell_type={cell_type}_force_type={force_type}_number_of_basis_functions={N}_single_cell_order={single_cell_order}'

with open(inferred_model_directory + '/' + identifyer +".pickle",'rb') as f:
    Inference = pickle.load(f)