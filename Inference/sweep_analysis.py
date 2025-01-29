import os
import sys

base_path_bram = "/Users/bramhoogland/Documents/GitHub/multicellular_dynamics2/" #change this path. DO NOT put your working directory inside the git repository
base_path_tom = "C:/Users/tombr/Dropbox/PhD_code/Multicellular_dynamics/"
base_path_tom_linux = "/home/tom/Dropbox/PhD_code/Multicellular_dynamics/"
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
from numpy.random import default_rng
import matplotlib.pyplot as plt
from scipy.stats import norm
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

from pathos.multiprocessing import Pool

plt.style.use('dark_background')

inference_ID = 'basis_reduction_complete_v2'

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
                
        elif force_type == "g(vij,vi)_poly":
            i, j = term[0]
            if j > 0:
                label += " $\\Delta v$" if j == 1 else f" $\\Delta v^{j}$" if label else f"$\\Delta v^{j}$"
            if i > 0:
                label += " $v_{{i}}$" if i == 1 else f" $v_{{i}}^{i}$" if label else f"$v_{{i}}^{i}$"
                    
        elif force_type == "g(vij,vj)_poly":
            i, j = term[0]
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



single_cell_order = 1
cell_types = ['MCF10A', 'MDA-MB-231']    
dim = 1
factor_divide = 500

N_particles = 7
oversample = 30
repeats = 30

bootstrapp = True
N_boot = 128
    
percentiles = np.array([95,99,100])
n_percentiles = len(percentiles)

decay = 5/factor_divide

all_force_types = ["g(dx)_poly", "g(dv)_poly", "g(dx,dv)_poly", "g(vi)_poly", "g(vj)_poly", "g(dx,vi)_poly", "g(dx,vj)_poly", "g(vij,vj)_poly", "g(dx,vij,vj)_poly"]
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

#############################################################################################################################################################################
#                                                                 Reduce the basis to a final inferrable basis
#############################################################################################################################################################################

'''
i = 1                
cell_type = cell_types[i]
j = 1
force_type = all_force_types[j]
k = 1
order = all_orders[k]
l = 1
percentile = percentiles[l]         

if cell_type == "MCF10A":
    tau_inf = 0.5
    factor = 2.5
if cell_type == "MDA-MB-231":
    tau_inf = 1
    factor = 1.25
'''

Average_R2 = np.zeros((len(cell_types),n_forces,len(all_orders),n_percentiles,7))
Cummulative_information = np.zeros((len(cell_types),n_forces,len(all_orders),n_percentiles))
Cummulative_information_non_reciprocal = np.zeros((len(cell_types),n_forces,len(all_orders),n_percentiles))
All_Nbs = np.zeros((len(cell_types),n_forces,len(all_orders),n_percentiles))

for i,cell_type in enumerate(cell_types):
    for j,force_type in enumerate(all_force_types):
            
        if cell_type == "MCF10A":
            tau_inf = 0.5
            factor = 2.5
        if cell_type == "MDA-MB-231":
            tau_inf = 1
            factor = 1.25
                        
        for k,order in enumerate(all_orders):
            for l,percentile in enumerate(percentiles):

                identifyer = f'cell_type={cell_type}_force_type={force_type}_order={order}_N_exp={N_exp}_percentile_{percentile}_tau_{tau_inf}_beta_{factor}'
                
                f = open(inferred_model_directory + '/final_reduced_inference_results_' + identifyer+".pickle",'rb')
                average_coefficients,error_coefficients,average_information,error_information,average_boundary,average_single_cell,all_terms_reduced,Nb = pickle.load(f)
                f.close()
                
                f = open(inferred_model_directory + '/inference_results_' + identifyer +".pickle",'rb')
                Inference_results = pickle.load(f)
                f.close()
                
                '''
                latex_labels = generate_labels(force_type,all_terms_reduced)             
                
                plt.style.use('dark_background')
                fig = plt.figure(figsize = (8,5), dpi = 200)
                ax = fig.add_subplot(211)
                xpos = np.arange(0,len(all_terms_reduced))
                ax.hlines(0,-10,len(xpos)+10, color = 'white', lw = 2)
                ax.plot(xpos, average_coefficients, '.', color = 'green', markersize = 3)
                ax.errorbar(xpos, average_coefficients, error_coefficients, elinewidth = 1, capsize = 2, capthick = 1, ecolor = 'green', lw = 0)
                ax.tick_params(labelsize = 15, bottom = False, labelbottom = False, length = 10, width = 2)
                ax.set_yscale('symlog')
                #ax.set_ylim(-10000,10000)
                #ax.set_yticks([-10000, -100,0,100, 10000])
                ax.set_ylabel('coefficient', fontsize = 20)
                ax.set_xlim(-1,xpos[-1]+1)
                ax.spines['top'].set_linewidth(2)
                ax.spines['bottom'].set_linewidth(2)
                ax.spines['left'].set_linewidth(2)
                ax.spines['right'].set_linewidth(2)
                                        
                ax = fig.add_subplot(212)
                xpos = np.arange(0,len(all_terms_reduced))
                for p,x in enumerate(xpos):
                    if average_information[2:][p]/error_information[2:][p] < 3:
                        ax.bar(x, average_information[2:][p], color = 'red')
                    else:
                        ax.bar(x, average_information[2:][p], color = 'green')
                        
                ax.errorbar(xpos, average_information[2:], error_information[2:], elinewidth = 2, capsize = 6, capthick = 2, ecolor = 'white', lw = 0)
                ax.tick_params(labelsize = 15, length = 10, width = 2)
                ax.set_yscale('linear')
                #ax.set_ylim(0,2000)
                #ax.set_yticks([0,2000])
                ax.set_ylabel('information', fontsize = 20)
                ax.set_xticks(xpos)
                ax.set_xticklabels(latex_labels)
                ax.spines['top'].set_linewidth(2)
                ax.spines['bottom'].set_linewidth(2)
                ax.spines['left'].set_linewidth(2)
                ax.spines['right'].set_linewidth(2)
                ax.set_xlim(-1,xpos[-1]+1)
                plt.xticks(rotation = 45)
                
                
                save_path = plot_results_directory + f'/{cell_type}/{force_type}/order_{order}'
                plt.savefig(save_path + f'/inference_fig_percentile_{percentile}_tau_{tau_inf}_beta_{factor}_N_{Nb}.png', bbox_inches = "tight", transparent = True, dpi = 200)
                plt.close()
                '''
                
                f = open(evaluation_directory + '/evaluation_weighted_' + identifyer +".pickle",'rb')
                R2_dic = pickle.load(f)
                f.close()

                Average_R2[i,j,k,l,:] = np.array(list(R2_dic['With memory'].values()))
                Cummulative_information[i,j,k,l] = np.nansum(average_information[2:])
                
                
                cummulative_information_in_v = 0
                if force_type == "g(dx,vij,vi)_poly":
                    
                    for q,term in enumerate(all_terms_reduced):
                        
                        if term[0][0]>0:
                            cummulative_information_in_v += average_information[2:][q]
                
                Cummulative_information_non_reciprocal[i,j,k,l] = cummulative_information_in_v
                All_Nbs[i,j,k,l] = Nb

#%%

def generate_labels_forces(force_type):
            
    if force_type == "g(dx,vij,vi)_poly":
        label = "$G(\Delta x, \Delta v, v_{i})$"
                
    elif force_type == "g(dx,vij,vj)_poly":
        label = "$G(\Delta x, \Delta v, v_{j})$"
        
    elif force_type == "g(vij,vi)_poly":
        label = "$G(|\Delta x|, \Delta v, v_{i})$"
                
    elif force_type == "g(vij,vj)_poly":
        label = "$G(|\Delta x|, \Delta v, v_{j})$"
        
    elif force_type == "g(dx,dv)_poly":
        label = "$G(\Delta x, \Delta v)$"
            
    elif force_type == "g(dx,vj)_poly":
        label = "$G(\Delta x, v_{j})$"
            
    elif force_type == "g(dx,vi)_poly":
        label = "$G(\Delta x, v_{i})$"
            
    elif force_type == "g(dv)_poly":
        label = "$G(|\Delta x|,\Delta v)$"
        
    elif force_type == "g(dx)_poly":
        label = "$G(\Delta x)$"
            
    elif force_type == "g(vi)_poly":
        label = "$G(|\Delta x|,v_i)$"
        
    elif force_type == "g(vj)_poly":
        label = "$G(|\Delta x|,v_j)$"
                
    return label

           
fig = plt.figure(figsize = (16,6), dpi = 300)

colors_forces = ['#8acd34', '#c3f18b', '#59b1fb', '#f1bb8b', '#f18bd1', '#b32dff', '#8beef1', '#cd3477', '#34cda6', '#fbd459', '#ff9191']


ax = fig.add_subplot(121)
x = 1
all_labels = []
x_positions = []

i = 0
cell_type = 'MCF10A'

for j,force_type in enumerate(all_force_types):
    all_xs = []
    
    for k,order in enumerate(all_orders):
        for l,percentile in enumerate(percentiles):
            all_xs.append(x)
            
            R2 = (Average_R2[i,j,k,l,1] + Average_R2[i,j,k,l,3] + Average_R2[i,j,k,l,5])/3
            Cumm_information = Cummulative_information[i,j,k,l]
            max_info = np.max(Cummulative_information[i])
            
            ax.bar(x, R2, color = colors_forces[j])
            ax.text(x-0.05, -0.23, '$N_b = $'+str(int(All_Nbs[i,j,k,l])), fontsize = 10, color = 'white', rotation = 90)
                
            x += 1
                            
    x_positions.append(np.nanmean(np.array(all_xs)))
    all_labels.append(generate_labels_forces(force_type))
        
        
ax.tick_params(labelsize = 15, length = 10, width = 2, bottom = False, labelbottom = False)
ax.set_yscale('linear')
ax.set_ylabel('average $R^2$', fontsize = 20)
ax.set_ylim(-0.1,1)
ax.spines['top'].set_linewidth(2)
ax.spines['bottom'].set_linewidth(2)
ax.spines['left'].set_linewidth(2)
ax.spines['right'].set_linewidth(2)     
ax.hlines(0,-1,x+1, color = 'white', lw = 2)
ax.set_xlim(0.45,x-0.45)

n = 0
i = 0
for j,force_type in enumerate(all_force_types):
    if n != 0:
        ax.vlines(x_positions[n]-3, -1, 1, color = 'white', lw = 1, linestyle = '--')
    ax.text(x_positions[n]-0.05, 1.1, all_labels[n], fontsize = 10, color = colors_forces[j], rotation = 90)
    n += 1
        
ax.text(10, 1.3, 'MCF10A', fontsize = 15)

#ax.plot([25,27],[0.85,0.85], lw = 1, color = 'white')
#ax.plot([28,30],[0.85,0.85], lw = 1, color = 'white')
#ax.text(25.5, 0.87, '1st order', fontsize = 8, rotation = 90)
#ax.text(28.5, 0.87, '3rd order', fontsize = 8, rotation = 90)

#ax.text(24.75, 0.5, '95th percentile', fontsize = 6, rotation = 90, color = 'red')
#ax.text(25.75, 0.5, '99th percentile', fontsize = 6, rotation = 90, color = 'red')
#ax.text(26.75, 0.5, '100th percentile', fontsize = 6, rotation = 90, color = 'red')



ax = fig.add_subplot(122)
x = 1
all_labels = []
x_positions = []

cell_type = 'MDA-MB-231'
i = 1
for j,force_type in enumerate(all_force_types):
    all_xs = []
    
    for k,order in enumerate(all_orders):
        for l,percentile in enumerate(percentiles):
            all_xs.append(x)
            
            R2 = (Average_R2[i,j,k,l,1] + Average_R2[i,j,k,l,3] + Average_R2[i,j,k,l,5])/3
            Cumm_information = Cummulative_information[i,j,k,l]
            max_info = np.max(Cummulative_information[i])
            
            ax.bar(x, R2, color = colors_forces[j])
            ax.text(x-0.05, -0.23, '$N_b = $'+str(int(All_Nbs[i,j,k,l])), fontsize = 10, color = 'white', rotation = 90)
                                
            x += 1
                            
    x_positions.append(np.nanmean(np.array(all_xs)))
    all_labels.append(generate_labels_forces(force_type))
        
        
ax.tick_params(labelsize = 15, length = 10, width = 2, bottom = False, labelbottom = False, left = False, labelleft = False)
ax.set_yscale('linear')
#ax.set_ylabel('average $R^2$', fontsize = 20)
ax.set_ylim(-0.1,1)
ax.spines['top'].set_linewidth(2)
ax.spines['bottom'].set_linewidth(2)
ax.spines['left'].set_linewidth(2)
ax.spines['right'].set_linewidth(2)     
ax.hlines(0,-1,x+1, color = 'white', lw = 2)
ax.set_xlim(0.45,x-0.45)


n = 0
i = 1
for j,force_type in enumerate(all_force_types):
    if n != 0:
        ax.vlines(x_positions[n]-3, -1, 1, color = 'white', lw = 1, linestyle = '--')
    ax.text(x_positions[n]-0.05, 1.1, all_labels[n], fontsize = 10, color = colors_forces[j], rotation = 90)
    n += 1
        
ax.text(8, 1.3, 'MDA-MB-231', fontsize = 15)

plt.subplots_adjust(wspace = 0.05)
 
plt.savefig('R2_summary_fig.png', bbox_inches = "tight", transparent = True, dpi = 200)
plt.show()
plt.close()   
                
                
                
                
                
                
                
                
                
                
                
                