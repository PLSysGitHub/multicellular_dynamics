import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn.metrics 

class Evaluate:
    def __init__(self, exp_statistics, sim_statistics_1, sim_statistics_2, save_path):
        """
        Initialize the Evaluate class.

        Parameters:
        - exp_statistics: The experimental StatisticCalculator instance.
        - sim_statistics_no_memory: The simulated StatisticCalculator instance for the model without memory.
        - sim_statistics_with_memory: The simulated StatisticCalculator instance for the model with memory.
        """
        self.exp_statistics = exp_statistics
        self.sim_statistics_1 = sim_statistics_1
        self.sim_statistics_2 = sim_statistics_2
        self.save_path = save_path
        self.r2_results = {}
        self.final_scores = {}   
    
    def calculate_r2_between_two_statistics(self, stat1, stat2):
        
        t_max = 100
        
        r2_dic = {}
        
        # Velocity Autocorrelation (Log-transformed)
        y_true = stat1.autocorrelation_results[1][:t_max]
        y_pred = stat2.autocorrelation_results[1][:t_max]
        mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
        
        # Apply logarithmic transformation, handling non-positive values by masking
        mask2 = (y_true > 0.05) & (y_pred > 0.05)  # Only take positive values for log
        y_true_log = np.log(y_true[mask2])
        y_pred_log = np.log(y_pred[mask2])

        
        r2_dic['Autocorrelation'] = sklearn.metrics.r2_score(y_true_log, y_pred_log)
        
        # Velocity Correlation vs Distance
        y_true = stat1.velocity_correlation[1]
        y_pred = stat2.velocity_correlation[1]
        mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
        r2_dic['Velocity Correlation'] = sklearn.metrics.r2_score(y_true[mask], y_pred[mask])
        
        # Velocity Correlation vs Distance and velocity
        y_true = stat1.velocity_correlation_velocity[2].flatten()
        y_pred = stat2.velocity_correlation_velocity[2].flatten()
        mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
        r2_dic['Velocity Correlation Velocity'] = sklearn.metrics.r2_score(y_true[mask], y_pred[mask])
        
        # Distance Distribution
        y_true = stat1.distance_distribution[1][:15]
        y_pred = stat2.distance_distribution[1][:15]
        mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
        r2_dic['Pair Correlation'] = sklearn.metrics.r2_score(y_true[mask], y_pred[mask])
        
        # Velocity PDF
        y_true = stat1.velocity_pdf[1]
        y_pred = stat2.velocity_pdf[1]
        mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
        r2_dic['Velocity Distribution'] = sklearn.metrics.r2_score(y_true[mask], y_pred[mask])
        
        # Sliding Stats
        y_true = stat1.sliding_statistics[0]
        y_pred = stat2.sliding_statistics[0]
        r2_dic['Sliding Frequency'] = 1-(np.abs(y_true-y_pred))/y_true

        return r2_dic
    
    def calculate_weighted_r2_between_two_statistics(self, stat1, stat2):
        
        t_max = 100
        
        r2_dic = {}
        
        # Velocity Autocorrelation (Log-transformed)
                
        y_true = stat1.autocorrelation_results[1][:t_max]
        y_pred = stat2.autocorrelation_results[1][:t_max]
        
        # Apply logarithmic transformation, handling non-positive values by masking
        mask2 = (y_true > 0.05) & (y_pred > 0.05)  # Only take positive values for log
        y_true_log = np.log(y_true[mask2])
        y_pred_log = np.log(y_pred[mask2])
        error_true = stat1.autocorrelation_results[2][:t_max][mask2]
        error_pred = stat2.autocorrelation_results[2][:t_max][mask2]
        total_error = np.sqrt((error_true/y_true_log)**2 + (error_pred/y_pred_log)**2)
        mask = ~np.isnan(y_true_log) & ~np.isnan(y_pred_log) & ~np.isnan(total_error) & ~np.isinf(y_true_log) & ~np.isinf(y_pred_log) & ~np.isinf(total_error)
        r2_dic['Autocorrelation'] = sklearn.metrics.r2_score(y_true_log[mask], y_pred_log[mask], sample_weight = total_error[mask])

        
        # Velocity Correlation vs Distance
        y_true = stat1.velocity_correlation[1]
        y_pred = stat2.velocity_correlation[1]
        error_true = stat1.velocity_correlation[2]
        error_pred = stat2.velocity_correlation[2]
        total_error = np.sqrt(error_true**2 + error_pred**2)
        mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
        r2_dic['Velocity Correlation'] = sklearn.metrics.r2_score(y_true[mask], y_pred[mask], sample_weight = total_error[mask])
        
        # Velocity Correlation vs Distance and velocity
        y_true = stat1.velocity_correlation_velocity[2].flatten()
        y_pred = stat2.velocity_correlation_velocity[2].flatten()
        error_true = stat1.velocity_correlation_velocity[3].flatten()
        error_pred = stat2.velocity_correlation_velocity[3].flatten()
        total_error = np.sqrt(error_true**2 + error_pred**2)
        mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
        r2_dic['Velocity Correlation Velocity'] = sklearn.metrics.r2_score(y_true[mask], y_pred[mask], sample_weight = total_error[mask])
        
        # Distance Distribution
        y_true = stat1.distance_distribution[1]
        y_pred = stat2.distance_distribution[1]
        error_true = stat1.distance_distribution[2]
        error_pred = stat2.distance_distribution[2]
        
        total_error = np.sqrt(error_true**2 + error_pred**2)
        mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
        r2_dic['Pair Correlation'] = sklearn.metrics.r2_score(y_true[mask], y_pred[mask], sample_weight = total_error[mask])
        
        # Velocity PDF
        y_true = stat1.velocity_pdf[1]
        y_pred = stat2.velocity_pdf[1]
        error_true = stat1.velocity_pdf[2]
        error_pred = stat2.velocity_pdf[2]
        total_error = np.sqrt(error_true**2 + error_pred**2)
        mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
        r2_dic['Velocity Distribution'] = sklearn.metrics.r2_score(y_true[mask], y_pred[mask], sample_weight = total_error[mask])
        
        # Sliding Stats
        y_true = stat1.sliding_statistics[0]
        y_pred = stat2.sliding_statistics[0]
        error_true = stat1.sliding_statistics[4]
        error_pred = stat2.sliding_statistics[4]
        total_error = np.sqrt(error_true**2 + error_pred**2)
        r2_dic['Sliding Frequency'] = 1-((y_true-y_pred)**2)/total_error
        
        # Behavior Stats
        y_true = stat1.behavior_stats[0]
        y_pred = stat2.behavior_stats[0]
        error_true = stat1.behavior_stats[3]
        error_pred = stat2.behavior_stats[3]
        total_error = np.sqrt(error_true**2 + error_pred**2)
        r2_dic['Behavior Statistics'] = sklearn.metrics.r2_score(y_true, y_pred, sample_weight = total_error)

        return r2_dic
    
    def calculate_r2_between_experiment_and_models(self):
        """
        Calculate the R² values for both models (with and without memory) against the experimental data.
        """
        
        self.r2_results = {
            'Without Memory': {},
            'With memory': {}
        }
    
        # Calculate R² for each statistic
        for model, sim_statistics in zip(self.r2_results.keys(), 
                                         [self.sim_statistics_1, self.sim_statistics_2]):
            
            self.r2_results[model] = self.calculate_weighted_r2_between_two_statistics(self.exp_statistics, sim_statistics)
            
        return self.r2_results


    def calculate_r2_between_all_pairs_of_experiment_and_models(self):
        """
        Calculate the R² values for both models (with and without memory) against the experimental data.
        """
                
        self.r2_results_model = {
            'Exp - Model': {},
            'Exp - Inferred': {},
            'Model - Inferred': {}
        }
    
        # Calculate R² for each statistic
        for model in self.r2_results_model.keys():
            
            if model == 'Exp - Model':
                stat1 = self.exp_statistics
                stat2 = self.sim_statistics_1
            elif model == 'Exp - Inferred':
                stat1 = self.exp_statistics
                stat2 = self.sim_statistics_2
            elif model == 'Model - Inferred':
                stat1 = self.sim_statistics_1
                stat2 = self.sim_statistics_2
            
            self.r2_results_model[model] = self.calculate_r2_between_two_statistics(stat1, stat2)

        return self.r2_results_model
       
    
    def calculate_final_scores(self):
        """
        Calculate the final scores for each model based on mean and minimum R² values.
        """
        self.final_scores = {}
        for model, stats in self.r2_results.items():
            r2_values = list(stats.values())
            mean_r2 = np.mean(r2_values)
            min_r2 = np.min(r2_values)
            self.final_scores[model] = {'mean_r2': mean_r2, 'min_r2': min_r2}
        
        return self.final_scores
    
    
    def calculate_final_scores_model(self):
        """
        Calculate the final scores for each model based on mean and minimum R² values.
        """
        self.final_scores_model = {}
        
        for model, stats in self.r2_results_model.items():
            r2_values = list(stats.values())
            mean_r2 = np.mean(r2_values)
            min_r2 = np.min(r2_values)
            self.final_scores_model[model] = {'mean_r2': mean_r2, 'min_r2': min_r2}
                
        return self.final_scores_model
    

    def plot_r2_heatmap(self, title):
        """
        Plot a heatmap of the R² values with a customized appearance.
        """
        plt.style.use('dark_background')
        
        # Convert dictionary to DataFrame for plotting
        data = pd.DataFrame(self.r2_results)
        
        # Define the size of the plot with a ratio of width 2 to height 5
        plt.figure(figsize=(4.5, 8.5))
        
        # Plot heatmap with thin black lines to separate the squares
        sns.heatmap(data, annot=True, cmap='RdYlGn', vmin=0, vmax=1, linewidths=0.5, linecolor='black')
        
        # Save the figure with a high DPI for better quality
        plt.savefig(self.save_path + title, dpi=300, bbox_inches='tight')
        
        # Display the heatmap
        plt.close()
        
        
    def plot_r2_heatmap_model(self, title):
        """
        Plot a heatmap of the R² values with a customized appearance.
        """
        # Convert dictionary to DataFrame for plotting
        data = pd.DataFrame(self.r2_results_model)
        
        # Define the size of the plot with a ratio of width 2 to height 5
        plt.figure(figsize=(5.5, 8.5))
        
        # Plot heatmap with thin black lines to separate the squares
        sns.heatmap(data, annot=True, cmap='RdYlGn', vmin=0, vmax=1, linewidths=0.5, linecolor='black')
        
        # Save the figure with a high DPI for better quality
        plt.savefig(self.save_path + title, dpi=300, bbox_inches='tight')
        
        # Display the heatmap
        plt.close()


    def evaluate(self, print_results, title):
        """
        Perform the full evaluation process: calculate R², final scores, and plot the heatmap.
        """
        self.calculate_r2_between_experiment_and_models()
        self.calculate_final_scores()
        self.plot_r2_heatmap(title)
        
        if print_results:
            
            print("Final Scores for Each Model:")
            for model, scores in self.final_scores.items():
                print(f"{model}: Mean R² = {scores['mean_r2']:.3f}, Min R² = {scores['min_r2']:.3f}")
                
                
    def evaluate_model(self, print_results, title):
        """
        Perform the full evaluation process: calculate R², final scores, and plot the heatmap.
        """
        self.calculate_r2_between_all_pairs_of_experiment_and_models()
        self.calculate_final_scores_model()
        self.plot_r2_heatmap_model(title)
        
        if print_results:
            
            print("Final Scores for Each Model:")
            for model, scores in self.final_scores.items():
                print(f"{model}: Mean R² = {scores['mean_r2']:.3f}, Min R² = {scores['min_r2']:.3f}")
                
                
def calculate_r2_between_inferred_forces(basis, inference_results_exp, inference_results_model, force_type, order):
    
    dim_exp, order_exp, coef_kernel2_mem_exp, coef_kernel1_mem_exp, boundary_coef_mem_exp, single_cell_coef_mem_exp, coef_kernel2_exp, coef_kernel1_exp, boundary_coef_exp, single_cell_coef_exp = inference_results_exp
    dim_model, order_model, coef_kernel2_mem_model, coef_kernel1_mem_model, boundary_coef_mem_model, single_cell_coef_mem_model, coef_kernel2_model, coef_kernel1_model, boundary_coef_model, single_cell_coef_model = inference_results_model
    
    if force_type == "g(r)r+h(r,dv)dv":
        x_heatmap = np.linspace(0, 100, 100)
        y_heatmap = np.linspace(0, 100, 100)
    else:
        x_heatmap = np.linspace(-100, 100, 50)
        y_heatmap = np.linspace(-100, 100, 50)
        
    z_heatmap = np.linspace(-60, 60, 9)
    
    data_exp = {
                'x2': np.linspace(0, 100, 100),
                'functions_single_cell': [lambda v: v**i for i in range(1, order+1, 2)],  
                'single_cell_coef': single_cell_coef_exp,
                'single_cell_coef_mem': single_cell_coef_mem_exp,
                'x3': np.linspace(0, 100, 100),
                'functions_kernel1': basis['kernels_cohesion'],
                'coef_kernel1': coef_kernel1_exp,
                'coef_kernel1_mem': coef_kernel1_mem_exp,
                'x4': np.linspace(0, 100, 100),
                'functions_kernel2': basis['kernels_alignment'],
                'coef_kernel2': coef_kernel2_exp,
                'coef_kernel2_mem': coef_kernel2_mem_exp,
                'x_heatmap': x_heatmap,
                'y_heatmap': y_heatmap,
                'z_heatmap': z_heatmap
            }
    
    data_model = {
                'x2': np.linspace(0, 100, 100),
                'functions_single_cell': [lambda v: v**i for i in range(1, order+1, 2)],  
                'single_cell_coef': single_cell_coef_model,
                'single_cell_coef_mem': single_cell_coef_mem_model,
                'x3': np.linspace(0, 100, 100),
                'functions_kernel1': basis['kernels_cohesion'],
                'coef_kernel1': coef_kernel1_model,
                'coef_kernel1_mem': coef_kernel1_mem_model,
                'x4': np.linspace(0, 100, 100),
                'functions_kernel2': basis['kernels_alignment'],
                'coef_kernel2': coef_kernel2_model,
                'coef_kernel2_mem': coef_kernel2_mem_model,
                'x_heatmap': x_heatmap,
                'y_heatmap': y_heatmap,
                'z_heatmap': z_heatmap
            }
    
    if force_type == "g(r)r+h(r)dv":
        
        F_exp_1 = sum(c * f(data_exp['x3']) for f, c in zip(data_exp['functions_kernel1'], data_exp['coef_kernel1']))
        F_model_1 = sum(c * f(data_model['x3']) for f, c in zip(data_model['functions_kernel1'], data_model['coef_kernel1']))
        
        F_exp_2 = sum(c * f(data_exp['x4']) for f, c in zip(data_exp['functions_kernel2'], data_exp['coef_kernel2']))
        F_model_2 = sum(c * f(data_model['x4']) for f, c in zip(data_model['functions_kernel2'], data_model['coef_kernel2']))
        
        SS_res_1 = np.sum((F_exp_1 - F_model_1)**2)
        SS_tot_1 = np.sum((F_exp_1 - np.nanmean(F_exp_1))**2)
        R2_1 = 1 - SS_res_1/SS_tot_1
        
        SS_res_2 = np.sum((F_exp_2 - F_model_2)**2)
        SS_tot_2 = np.sum((F_exp_2 - np.nanmean(F_exp_2))**2)
        R2_2 = 1 - SS_res_2/SS_tot_2
        
        R2 = np.nanmean([R2_1, R2_2])
        
    elif force_type == "g(r)r+h(r,dv)dv":
        
        F_exp_line = sum(c * f(data_exp['x3']) for f, c in zip(data_exp['functions_kernel1'], data_exp['coef_kernel1']))
        F_model_line = sum(c * f(data_model['x3']) for f, c in zip(data_model['functions_kernel1'], data_model['coef_kernel1']))
                    
        X, Y = np.meshgrid(data_exp['x_heatmap'], data_exp['y_heatmap'])

        F_exp = sum(c * f(X, Y) for f, c in zip(data_exp['functions_kernel2'], data_exp['coef_kernel2_mem']))
        F_model = sum(c * f(X, Y) for f, c in zip(data_model['functions_kernel2'], data_model['coef_kernel2_mem']))
        
        SS_res_1 = np.sum((F_exp_line - F_model_line)**2)
        SS_tot_1 = np.sum((F_exp_line - np.nanmean(F_exp_line))**2)
        R2_1 = 1 - SS_res_1/SS_tot_1
        
        SS_res_2 = np.sum((F_exp - F_model)**2)
        SS_tot_2 = np.sum((F_exp - np.nanmean(F_exp))**2)
        R2_2 = 1 - SS_res_2/SS_tot_2
        
        R2 = np.nanmean([R2_1, R2_2])
        
    elif force_type == "g(dx,dv)":
        
        X, Y = np.meshgrid(data_exp['x_heatmap'], data_exp['y_heatmap'])

        F_exp = sum(c * f(X, Y) for f, c in zip(data_exp['functions_kernel2'], data_exp['coef_kernel2_mem']))
        F_model = sum(c * f(X, Y) for f, c in zip(data_model['functions_kernel2'], data_model['coef_kernel2_mem']))
        
        SS_res = np.sum((F_exp - F_model)**2)
        SS_tot = np.sum((F_exp - np.nanmean(F_exp))**2)
        R2 = 1 - SS_res/SS_tot
        
    elif force_type == "g(dx,dv)_poly":
        
        X, Y = np.meshgrid(data_exp['x_heatmap'], data_exp['y_heatmap'])

        F_exp = sum(c * f(X, Y) for f, c in zip(data_exp['functions_kernel2'], data_exp['coef_kernel2_mem']))
        F_model = sum(c * f(X, Y) for f, c in zip(data_model['functions_kernel2'], data_model['coef_kernel2_mem']))
        
        SS_res = np.sum((F_exp - F_model)**2)
        SS_tot = np.sum((F_exp - np.nanmean(F_exp))**2)
        R2 = 1 - SS_res/SS_tot
    
    elif force_type == "g(dx,vij,vi)":
                
        X, Y, Z = np.meshgrid(data_exp['x_heatmap'], data_exp['y_heatmap'], data_exp['z_heatmap'], indexing='ij')
        
        F_exp = sum(c * f(X, Y, Z) for f, c in zip(data_exp['functions_kernel2'], data_exp['coef_kernel2_mem']))
        F_model = sum(c * f(X, Y, Z) for f, c in zip(data_model['functions_kernel2'], data_model['coef_kernel2_mem']))
    
        SS_res = np.sum((F_exp - F_model)**2)
        SS_tot = np.sum((F_exp - np.nanmean(F_exp))**2)
        R2 = 1 - SS_res/SS_tot
        
    elif force_type == "g(dx,vij,vi)_poly":
                
        X, Y, Z = np.meshgrid(data_exp['x_heatmap'], data_exp['y_heatmap'], data_exp['z_heatmap'], indexing='ij')
        
        F_exp = sum(c * f(X, Y, Z) for f, c in zip(data_exp['functions_kernel2'], data_exp['coef_kernel2_mem']))
        F_model = sum(c * f(X, Y, Z) for f, c in zip(data_model['functions_kernel2'], data_model['coef_kernel2_mem']))
    
        SS_res = np.sum((F_exp - F_model)**2)
        SS_tot = np.sum((F_exp - np.nanmean(F_exp))**2)
        R2 = 1 - SS_res/SS_tot
        
    return R2
                