"""R² comparison of experimental and simulated behavior statistics (summary heatmaps of the sweeps)."""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn.metrics

class Evaluate:
    def __init__(self, exp_statistics, sim_statistics, save_path, N_cells_stats):
        """
        Parameters:
        - exp_statistics: experimental StatisticCalculator instance.
        - sim_statistics: simulated StatisticCalculator instance.
        - save_path: folder for the heatmap figure.
        - N_cells_stats: centres of the density bins.
        """
        self.exp_statistics = exp_statistics
        self.sim_statistics = sim_statistics
        self.save_path = save_path
        self.r2_results = {}
        self.final_scores = None
        self.N_cells_stats = N_cells_stats
    
    def calculate_weighted_r2_between_two_statistics(self, stat1, stat2):
        """R² between two sets of behavior statistics per density bin, weighted by their bootstrap errors."""
        
        t_max = 100
        
        r2_dic = {}
        
        # Velocity Autocorrelation (Log-transformed)
        All_R2 = []
        for n,N_cell in enumerate(self.N_cells_stats):
            y_true = stat1.autocorrelation_results[1][n,:t_max]
            y_pred = stat2.autocorrelation_results[1][n,:t_max]
            mask2 = (y_true > 0.05) & (y_pred > 0.05)  # log scale, values above 0.05 only
            y_true_log = np.log(y_true[mask2])
            y_pred_log = np.log(y_pred[mask2])
            error_true = stat1.autocorrelation_results[2][n,:t_max][mask2]
            error_pred = stat2.autocorrelation_results[2][n,:t_max][mask2]
            total_error = np.sqrt((error_true/y_true_log)**2 + (error_pred/y_pred_log)**2)
            mask = ~np.isnan(y_true_log) & ~np.isnan(y_pred_log) & ~np.isnan(total_error) & ~np.isinf(y_true_log) & ~np.isinf(y_pred_log) & ~np.isinf(total_error)
            if len(np.where(mask)[0]) > 0:
                r2 = sklearn.metrics.r2_score(y_true_log[mask], y_pred_log[mask], sample_weight = total_error[mask])
            else:
                r2 = np.nan
            All_R2.append(r2)
        r2_dic['Autocorrelation'] = np.array(All_R2)
        
        
        # Velocity Correlation vs Distance
        All_R2 = []
        for n,N_cell in enumerate(self.N_cells_stats):
            y_true = stat1.velocity_correlation[1][n]
            y_pred = stat2.velocity_correlation[1][n]
            error_true = stat1.velocity_correlation[2][n]
            error_pred = stat2.velocity_correlation[2][n]
            total_error = np.sqrt(error_true**2 + error_pred**2)
            mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
            if len(np.where(mask)[0]) > 0:
                r2 = sklearn.metrics.r2_score(y_true[mask], y_pred[mask], sample_weight = total_error[mask])
            else:
                r2 = np.nan
            All_R2.append(r2)
        r2_dic['Velocity Correlation'] = np.array(All_R2)
    
    
        # Distance Distribution
        All_R2 = []
        for n,N_cell in enumerate(self.N_cells_stats):
            y_true = stat1.distance_distribution[1][n,:15]
            y_pred = stat2.distance_distribution[1][n,:15]
            error_true = stat1.distance_distribution[2][n,:15]
            error_pred = stat2.distance_distribution[2][n,:15]
            total_error = np.sqrt(error_true**2 + error_pred**2)
            mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
            if len(np.where(mask)[0]) > 0:
                r2 = sklearn.metrics.r2_score(y_true[mask], y_pred[mask], sample_weight = total_error[mask])
            else:
                r2 = np.nan
            All_R2.append(r2)
        r2_dic['Pair Correlation'] = np.array(All_R2)
        
        
        # Velocity PDF
        All_R2 = []
        for n,N_cell in enumerate(self.N_cells_stats):
            y_true = stat1.velocity_pdf[1][n]
            y_pred = stat2.velocity_pdf[1][n]
            error_true = stat1.velocity_pdf[2][n]
            error_pred = stat2.velocity_pdf[2][n]
            total_error = np.sqrt(error_true**2 + error_pred**2)
            mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
            if len(np.where(mask)[0]) > 0:
                r2 = sklearn.metrics.r2_score(y_true[mask], y_pred[mask], sample_weight = total_error[mask])
            else:
                r2 = np.nan
            All_R2.append(r2)
        r2_dic['Velocity Distribution'] = np.array(All_R2)
        
        
        # Sliding Stats
        All_R2 = []
        for n,N_cell in enumerate(self.N_cells_stats):
            y_true = stat1.sliding_statistics[0][n]
            y_pred = stat2.sliding_statistics[0][n]
            error_true = stat1.sliding_statistics[3][n]
            error_pred = stat2.sliding_statistics[3][n]
            r2 = 1-(np.abs(y_true-y_pred))/(error_true+error_pred)
            All_R2.append(r2)
        r2_dic['Sliding Frequency'] = np.array(All_R2)
        
        
        # Behavior Stats
        All_R2 = []
        for n,N_cell in enumerate(self.N_cells_stats):
            
            y_true = stat1.behavior_stats[0][n,0]
            y_pred = stat2.behavior_stats[0][n,0]
            error_true = stat1.behavior_stats[1][n,0]
            error_pred = stat2.behavior_stats[1][n,0]
            r2_flock = 1-(np.abs(y_true-y_pred))/(error_true+error_pred)
            
            y_true = stat1.behavior_stats[0][n,2]
            y_pred = stat2.behavior_stats[0][n,2]
            error_true = stat1.behavior_stats[1][n,2]
            error_pred = stat2.behavior_stats[1][n,2]
            r2_non_flock = 1-(np.abs(y_true-y_pred))/(error_true+error_pred)
            
            All_R2.append((r2_flock+r2_non_flock)*0.5)
        r2_dic['Behavior Statistics'] = np.array(All_R2)

        return r2_dic
    
    def calculate_r2_between_experiment_and_models(self):
        """R² values of the simulated statistics against the experimental statistics."""
        
        self.r2_results = {'Sim': {}}
        self.r2_results['Sim'] = self.calculate_weighted_r2_between_two_statistics(self.exp_statistics, self.sim_statistics)
        return self.r2_results

       
    def calculate_final_scores(self):
        """Mean R² over density bins for each statistic."""
        self.final_scores = np.nanmean(np.stack(list(self.r2_results['Sim'].values())), axis = 1)
   
    
    def plot_r2_heatmap(self, title):
        """Heatmap of the mean R² of each statistic."""
        plt.style.use('dark_background')
        
        keys = ['Autocorrelation', 'Velocity Correlation', 'Pair Correlation', 'Velocity Distribution', 'Sliding Frequency', 'Behavior Statistics']
 
        plt.figure(figsize=(4.5, 8.5))
        
        sns.heatmap(self.final_scores.reshape(-1,1), annot=False, cmap='RdYlGn', vmin=0, vmax=1, linewidths=0.5, linecolor='black')
        
        plt.yticks(np.arange(0,6,1), labels = keys, rotation = 0)
        plt.savefig(self.save_path + title, dpi=300, bbox_inches='tight')
        plt.close()
        
    
    def evaluate(self, print_results, title):
        """Calculate R², the mean R² per statistic, and plot the heatmap."""
        self.calculate_r2_between_experiment_and_models()
        self.calculate_final_scores()
        self.plot_r2_heatmap(title)
        
        if print_results:
            
            for key, score in zip(self.r2_results['Sim'], self.final_scores):
                print(f"{key}: mean R² = {score:.3f}")
