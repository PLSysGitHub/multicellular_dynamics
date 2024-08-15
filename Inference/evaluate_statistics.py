import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score

class Evaluate:
    def __init__(self, exp_statistics, sim_statistics_no_memory, sim_statistics_with_memory, bins_vel_corr, bins_dis, bins_vel, save_path, N):
        """
        Initialize the Evaluate class.

        Parameters:
        - exp_statistics: The experimental StatisticCalculator instance.
        - sim_statistics_no_memory: The simulated StatisticCalculator instance for the model without memory.
        - sim_statistics_with_memory: The simulated StatisticCalculator instance for the model with memory.
        - bins_vel_corr: Bins for the velocity correlation vs distance calculation.
        - bins_dis: Bins for the distance distribution calculation.
        - bins_vel: Bins for the velocity PDF calculation.
        """
        self.exp_statistics = exp_statistics
        self.sim_statistics_no_memory = sim_statistics_no_memory
        self.sim_statistics_with_memory = sim_statistics_with_memory
        self.bins_vel_corr = bins_vel_corr
        self.bins_dis = bins_dis
        self.bins_vel = bins_vel
        self.save_path = save_path
        self.N = N
        self.r2_results = {}
        self.final_scores = {}

    def calculate_r2_across_models(self):
        """
        Calculate the R² values for both models (with and without memory) against the experimental data.
        """
        self.r2_results = {
            'Without Memory': {},
            'With memory': {}
        }
    
        # Calculate R² for each statistic
        for model, sim_statistics in zip(self.r2_results.keys(), 
                                         [self.sim_statistics_no_memory, self.sim_statistics_with_memory]):
            
            # Velocity Autocorrelation (Log-transformed)
            y_true = self.exp_statistics.velocity_autocorrelation()[1]
            y_pred = sim_statistics.velocity_autocorrelation()[1]
            mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
            
            # Apply logarithmic transformation, handling non-positive values by masking
            mask2 = (y_true > 0.05) & (y_pred > 0.05)  # Only take positive values for log
            y_true_log = np.log(y_true[mask2])
            y_pred_log = np.log(y_pred[mask2])

            
            self.r2_results[model]['Autocorrelation'] = r2_score(y_true_log, y_pred_log)
            
            # Velocity Correlation vs Distance
            y_true = self.exp_statistics.calculate_velocity_correlation_vs_distance(self.bins_vel_corr)[1]
            y_pred = sim_statistics.calculate_velocity_correlation_vs_distance(self.bins_vel_corr)[1]
            mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
            self.r2_results[model]['Velocity Correlation'] = r2_score(y_true[mask], y_pred[mask])
            
            # Distance Distribution
            y_true = self.exp_statistics.calculate_distance_distribution(self.bins_dis)[1]
            y_pred = sim_statistics.calculate_distance_distribution(self.bins_dis)[1]
            mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
            self.r2_results[model]['Pair Correlation'] = r2_score(y_true[mask], y_pred[mask])
            
            # Velocity PDF
            y_true = self.exp_statistics.calculate_velocity_pdf(self.bins_vel)[1]
            y_pred = sim_statistics.calculate_velocity_pdf(self.bins_vel)[1]
            mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
            self.r2_results[model]['Velocity Distribution'] = r2_score(y_true[mask], y_pred[mask])
            
            # Sliding Stats
            y_true = self.exp_statistics.calculate_sliding_statistics(distance_threshold=30)[0]
            y_pred = sim_statistics.calculate_sliding_statistics(distance_threshold=30)[0]
            self.r2_results[model]['Sliding Frequency'] = 1-(np.abs(y_true-y_pred))/y_true

            
    
        return self.r2_results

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

    def plot_r2_heatmap(self):
        """
        Plot a heatmap of the R² values with a customized appearance.
        """
        # Convert dictionary to DataFrame for plotting
        data = pd.DataFrame(self.r2_results)
        
        # Define the size of the plot with a ratio of width 2 to height 5
        plt.figure(figsize=(4.5, 7.5))
        
        # Plot heatmap with thin black lines to separate the squares
        sns.heatmap(data, annot=True, cmap='RdYlGn', vmin=0, vmax=1, linewidths=0.5, linecolor='black')
        
        # Save the figure with a high DPI for better quality
        plt.savefig(self.save_path + f'/evaluation_N_{self.N}.png', dpi=300, bbox_inches='tight')
        
        # Display the heatmap
        plt.close()

    def evaluate(self):
        """
        Perform the full evaluation process: calculate R², final scores, and plot the heatmap.
        """
        self.calculate_r2_across_models()
        self.calculate_final_scores()
        self.plot_r2_heatmap()
        
        print("Final Scores for Each Model:")
        for model, scores in self.final_scores.items():
            print(f"{model}: Mean R² = {scores['mean_r2']:.3f}, Min R² = {scores['min_r2']:.3f}")