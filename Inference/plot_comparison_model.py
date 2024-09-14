import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from helper_functions import get_cell_type_index
from analysis import compute_phase_space_coverage_2D, compute_phase_space_coverage_vij, compute_phase_space_coverage_vivj

class Plotter_model:
    def __init__(self, ExperimentalStatisticCalculator, basis, inference_results, ModelStatisticCalculator, basis_model, inference_results_model, Simulation_statistics_mem, cell_type, interaction):
                
        color_list = plt.get_cmap('Accent').colors
        self.cell_color = color_list[get_cell_type_index(cell_type)]
        self.model_colors = sns.color_palette("Spectral", 100)
        self.cell_type = cell_type
        self.interaction = interaction
        
        self.Data_array = ExperimentalStatisticCalculator.Data_array
        self.Velocity_array = ExperimentalStatisticCalculator.Velocity_array
        self.Pairwise_distances_array = ExperimentalStatisticCalculator.Pairwise_distances_array
        self.Pairwise_relative_velocities_array = ExperimentalStatisticCalculator.Pairwise_relative_velocities_array
        self.velocity_pdf = ExperimentalStatisticCalculator.velocity_pdf
        self.autocorrelation_results = ExperimentalStatisticCalculator.autocorrelation_results
        self.velocity_correlation = ExperimentalStatisticCalculator.velocity_correlation
        self.distance_distribution = ExperimentalStatisticCalculator.distance_distribution
        self.sliding_statistics = ExperimentalStatisticCalculator.sliding_statistics
        self.time_exp_list = ExperimentalStatisticCalculator.time_exp_list
        self.tau = ExperimentalStatisticCalculator.tau_inf
        self.factor = ExperimentalStatisticCalculator.factor
        
        self.dim = inference_results[0]
        self.order = inference_results[1]
        self.coef_kernel2_mem_exp = inference_results[2]
        self.coef_kernel1_mem_exp = inference_results[3]
        self.single_cell_coef_mem_exp = inference_results[5]
        self.coef_kernel2_exp = inference_results[6]
        self.coef_kernel1_exp = inference_results[7]
        self.single_cell_coef_exp = inference_results[9]
        self.basis = basis
        
        self.Data_array_model = ModelStatisticCalculator.Data_array
        self.Velocity_array_model = ModelStatisticCalculator.Velocity_array
        self.Pairwise_distances_array_model = ModelStatisticCalculator.Pairwise_distances_array
        self.Pairwise_relative_velocities_array_model = ModelStatisticCalculator.Pairwise_relative_velocities_array
        self.velocity_pdf_model = ModelStatisticCalculator.velocity_pdf
        self.autocorrelation_results_model = ModelStatisticCalculator.autocorrelation_results
        self.velocity_correlation_model = ModelStatisticCalculator.velocity_correlation
        self.distance_distribution_model = ModelStatisticCalculator.distance_distribution
        self.sliding_statistics_model = ModelStatisticCalculator.sliding_statistics
        
        self.dim_model = inference_results_model[0]
        self.order_model = inference_results_model[1]
        self.coef_kernel2_mem_model = inference_results_model[2]
        self.coef_kernel1_mem_model = inference_results_model[3]
        self.single_cell_coef_mem_model = inference_results_model[5]
        self.coef_kernel2_model = inference_results_model[6]
        self.coef_kernel1_model = inference_results_model[7]
        self.single_cell_coef_model = inference_results_model[9]
        self.basis_model = basis_model
        
        self.time_sim_oversampled_model = ModelStatisticCalculator.time_exp_list
        
        self.Data_array_sim_mem = Simulation_statistics_mem.Data_array
        self.velocity_pdf_sim_mem = Simulation_statistics_mem.velocity_pdf
        self.autocorrelation_results_sim_mem = Simulation_statistics_mem.autocorrelation_results
        self.velocity_correlation_sim_mem = Simulation_statistics_mem.velocity_correlation
        self.distance_distribution_sim_mem = Simulation_statistics_mem.distance_distribution
        self.sliding_statistics_sim_mem = Simulation_statistics_mem.sliding_statistics
                
        
    def plot_summary_fig(self, force_type, save_path, show = False):
        # Create grid for subplots

        s = 14
        r = 27
        c = 56  # Increased columns to make a bit more room on the right
        
        fig = plt.figure()
        fig.set_figheight(1.4 * s / (c / r))
        fig.set_figwidth(1.4 * s)
        plt.style.use('dark_background')
        
        if force_type == "g(r)r+h(r)dv":
            latex_force = r"g(|\Delta r|) \Delta r + h(|\Delta r|)\Delta v"
        
        elif force_type == "g(r)r+h(r,dv)dv":
            latex_force = r"g(\Delta r) \Delta r + h(\Delta r, |\Delta v|)\Delta v"
        
        elif force_type == "g(dx,dv)":
            latex_force = r"g(\Delta x, \Delta v)"
            
        elif force_type == "g(dx,dv)_poly":
            latex_force = r"g(\Delta x, \Delta v)"
        
        elif force_type == "g(dx,vij)+h(dx,vi)":
            latex_force = r"g(\Delta x, \Delta v_{ij}) + h(\Delta x, v_{i})"
            
        elif force_type == "g(dx,vij,vi)":
            latex_force = r"g(\Delta x, \Delta v_{ij}, v_{i})"
        
        elif force_type == "g(dx,vij,vi)_poly":
            latex_force = r"g(\Delta x, \Delta v_{ij}, v_{i})"
            
        elif force_type == "g(dx,vj,vi)":
            latex_force = r"g(\Delta x, v_{j}, v_{i})"
        
        fig.suptitle(rf"$\dot{{v}} = F(X,V) + {latex_force} + M(\tau = {self.tau}, \beta = {self.factor}) + \sigma \eta (t)$", fontsize=20)
        plt.ioff()
        
        ax1a1 = plt.subplot2grid(shape=(r, c), loc=(0, 0), colspan=9, rowspan=5)
        ax1a2 = plt.subplot2grid(shape=(r, c), loc=(5, 0), colspan=9, rowspan=5)
        ax1a3 = plt.subplot2grid(shape=(r, c), loc=(10, 0), colspan=9, rowspan=5)
        ax1b1 = plt.subplot2grid(shape=(r, c), loc=(0, 9), colspan=9, rowspan=5)
        ax1b2 = plt.subplot2grid(shape=(r, c), loc=(5, 9), colspan=9, rowspan=5)
        ax1b3 = plt.subplot2grid(shape=(r, c), loc=(10, 9), colspan=9, rowspan=5)
        ax1c1 = plt.subplot2grid(shape=(r, c), loc=(0, 18), colspan=9, rowspan=5)
        ax1c2 = plt.subplot2grid(shape=(r, c), loc=(5, 18), colspan=9, rowspan=5)
        ax1c3 = plt.subplot2grid(shape=(r, c), loc=(10, 18), colspan=9, rowspan=5)
        
        # Initialize ax2, ax3, ax4, ax42, ax32
        ax2 = plt.subplot2grid(shape=(r, c), loc=(0, 32), colspan=8, rowspan=6)
        ax3 = None
        ax4 = None
        ax42 = None
        
        # Conditional logic for force type
        if force_type == "g(r)r+h(r)dv":
            ax3 = plt.subplot2grid(shape=(r, c), loc=(0, 44), colspan=8, rowspan=6)
            ax4 = plt.subplot2grid(shape=(r, c), loc=(9, 32), colspan=8, rowspan=6)
        elif force_type == "g(r)r+h(r,dv)dv":
            ax3 = plt.subplot2grid(shape=(r, c), loc=(0, 44), colspan=8, rowspan=6)
            ax4 = plt.subplot2grid(shape=(r, c), loc=(9, 32), colspan=8, rowspan=6)
            ax42 = plt.subplot2grid(shape=(r, c), loc=(9, 44), colspan=8, rowspan=6) 
        elif force_type == "g(dx,dv)":
            ax4 = plt.subplot2grid(shape=(r, c), loc=(9, 32), colspan=8, rowspan=6)
            ax42 = plt.subplot2grid(shape=(r, c), loc=(9, 44), colspan=8, rowspan=6)
        elif force_type == "g(dx,dv)_poly":
            ax4 = plt.subplot2grid(shape=(r, c), loc=(9, 32), colspan=8, rowspan=6)
            ax42 = plt.subplot2grid(shape=(r, c), loc=(9, 44), colspan=8, rowspan=6)
        elif force_type == "g(dx,vij) + h(dx, vi)":
            ax4 = plt.subplot2grid(shape=(r, c), loc=(9, 32), colspan=8, rowspan=6)
            ax42 = plt.subplot2grid(shape=(r, c), loc=(9, 44), colspan=8, rowspan=6)
        elif force_type == "g(dx,vij,vi)":
            ax4 = plt.subplot2grid(shape=(r, c), loc=(9, 32), colspan=8, rowspan=6)
            ax42 = plt.subplot2grid(shape=(r, c), loc=(9, 44), colspan=8, rowspan=6) 
        elif force_type == "g(dx,vj,vi)":
            ax4 = plt.subplot2grid(shape=(r, c), loc=(9, 32), colspan=8, rowspan=6)
            ax42 = plt.subplot2grid(shape=(r, c), loc=(9, 44), colspan=8, rowspan=6) 
        elif force_type == "g(dx,vij,vi)_poly":
            ax4 = plt.subplot2grid(shape=(r, c), loc=(9, 32), colspan=8, rowspan=6)
            ax42 = plt.subplot2grid(shape=(r, c), loc=(9, 44), colspan=8, rowspan=6) 
            
        ax5 = plt.subplot2grid(shape=(r, c), loc=(18, 0), colspan=7, rowspan=7)
        ax6 = plt.subplot2grid(shape=(r, c), loc=(18, 12), colspan=7, rowspan=7)
        ax7 = plt.subplot2grid(shape=(r, c), loc=(18, 24), colspan=7, rowspan=7)
        ax8 = plt.subplot2grid(shape=(r, c), loc=(18, 36), colspan=7, rowspan=7)
        ax9 = plt.subplot2grid(shape=(r, c), loc=(18, 48), colspan=7, rowspan=7)
        
                
        ax1a1.set_title(f"{self.cell_type}", color=self.cell_color, fontsize=20)
        ax1b1.set_title(f"{self.interaction}", color=self.model_colors[15], fontsize=20)
        ax1c1.set_title("Inferred", color=self.model_colors[35], fontsize=20)
        
        self.plot_data_trajectories([ax1a1, ax1a2, ax1a3], self.time_exp_list, self.Data_array, self.cell_type, self.cell_color)
        
        self.plot_velocity_pdf(ax5, self.velocity_pdf, self.cell_type, self.cell_color)
        self.plot_auto_correlation(ax6, self.autocorrelation_results, self.cell_type, self.cell_color, ylabel = '$\\Phi(t)/\\Phi(0)$', ylim=(np.e**-3, 1), xlim=(0, 3))
        self.plot_velocity_correlation_vs_distance(ax7, self.velocity_correlation, self.cell_type, self.cell_color)
        self.plot_distance_distribution(ax8, self.distance_distribution, self.cell_type, self.cell_color)
        self.plot_sliding_statistics(ax9, self.sliding_statistics, self.cell_type, self.cell_color, x = 0.5)
                
        self.plot_data_trajectories([ax1b1, ax1b2, ax1b3], self.time_sim_oversampled_model, self.Data_array_model, self.cell_type, self.model_colors[15])
        
        self.plot_velocity_pdf(ax5, self.velocity_pdf_model, self.cell_type, self.model_colors[15])
        self.plot_auto_correlation(ax6, self.autocorrelation_results_model, self.cell_type, self.model_colors[15], ylabel = '$\\Phi(t)/\\Phi(0)$', ylim=(np.e**-3, 1), xlim=(0, 3))
        self.plot_velocity_correlation_vs_distance(ax7, self.velocity_correlation_model, self.cell_type, self.model_colors[15])
        self.plot_distance_distribution(ax8, self.distance_distribution_model, self.cell_type, self.model_colors[15])
        self.plot_sliding_statistics(ax9, self.sliding_statistics_model, self.cell_type, self.model_colors[15], x = 1.5)
        
        self.plot_data_trajectories([ax1c1, ax1c2, ax1c3], self.time_sim_oversampled_model, self.Data_array_sim_mem, self.cell_type, self.model_colors[35])
        
        self.plot_velocity_pdf(ax5, self.velocity_pdf_sim_mem, self.cell_type, self.model_colors[35])
        self.plot_auto_correlation(ax6, self.autocorrelation_results_sim_mem, self.cell_type, self.model_colors[35], ylabel = '$\\Phi(t)/\\Phi(0)$', ylim=(np.e**-3, 1), xlim=(0, 3))
        self.plot_velocity_correlation_vs_distance(ax7, self.velocity_correlation_sim_mem, self.cell_type, self.model_colors[35])
        self.plot_distance_distribution(ax8, self.distance_distribution_sim_mem, self.cell_type, self.model_colors[35])
        self.plot_sliding_statistics(ax9, self.sliding_statistics_sim_mem, self.cell_type, self.model_colors[35], x = 2.5)
        
        ax2.set_ylabel(r"$f_{i}(v)$", fontsize=14)
        ax2.set_xlabel(r"$v$", fontsize=14)
        
        
        if force_type == "g(r)r+h(r,dv)dv":
            x_heatmap = np.linspace(0, 100, 100)
            y_heatmap = np.linspace(0, 100, 100)
        else:
            x_heatmap = np.linspace(-100, 100, 50)
            y_heatmap = np.linspace(-100, 100, 50)
            
        z_heatmap = np.linspace(-60, 60, 9)

        if force_type == "g(r)r+h(r,dv)dv":
            self.Hist = compute_phase_space_coverage_2D(np.abs(self.Pairwise_distances_array), np.abs(self.Pairwise_relative_velocities_array), x_heatmap, y_heatmap)
            self.Hist_model = compute_phase_space_coverage_2D(np.abs(self.Pairwise_distances_array_model), np.abs(self.Pairwise_relative_velocities_array_model), x_heatmap, y_heatmap)
        elif force_type == "g(dx,dv)":
            self.Hist = compute_phase_space_coverage_2D(self.Pairwise_distances_array, self.Pairwise_relative_velocities_array, x_heatmap, y_heatmap)
            self.Hist_model = compute_phase_space_coverage_2D(self.Pairwise_distances_array_model, self.Pairwise_relative_velocities_array_model, x_heatmap, y_heatmap)
        elif force_type == "g(dx,dv)_poly":
            self.Hist = compute_phase_space_coverage_2D(self.Pairwise_distances_array, self.Pairwise_relative_velocities_array, x_heatmap, y_heatmap)
            self.Hist_model = compute_phase_space_coverage_2D(self.Pairwise_distances_array_model, self.Pairwise_relative_velocities_array_model, x_heatmap, y_heatmap)
        elif force_type == "g(dx,vij,vi)":
            self.Hist = compute_phase_space_coverage_vij(self.Pairwise_distances_array, self.Pairwise_relative_velocities_array, self.Velocity_array, x_heatmap, y_heatmap, z_heatmap)
            self.Hist_model = compute_phase_space_coverage_vij(self.Pairwise_distances_array_model, self.Pairwise_relative_velocities_array_model, self.Velocity_array_model, x_heatmap, y_heatmap, z_heatmap)
        elif force_type == "g(dx,vij,vi)_poly":
            self.Hist = compute_phase_space_coverage_vij(self.Pairwise_distances_array, self.Pairwise_relative_velocities_array, self.Velocity_array, x_heatmap, y_heatmap, z_heatmap)
            self.Hist_model = compute_phase_space_coverage_vij(self.Pairwise_distances_array_model, self.Pairwise_relative_velocities_array_model, self.Velocity_array_model, x_heatmap, y_heatmap, z_heatmap)
        elif force_type == "g(dx,vj,vi)":
            self.Hist = compute_phase_space_coverage_vivj(self.Pairwise_distances_array, self.Velocity_array, self.Velocity_array, x_heatmap, y_heatmap, z_heatmap)
            self.Hist_model = compute_phase_space_coverage_vivj(self.Pairwise_distances_array_model, self.Velocity_array_model, self.Velocity_array_model, x_heatmap, y_heatmap, z_heatmap)
            
        data = {
                    'x2': np.linspace(0, 100, 100),
                    'functions_single_cell': [lambda v: v**i for i in range(1, self.order_model+1, 2)],  
                    'single_cell_coef_mem': self.single_cell_coef_mem_exp,
                    'single_cell_coef_mem_model': self.single_cell_coef_mem_model,
                    'x3': np.linspace(0, 100, 100),
                    'functions_kernel1': self.basis_model['kernels_cohesion'],
                    'coef_kernel1_mem': self.coef_kernel1_mem_exp,
                    'coef_kernel1_mem_model': self.coef_kernel1_mem_model,
                    'x4': np.linspace(0, 100, 100),
                    'functions_kernel2': self.basis_model['kernels_alignment'],
                    'coef_kernel2_mem': self.coef_kernel2_mem_exp,
                    'coef_kernel2_mem_model': self.coef_kernel2_mem_model,
                    'x_heatmap': x_heatmap,
                    'y_heatmap': y_heatmap,
                    'z_heatmap': z_heatmap
                }

        self.plot_forces(force_type, self.model_colors, ax2, ax3, ax4, ax42, **data)
        
        if force_type == "g(r)r+h(r)dv":
            ax3.set_ylabel(r"$g(|\Delta r|)\Delta r$", fontsize=14)
            ax3.set_xlabel(r"$|\Delta r|$", fontsize=14)
            ax4.set_ylabel(r"$h(|\Delta r|)$", fontsize=14)
            ax4.set_xlabel(r"$|\Delta r|$", fontsize=14)
        elif force_type == "g(r)r+h(r,dv)dv":
            ax3.set_ylabel(r"$g(|\Delta r|)\Delta r$", fontsize=14)
            ax3.set_xlabel(r"$|\Delta r|$", fontsize=14)
            ax4.set_ylabel(r"$|\Delta v|$", fontsize=14)
            ax4.set_xlabel(r"$|\Delta r|$", fontsize=14)
            ax4.set_title(rf"{self.cell_type}")
            if ax42:
                ax42.set_ylabel(r"$|\Delta v|$", fontsize=14)
                ax42.set_xlabel(r"$|\Delta r|$", fontsize=14)
                ax42.set_title(r"model")
        elif force_type == "g(dx,dv)":
            ax4.set_ylabel(r"$\Delta v$", fontsize=14)
            ax4.set_xlabel(r"$\Delta x$", fontsize=14)
            ax4.set_title(rf"{self.cell_type}")
            if ax42:
                ax42.set_ylabel(r"$\Delta v$", fontsize=14)
                ax42.set_xlabel(r"$\Delta x$", fontsize=14)
                ax42.set_title(r"model")
        elif force_type == "g(dx,dv)_poly":
            ax4.set_ylabel(r"$\Delta v$", fontsize=14)
            ax4.set_xlabel(r"$\Delta x$", fontsize=14)
            ax4.set_title(rf"{self.cell_type}")
            if ax42:
                ax42.set_ylabel(r"$\Delta v$", fontsize=14)
                ax42.set_xlabel(r"$\Delta x$", fontsize=14)
                ax42.set_title(r"model")
        elif force_type == "g(dx,vij) + h(dx, vi)":
            ax4.set_ylabel(r"$v_{i}-v_{j}$", fontsize=14)
            ax4.set_xlabel(r"$\Delta x$", fontsize=14)
            if ax42:
                ax42.set_ylabel(r"$v_{i}+v_{j}$", fontsize=14)
                ax42.set_xlabel(r"$\Delta x$", fontsize=14)        
        elif force_type == "g(dx,vij,vi)":
            
            ax4.set_title(rf"{self.cell_type}")
            ax4.set_ylabel(r"$\Delta v$", fontsize=14)
            ax4.set_xlabel(r"$\Delta x$", fontsize=14)
            if ax42:
                ax42.set_title(r"model")
                ax42.set_ylabel(r"$\Delta v$", fontsize=14)
                ax42.set_xlabel(r"$\Delta x$", fontsize=14)
        elif force_type == "g(dx,vij,vi)_poly":
            ax4.set_title(rf"{self.cell_type}")
            ax4.set_ylabel(r"$\Delta v$", fontsize=14)
            ax4.set_xlabel(r"$\Delta x$", fontsize=14)
            if ax42:
                ax42.set_title(r"model")
                ax42.set_ylabel(r"$\Delta v$", fontsize=14)
                ax42.set_xlabel(r"$\Delta x$", fontsize=14)
        elif force_type == "g(dx,vj,vi)":
            
            ax4.set_title(rf"{self.cell_type}")
            ax4.set_ylabel(r"$v_{j}$", fontsize=14)
            ax4.set_xlabel(r"$\Delta x$", fontsize=14)
            if ax42:
                ax42.set_title(r"model")
                ax42.set_ylabel(r"$v_{j}$", fontsize=14)
                ax42.set_xlabel(r"$\Delta x$", fontsize=14)
                
        plt.savefig(save_path, bbox_inches = "tight", transparent = True, dpi = 200)
        plt.close(fig)



    def plot_velocity_pdf(self, ax, velocity_pdf, cell_type, color):
    
        ax.spines['top'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['right'].set_linewidth(1.5)
        ax.tick_params(labelsize=14, length=6, width=1.5)
        bin_centers, hist, hist_sems = velocity_pdf
        ax.plot(bin_centers, hist, label=cell_type, lw=4, color=color)
        ax.fill_between(bin_centers, hist - hist_sems, hist + hist_sems, color=color, alpha=0.3)
        ax.set_xlabel('$v$', fontsize=16)
        ax.set_ylabel('$P(v)$', fontsize=16)
        ax.set_xlim(0, 100)

        
    def plot_auto_correlation(self, ax, autocorrelation_results, cell_type, color, 
                          ylabel='$\\Phi(t)/\\Phi(0)$', ylim=(np.e**-3, 1), 
                          xlim=(0, 3), yscale='log'):

        ax.hlines(0, -100, 100, lw=2)
        time_exp, normalized_statistic, normalized_sem = autocorrelation_results
    
        ax.plot(time_exp, normalized_statistic, lw=4, zorder=3, label=cell_type, color=color)
        ax.fill_between(time_exp, normalized_statistic - normalized_sem, normalized_statistic + normalized_sem, color=color, alpha=0.3)
        
        if ylim:
            ax.set_ylim(ylim)
        if xlim:
            ax.set_xlim(xlim)
            
        ax.spines['top'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['right'].set_linewidth(1.5)
        ax.tick_params(labelsize=14, length=6, width=1.5)
        ax.set_xlabel('Time $t(h)$', fontsize=16)
        ax.set_ylabel(ylabel, fontsize=16)
        ax.set_yscale(yscale)
        ax.set_xscale('linear')

    def plot_velocity_correlation_vs_distance(self, ax, velocity_corr_results, cell_type, color):
    
        ax.hlines(0, 0, 100, lw=1, color="grey")
        ax.spines['top'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['right'].set_linewidth(1.5)
        ax.tick_params(labelsize=14, length=6, width=1.5)
    
        bins, bin_means, bin_sems = velocity_corr_results
        ax.plot(bins, bin_means, label=cell_type, lw=4, color=color)
        ax.fill_between(bins, bin_means - bin_sems, bin_means + bin_sems, color=color, alpha=0.3)
    
        ax.set_xlabel(r'$\Delta x$', fontsize=16)
        ax.set_ylabel('$<v_{i} v_{j}>$', fontsize=16)
        ax.set_xlim(0, 100)
        
    def plot_distance_distribution(self, ax, distance_distribution, cell_type, color):
    
        ax.spines['top'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['right'].set_linewidth(1.5)
        ax.tick_params(labelsize=14, length=6, width=1.5)
    
        bin_centers, hist, hist_sems = distance_distribution
        ax.plot(bin_centers, hist, label=cell_type, lw=4, color=color)
        ax.fill_between(bin_centers, hist - hist_sems, hist + hist_sems, color=color, alpha=0.3)
    
        ax.set_xlabel(r'$\Delta x$', fontsize=16)
        ax.set_ylabel(r'$P(\Delta x) / P_{0}(\Delta x)$', fontsize=16)
        ax.set_xlim(0, 100)

    def plot_sliding_statistics(self, ax, sliding_statistics, cell_type, color, x):
    
        sliding_frequency, total_sliding_events, total_proximity_times, dots = sliding_statistics
        bar = ax.bar(x, sliding_frequency, color=color)
        ax.scatter(np.repeat(x, len(dots)), dots, zorder=3, alpha=0.5, marker="x", color="grey")
    
        ax.spines['top'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['right'].set_linewidth(1.5)
        ax.tick_params(labelsize=14, length=6, width=1.5, bottom = False, labelbottom = False)
        ax.set_ylabel('Sliding Frequency', fontsize=16)
        ax.set_ylim(0, 1.1)
        ax.set(xticklabels=[])

    def plot_data_trajectories(self, ax_list, time, Data_full, cell_type, color):
        
        for l,ax in enumerate(ax_list):
            for i in range(Data_full.shape[2]):
                ax.plot(time, Data_full[l,:,:,0], lw=1, color = color)
                ax.set_xlim(0,50)
                ax.set_ylim(np.nanmin(Data_full),np.nanmax(Data_full))
                ax.spines['top'].set_linewidth(2)
                ax.spines['bottom'].set_linewidth(2)
                ax.spines['left'].set_linewidth(2)
                ax.spines['right'].set_linewidth(2)
                ax.tick_params(left = False, labelleft = False, bottom = False, labelbottom = False)
            
    def plot_line(self, ax, x, functions, coefficients, color='blue', multiply=1, label=None):
        y = sum(c * f(x) * multiply for f, c in zip(functions, coefficients))
        ax.plot(x, y, color=color, label=label, lw=3)
        ax.spines['top'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['right'].set_linewidth(1.5)
        ax.tick_params(labelsize=14, length=6, width=1.5)
        ax.hlines(0, 0, 100, color="grey")
        ax.set_xlim(np.min(x), np.max(x))

    def plot_heatmap(self, ax, x, y, functions, coefficients, Hist, cmap='viridis'):
        
        
        thresh = 1
        X, Y = np.meshgrid(x, y)
        Z = sum(c * f(X, Y) for f, c in zip(functions, coefficients))
        
        z_min = np.min(Z)
        z_max = np.max(Z)
        limit = max(-z_min, z_max)
        limit = 100
        Z[Hist.T < thresh] = np.nan
        
        c = ax.imshow(Z, aspect='auto', cmap=cmap, extent=(x.min(), x.max(), y.min(), y.max()), origin='lower', vmin=-limit, vmax=limit)

        plt.colorbar(c, ax=ax)

        ax.tick_params(labelsize=14, length=6, width=1.5)
        ax.hlines(0, -100, 100, color="grey")
        ax.vlines(0, -100, 100, color="grey")
        ax.set_xlim(min(x), max(x))
        ax.set_ylim(min(y), max(y))
        
        
    def plot_heatmap_3D_slice(self, ax, x, y, z, functions, coefficients, z_val, Hist, cmap='viridis'):
        
        thresh = 1
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
        
        F = sum(c * f(X, Y, Z) for f, c in zip(functions, coefficients))
                
        # Find the index closest to z_val
        z_idx = np.argmin(np.abs(z - z_val))
    
        # Extract the slice at z_val, 
        F_slice = F[:, :, z_idx]
        
        # Transpose the slice to correct axis orientation .T needed for the 3D case!
        F_slice = F_slice.T
    
        # Get the min and max for the color limits, 
        # Calculate the 10th and 90th percentiles
        F_min = np.percentile(F_slice, 1)
        F_max = np.percentile(F_slice, 99)
        limit = max(-F_min, F_max)
        limit = 100
        F[Hist < thresh] = np.nan
        
        # Plot the heatmap for the slice
        c = ax.imshow(F_slice, aspect='auto', cmap=cmap, extent=(x.min(), x.max(), y.min(), y.max()), origin='lower', vmin=-limit, vmax=limit)
    
        # Add colorbar
        #plt.colorbar(c, ax=ax)
    
        # Customize plot appearance
        ax.tick_params(labelsize=14, length=6, width=1.5)
        ax.hlines(0, y.min(), y.max(), color="grey")
        ax.vlines(0, x.min(), x.max(), color="grey")
        ax.set_xlim(min(x), max(x))
        ax.set_ylim(min(y), max(y))
            
    def plot_forces(self, force_type, colors, ax2, ax3, ax4, ax42=None, **data):

        self.plot_line(ax2, data['x2'], data['functions_single_cell'], data['single_cell_coef_mem'], color=self.cell_color)
        self.plot_line(ax2, data['x2'], data['functions_single_cell'], data['single_cell_coef_mem_model'], color=colors[15])
        
        if force_type == "g(r)r+h(r)dv":
            self.plot_line(ax3, data['x3'], data['functions_kernel1'], data['coef_kernel1_mem'], multiply=data['x3'], color=self.cell_color)
            self.plot_line(ax3, data['x3'], data['functions_kernel1'], data['coef_kernel1_mem_model'], multiply=data['x3'], color=colors[15])
            
            self.plot_line(ax4, data['x4'], data['functions_kernel2'], data['coef_kernel2_mem'], color=self.cell_color)
            self.plot_line(ax4, data['x4'], data['functions_kernel2'], data['coef_kernel2_mem_model'], color=colors[15])

        elif force_type == "g(r)r+h(r,dv)dv":
            self.plot_line(ax3, data['x3'], data['functions_kernel1'], data['coef_kernel1_mem'], multiply=data['x3'], color=self.cell_color)
            self.plot_line(ax3, data['x3'], data['functions_kernel1'], data['coef_kernel1_mem_model'], multiply=data['x3'], color=colors[15])
            
            self.plot_heatmap(ax4, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'], Hist = self.Hist, cmap='bwr')
            self.plot_heatmap(ax42, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem_model'], Hist = self.Hist_model, cmap='bwr')

        elif force_type == "g(dx,dv)":
            self.plot_heatmap(ax4, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'], Hist = self.Hist, cmap='bwr')
            self.plot_heatmap(ax42, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem_model'], Hist = self.Hist_model, cmap='bwr')
            
        elif force_type == "g(dx,dv)_poly":
            self.plot_heatmap(ax4, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'], Hist = self.Hist, cmap='bwr')
            self.plot_heatmap(ax42, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem_model'], Hist = self.Hist_model, cmap='bwr')
            
        elif force_type == "g(dx,vj,vi)" :
            self.plot_heatmap_3D_slice(ax4, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'], z_val = 0, Hist = self.Hist, cmap='bwr')
            self.plot_heatmap_3D_slice(ax42, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem_model'], z_val = 0, Hist = self.Hist_model, cmap='bwr')
            
        elif force_type == "g(dx,vij,vi)":
            self.plot_heatmap_3D_slice(ax4, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'], z_val = 0, Hist = self.Hist, cmap='bwr')
            self.plot_heatmap_3D_slice(ax42, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem_model'], z_val = 0, Hist = self.Hist_model, cmap='bwr')
        
        elif force_type == "g(dx,vij,vi)_poly":
            self.plot_heatmap_3D_slice(ax4, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'], z_val = 0, Hist = self.Hist, cmap='bwr')
            self.plot_heatmap_3D_slice(ax42, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem_model'], z_val = 0, Hist = self.Hist_model, cmap='bwr')
    



class Plotter_mechanistic_model:
    def __init__(self, ExperimentalStatisticCalculator, ModelStatisticCalculator, cell_type, interaction):
                
        color_list = plt.get_cmap('Accent').colors
        self.cell_color = color_list[get_cell_type_index(cell_type)]
        self.model_colors = sns.color_palette("Spectral", 100)
        self.cell_type = cell_type
        self.interaction = interaction
        
        self.Data_array = ExperimentalStatisticCalculator.Data_array
        self.velocity_pdf = ExperimentalStatisticCalculator.velocity_pdf
        self.autocorrelation_results = ExperimentalStatisticCalculator.autocorrelation_results
        self.velocity_correlation = ExperimentalStatisticCalculator.velocity_correlation
        self.distance_distribution = ExperimentalStatisticCalculator.distance_distribution
        self.sliding_statistics = ExperimentalStatisticCalculator.sliding_statistics
        self.time_exp_list = ExperimentalStatisticCalculator.time_exp_list
        self.tau = ExperimentalStatisticCalculator.tau_inf
        self.factor = ExperimentalStatisticCalculator.factor
                
        self.Data_array_model = ModelStatisticCalculator.Data_array
        self.velocity_pdf_model = ModelStatisticCalculator.velocity_pdf
        self.autocorrelation_results_model = ModelStatisticCalculator.autocorrelation_results
        self.velocity_correlation_model = ModelStatisticCalculator.velocity_correlation
        self.distance_distribution_model = ModelStatisticCalculator.distance_distribution
        self.sliding_statistics_model = ModelStatisticCalculator.sliding_statistics
        
        self.time_sim_oversampled_model = ModelStatisticCalculator.time_exp_list

        
    def plot_summary_fig(self, save_path, show = False):
        # Create grid for subplots

        s = 14
        r = 27
        c = 56  # Increased columns to make a bit more room on the right
        
        fig = plt.figure()
        fig.set_figheight(1.4 * s / (c / r))
        fig.set_figwidth(1.4 * s)
        plt.style.use('dark_background')
                        
        ax1a1 = plt.subplot2grid(shape=(r, c), loc=(0, 0), colspan=9, rowspan=5)
        ax1a2 = plt.subplot2grid(shape=(r, c), loc=(5, 0), colspan=9, rowspan=5)
        ax1a3 = plt.subplot2grid(shape=(r, c), loc=(10, 0), colspan=9, rowspan=5)
        
        ax1b1 = plt.subplot2grid(shape=(r, c), loc=(0, 9), colspan=9, rowspan=5)
        ax1b2 = plt.subplot2grid(shape=(r, c), loc=(5, 9), colspan=9, rowspan=5)
        ax1b3 = plt.subplot2grid(shape=(r, c), loc=(10, 9), colspan=9, rowspan=5)
        
        ax1c1 = plt.subplot2grid(shape=(r, c), loc=(0, 18), colspan=9, rowspan=5)
        ax1c2 = plt.subplot2grid(shape=(r, c), loc=(5, 18), colspan=9, rowspan=5)
        ax1c3 = plt.subplot2grid(shape=(r, c), loc=(10, 18), colspan=9, rowspan=5)
        
        ax1d1 = plt.subplot2grid(shape=(r, c), loc=(0, 27), colspan=9, rowspan=5)
        ax1d2 = plt.subplot2grid(shape=(r, c), loc=(5, 27), colspan=9, rowspan=5)
        ax1d3 = plt.subplot2grid(shape=(r, c), loc=(10, 27), colspan=9, rowspan=5)
        
        ax1e1 = plt.subplot2grid(shape=(r, c), loc=(0, 36), colspan=9, rowspan=5)
        ax1e2 = plt.subplot2grid(shape=(r, c), loc=(5, 36), colspan=9, rowspan=5)
        ax1e3 = plt.subplot2grid(shape=(r, c), loc=(10, 36), colspan=9, rowspan=5)
        
        ax1f1 = plt.subplot2grid(shape=(r, c), loc=(0, 45), colspan=9, rowspan=5)
        ax1f2 = plt.subplot2grid(shape=(r, c), loc=(5, 45), colspan=9, rowspan=5)
        ax1f3 = plt.subplot2grid(shape=(r, c), loc=(10, 45), colspan=9, rowspan=5)
   
        ax5 = plt.subplot2grid(shape=(r, c), loc=(18, 0), colspan=7, rowspan=7)
        ax6 = plt.subplot2grid(shape=(r, c), loc=(18, 12), colspan=7, rowspan=7)
        ax7 = plt.subplot2grid(shape=(r, c), loc=(18, 24), colspan=7, rowspan=7)
        ax8 = plt.subplot2grid(shape=(r, c), loc=(18, 36), colspan=7, rowspan=7)
        ax9 = plt.subplot2grid(shape=(r, c), loc=(18, 48), colspan=7, rowspan=7)
        
                
        ax1b1.set_title(f"{self.cell_type}", color=self.cell_color, fontsize=20)
        ax1e1.set_title(f"{self.interaction}", color=self.model_colors[15], fontsize=20)
        
        self.plot_data_trajectories([ax1a1, ax1a2, ax1a3, ax1b1, ax1b2, ax1b3, ax1c1, ax1c2, ax1c3], self.time_exp_list, self.Data_array, self.cell_type, self.cell_color)
        
        self.plot_velocity_pdf(ax5, self.velocity_pdf, self.cell_type, self.cell_color)
        self.plot_auto_correlation(ax6, self.autocorrelation_results, self.cell_type, self.cell_color, ylabel = '$\\Phi(t)/\\Phi(0)$', ylim=(np.e**-3, 1), xlim=(0, 3))
        self.plot_velocity_correlation_vs_distance(ax7, self.velocity_correlation, self.cell_type, self.cell_color)
        self.plot_distance_distribution(ax8, self.distance_distribution, self.cell_type, self.cell_color)
        self.plot_sliding_statistics(ax9, self.sliding_statistics, self.cell_type, self.cell_color, x = 0.5)
                
        self.plot_data_trajectories([ax1d1, ax1d2, ax1d3, ax1e1, ax1e2, ax1e3, ax1f1, ax1f2, ax1f3], self.time_sim_oversampled_model, self.Data_array_model, self.cell_type, self.model_colors[15])
        
        self.plot_velocity_pdf(ax5, self.velocity_pdf_model, self.cell_type, self.model_colors[15])
        self.plot_auto_correlation(ax6, self.autocorrelation_results_model, self.cell_type, self.model_colors[15], ylabel = '$\\Phi(t)/\\Phi(0)$', ylim=(np.e**-3, 1), xlim=(0, 3))
        self.plot_velocity_correlation_vs_distance(ax7, self.velocity_correlation_model, self.cell_type, self.model_colors[15])
        self.plot_distance_distribution(ax8, self.distance_distribution_model, self.cell_type, self.model_colors[15])
        self.plot_sliding_statistics(ax9, self.sliding_statistics_model, self.cell_type, self.model_colors[15], x = 1.5)
                
        plt.savefig(save_path, bbox_inches = "tight", transparent = True, dpi = 200)
        plt.clf()
        plt.close('all')


    def plot_velocity_pdf(self, ax, velocity_pdf, cell_type, color):
    
        ax.spines['top'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['right'].set_linewidth(1.5)
        ax.tick_params(labelsize=14, length=6, width=1.5)
        bin_centers, hist, hist_sems = velocity_pdf
        ax.plot(bin_centers, hist, label=cell_type, lw=4, color=color)
        ax.fill_between(bin_centers, hist - hist_sems, hist + hist_sems, color=color, alpha=0.3)
        ax.set_xlabel('$v$', fontsize=16)
        ax.set_ylabel('$P(v)$', fontsize=16)
        ax.set_xlim(0, 100)

        
    def plot_auto_correlation(self, ax, autocorrelation_results, cell_type, color, 
                          ylabel='$\\Phi(t)/\\Phi(0)$', ylim=(np.e**-3, 1), 
                          xlim=(0, 3), yscale='log'):

        ax.hlines(0, -100, 100, lw=2)
        time_exp, normalized_statistic, normalized_sem = autocorrelation_results
    
        ax.plot(time_exp, normalized_statistic, lw=4, zorder=3, label=cell_type, color=color)
        ax.fill_between(time_exp, normalized_statistic - normalized_sem, normalized_statistic + normalized_sem, color=color, alpha=0.3)
        
        if ylim:
            ax.set_ylim(ylim)
        if xlim:
            ax.set_xlim(xlim)
            
        ax.spines['top'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['right'].set_linewidth(1.5)
        ax.tick_params(labelsize=14, length=6, width=1.5)
        ax.set_xlabel('Time $t(h)$', fontsize=16)
        ax.set_ylabel(ylabel, fontsize=16)
        ax.set_yscale(yscale)
        ax.set_xscale('linear')
        
    def plot_velocity_correlation_vs_distance(self, ax, velocity_corr_results, cell_type, color):
    
        ax.hlines(0, 0, 100, lw=1, color="grey")
        ax.spines['top'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['right'].set_linewidth(1.5)
        ax.tick_params(labelsize=14, length=6, width=1.5)
    
        bins, bin_means, bin_sems = velocity_corr_results
        ax.plot(bins, bin_means, label=cell_type, lw=4, color=color)
        ax.fill_between(bins, bin_means - bin_sems, bin_means + bin_sems, color=color, alpha=0.3)
    
        ax.set_xlabel(r'$\Delta x$', fontsize=16)
        ax.set_ylabel(r'$\langle v_{i} v_{j}\rangle$', fontsize=16)
        ax.set_xlim(0, 100)
        
    def plot_distance_distribution(self, ax, distance_distribution, cell_type, color):
    
        ax.spines['top'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['right'].set_linewidth(1.5)
        ax.tick_params(labelsize=14, length=6, width=1.5)
    
        bin_centers, hist, hist_sems = distance_distribution
        ax.plot(bin_centers, hist, label=cell_type, lw=4, color=color)
        ax.fill_between(bin_centers, hist - hist_sems, hist + hist_sems, color=color, alpha=0.3)
    
        ax.set_xlabel(r'$\Delta x$', fontsize=16)
        ax.set_ylabel(r'$P(\Delta x) / P_{0}(\Delta x)$', fontsize=16)
        ax.set_xlim(0, 100)
        
    def plot_sliding_statistics(self, ax, sliding_statistics, cell_type, color, x):
    
        sliding_frequency, total_sliding_events, total_proximity_times, dots = sliding_statistics
        bar = ax.bar(x, sliding_frequency, color=color)
        ax.scatter(np.repeat(x, len(dots)), dots, zorder=3, alpha=0.5, marker="x", color="grey")
    
        ax.spines['top'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['right'].set_linewidth(1.5)
        ax.tick_params(labelsize=14, length=6, width=1.5, bottom = False, labelbottom = False)
        ax.set_ylabel('Sliding Frequency', fontsize=16)
        ax.set_ylim(0, 1.1)
        ax.set(xticklabels=[])
        
    def plot_data_trajectories(self, ax_list, time, Data_full, cell_type, color):
        
        for l,ax in enumerate(ax_list):
            for i in range(Data_full.shape[2]):
                ax.plot(time, Data_full[l,:,:,0], lw=1, color = color)
                ax.set_xlim(0,50)
                ax.set_ylim(np.nanmin(Data_full),np.nanmax(Data_full))
                ax.spines['top'].set_linewidth(2)
                ax.spines['bottom'].set_linewidth(2)
                ax.spines['left'].set_linewidth(2)
                ax.spines['right'].set_linewidth(2)
                ax.tick_params(left = False, labelleft = False, bottom = False, labelbottom = False)


