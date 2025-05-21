import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from helper_functions import get_cell_type_index
from analysis import compute_phase_space_coverage_2D, compute_phase_space_coverage_2D_vi, compute_phase_space_coverage_2D_vj, compute_phase_space_coverage_vij, compute_phase_space_coverage_vivj, compute_phase_space_coverage_vij_vj

class Plotter:
    def __init__(self, StatisticCalculator, basis, inference_results, Simulation_statistics, cell_type, factor_divide, v0, x_lim, N_cells_stats):
                
        color_list = ['#55b93a','#3ab9b5','#ff5733']
        self.cell_color = color_list[get_cell_type_index(cell_type)]
        self.model_colors = sns.color_palette("Spectral", 100)
        self.cell_type = cell_type
        self.factor_divide = factor_divide
        self.v0 = v0
        self.x_lim = x_lim
        self.N_cells_stats = N_cells_stats
        
        self.Data_array = StatisticCalculator.Data_array
        self.Velocity_array = StatisticCalculator.Velocity_array
        self.Pairwise_distances_array = StatisticCalculator.Pairwise_distances_array
        self.Pairwise_relative_velocities_array = StatisticCalculator.Pairwise_relative_velocities_array
        self.velocity_pdf = StatisticCalculator.velocity_pdf
        self.autocorrelation_results = StatisticCalculator.autocorrelation_results
        self.velocity_correlation = StatisticCalculator.velocity_correlation
        self.distance_distribution = StatisticCalculator.distance_distribution
        self.sliding_statistics = StatisticCalculator.sliding_statistics
        self.behavior_stats = StatisticCalculator.behavior_stats
        self.time_exp_list = StatisticCalculator.time_exp_list
        
        self.Data_array_sim = Simulation_statistics.Data_array
        self.velocity_pdf_sim = Simulation_statistics.velocity_pdf
        self.autocorrelation_results_sim = Simulation_statistics.autocorrelation_results
        self.velocity_correlation_sim = Simulation_statistics.velocity_correlation
        self.distance_distribution_sim = Simulation_statistics.distance_distribution
        self.sliding_statistics_sim = Simulation_statistics.sliding_statistics
        self.behavior_stats_sim = Simulation_statistics.behavior_stats
        self.time_sim_oversampled = Simulation_statistics.time_exp_list
        
        if inference_results:
            self.dim = inference_results[0]
            self.order = inference_results[1]
            self.coef_kernel2 = inference_results[2]
            self.coef_kernel1 = inference_results[3]
            self.single_cell_coef = inference_results[5]
            self.basis = basis
            self.tau = StatisticCalculator.tau_inf
            self.factor = StatisticCalculator.factor
        
        
    def plot_summary_fig(self, force_type, save_path, show = False):
        # Create grid for subplots

        s = 14
        r = 27
        c = 56  # Increased columns to make a bit more room on the right
        
        fig = plt.figure()
        fig.set_figheight(1.4 * s / (c / r))
        fig.set_figwidth(1.4 * s)
        plt.style.use('dark_background')
        
        if force_type == "g(dx)_poly":
            latex_force = r"g(\Delta x)"
            
        elif force_type == "g(dv)_poly":
            latex_force = r"g(|\Delta x|,\Delta v)"
            
        elif force_type == "g(vi)_poly":
            latex_force = r"g(|\Delta x|,v_i)"
            
        elif force_type == "g(vj)_poly":
            latex_force = r"g(|\Delta x|,v_j)"
            
        elif force_type == "g(r)r+h(r)dv":
            latex_force = r"g(|\Delta r|) \Delta r + h(|\Delta r|)\Delta v"
        
        elif force_type == "g(r)r+h(r,dv)dv":
            latex_force = r"g(\Delta r) \Delta r + h(\Delta r, |\Delta v|)\Delta v"
        
        elif force_type == "g(dx,dv)":
            latex_force = r"g(\Delta x, \Delta v)"
            
        elif force_type == "g(dx,dv)_poly":
            latex_force = r"g(\Delta x, \Delta v)"
            
        elif force_type == "g(dx,vi)_poly":
            latex_force = r"g(\Delta x, v_i)"
        
        elif force_type == "g(dx,vj)_poly":
            latex_force = r"g(\Delta x, v_j)"
        
        elif force_type == "g(dx,vij)+h(dx,vi)":
            latex_force = r"g(\Delta x, \Delta v_{ij}) + h(\Delta x, v_{i})"
            
        elif force_type == "g(dx,vij,vi)":
            latex_force = r"g(\Delta x, \Delta v_{ij}, v_{i})"
        
        elif force_type == "g(dx,vij,vi)_poly":
            latex_force = r"g(\Delta x, \Delta v_{ij}, v_{i})"
            
        elif force_type == "g(dx,vij,vj)_poly":
            latex_force = r"g(\Delta x, \Delta v_{ij}, v_{j})"
            
        elif force_type == "g(vij,vi)_poly":
            latex_force = r"g(|\Delta x|, \Delta v_{ij}, v_{i})"
            
        elif force_type == "g(vij,vj)_poly":
            latex_force = r"g(|\Delta x|, \Delta v_{ij}, v_{j})"
            
        elif force_type == "g(dx,vi,vj)_poly":
            latex_force = r"g(\Delta x, \Delta v_{i}, v_{j})"
            
        elif force_type == "g(vi,vj)_poly":
            latex_force = r"g(|\Delta x|, \Delta v_{i}, v_{j})"
        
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
        if force_type == "g(dx)_poly":
            ax3 = plt.subplot2grid(shape=(r, c), loc=(0, 44), colspan=8, rowspan=6)
        elif force_type == "g(dv)_poly":
            ax4 = plt.subplot2grid(shape=(r, c), loc=(9, 32), colspan=8, rowspan=6)
        elif force_type == "g(vi)_poly":
            ax4 = plt.subplot2grid(shape=(r, c), loc=(9, 32), colspan=8, rowspan=6)
        elif force_type == "g(vj)_poly":
            ax4 = plt.subplot2grid(shape=(r, c), loc=(9, 32), colspan=8, rowspan=6)
        elif force_type == "g(r)r+h(r)dv":
            ax3 = plt.subplot2grid(shape=(r, c), loc=(0, 44), colspan=8, rowspan=6)
            ax4 = plt.subplot2grid(shape=(r, c), loc=(9, 32), colspan=8, rowspan=6)
        elif force_type == "g(r)r+h(r,dv)dv":
            ax3 = plt.subplot2grid(shape=(r, c), loc=(0, 44), colspan=8, rowspan=6)
            ax4 = plt.subplot2grid(shape=(r, c), loc=(9, 32), colspan=8, rowspan=6)
        elif force_type == "g(dx,dv)":
            ax4 = plt.subplot2grid(shape=(r, c), loc=(9, 32), colspan=8, rowspan=6)
        elif force_type == "g(dx,dv)_poly":
            ax4 = plt.subplot2grid(shape=(r, c), loc=(9, 32), colspan=8, rowspan=6)
        elif force_type == "g(dx,vi)_poly":
            ax4 = plt.subplot2grid(shape=(r, c), loc=(9, 32), colspan=8, rowspan=6)
        elif force_type == "g(dx,vj)_poly":
            ax4 = plt.subplot2grid(shape=(r, c), loc=(9, 32), colspan=8, rowspan=6)
        elif force_type == "g(dx,vij)+h(dx,vi)":
            ax4 = plt.subplot2grid(shape=(r, c), loc=(9, 32), colspan=8, rowspan=6)
        elif force_type == "g(dx,vij,vi)":
            ax3 = plt.subplot2grid(shape=(r, c), loc=(0, 44), colspan=8, rowspan=6)
            ax4 = plt.subplot2grid(shape=(r, c), loc=(9, 32), colspan=8, rowspan=6)
            ax42 = plt.subplot2grid(shape=(r, c), loc=(9, 44), colspan=8, rowspan=6)
        elif force_type == "g(dx,vij,vi)_poly":
            ax3 = plt.subplot2grid(shape=(r, c), loc=(0, 44), colspan=8, rowspan=6)
            ax4 = plt.subplot2grid(shape=(r, c), loc=(9, 32), colspan=8, rowspan=6)
            ax42 = plt.subplot2grid(shape=(r, c), loc=(9, 44), colspan=8, rowspan=6)
        elif force_type == "g(dx,vij,vj)_poly":
            ax3 = plt.subplot2grid(shape=(r, c), loc=(0, 44), colspan=8, rowspan=6)
            ax4 = plt.subplot2grid(shape=(r, c), loc=(9, 32), colspan=8, rowspan=6)
            ax42 = plt.subplot2grid(shape=(r, c), loc=(9, 44), colspan=8, rowspan=6)
        elif force_type == "g(vij,vi)_poly":
            ax3 = plt.subplot2grid(shape=(r, c), loc=(0, 44), colspan=8, rowspan=6)
            ax4 = plt.subplot2grid(shape=(r, c), loc=(9, 32), colspan=8, rowspan=6)
            ax42 = plt.subplot2grid(shape=(r, c), loc=(9, 44), colspan=8, rowspan=6)
        elif force_type == "g(vij,vj)_poly":
            ax3 = plt.subplot2grid(shape=(r, c), loc=(0, 44), colspan=8, rowspan=6)
            ax4 = plt.subplot2grid(shape=(r, c), loc=(9, 32), colspan=8, rowspan=6)
            ax42 = plt.subplot2grid(shape=(r, c), loc=(9, 44), colspan=8, rowspan=6)
        elif force_type == "g(vi,vj)_poly":
            ax3 = plt.subplot2grid(shape=(r, c), loc=(0, 44), colspan=8, rowspan=6)
            ax4 = plt.subplot2grid(shape=(r, c), loc=(9, 32), colspan=8, rowspan=6)
            ax42 = plt.subplot2grid(shape=(r, c), loc=(9, 44), colspan=8, rowspan=6)
        elif force_type == "g(dx,vi,vj)_poly":
            ax3 = plt.subplot2grid(shape=(r, c), loc=(0, 44), colspan=8, rowspan=6)
            ax4 = plt.subplot2grid(shape=(r, c), loc=(9, 32), colspan=8, rowspan=6)
            ax42 = plt.subplot2grid(shape=(r, c), loc=(9, 44), colspan=8, rowspan=6)
            
        ax5 = plt.subplot2grid(shape=(r, c), loc=(18, 0), colspan=7, rowspan=7)
        ax6 = plt.subplot2grid(shape=(r, c), loc=(18, 12), colspan=7, rowspan=7)
        ax7 = plt.subplot2grid(shape=(r, c), loc=(18, 24), colspan=7, rowspan=7)
        ax8 = plt.subplot2grid(shape=(r, c), loc=(18, 36), colspan=7, rowspan=7)
        ax9 = plt.subplot2grid(shape=(r, c), loc=(18, 48), colspan=7, rowspan=7)
        
                
        ax1a1.set_title(f"{self.cell_type}", color=self.cell_color, fontsize=20)
        ax1c1.set_title("Memory", color=self.model_colors[85], fontsize=20)
        
        self.plot_data_trajectories([ax1a1, ax1a2, ax1a3, ax1b1, ax1b2, ax1b3], self.time_exp_list, self.Data_array, self.cell_type, self.cell_color)
        
        #self.plot_velocity_pdf(ax5, self.velocity_pdf, self.cell_type, self.cell_color)
        self.plot_auto_correlation(ax5, self.autocorrelation_results, self.cell_type, self.cell_color, ylabel = '$\\Phi(t)/\\Phi(0)$', ylim=(np.e**-3, 1), xlim=(0, 3))
        self.plot_velocity_correlation_vs_distance(ax6, self.velocity_correlation, self.cell_type, self.cell_color)
        self.plot_distance_distribution(ax7, self.distance_distribution, self.cell_type, self.cell_color)
        self.plot_sliding_statistics(ax8, self.sliding_statistics, self.cell_type, self.cell_color, x = 0)
        self.plot_behavior_statistics_cells(ax9, self.behavior_stats, self.cell_type, self.cell_color, dx = -0.17)
        
        
        self.plot_data_trajectories([ax1c1, ax1c2, ax1c3], self.time_sim_oversampled, self.Data_array_sim, self.cell_type, self.model_colors[85])
        
        #self.plot_velocity_pdf(ax5, self.velocity_pdf_sim, self.cell_type, self.model_colors[85])
        self.plot_auto_correlation(ax5, self.autocorrelation_results_sim, self.cell_type, self.model_colors[85], ylabel = '$\\Phi(t)/\\Phi(0)$', ylim=(np.e**-3, 1), xlim=(0, 3))
        self.plot_velocity_correlation_vs_distance(ax6, self.velocity_correlation_sim, self.cell_type, self.model_colors[85])
        self.plot_distance_distribution(ax7, self.distance_distribution_sim, self.cell_type, self.model_colors[85])
        self.plot_sliding_statistics(ax8, self.sliding_statistics_sim, self.cell_type, self.model_colors[85], x = 0.3)
        self.plot_behavior_statistics_cells(ax9, self.behavior_stats_sim, self.cell_type, self.model_colors[85], dx = 0.17)
        
        ax2.set_ylabel(r"$f_{i}(v)$", fontsize=14)
        ax2.set_xlabel(r"$v$", fontsize=14)
        
        
        if force_type == "g(r)r+h(r,dv)dv":
            x_heatmap = np.linspace(0, self.x_lim, 100)/self.factor_divide
            y_heatmap = np.linspace(0, self.x_lim, 100)/self.factor_divide
        else:
            x_heatmap = np.linspace(-self.x_lim, self.x_lim, 50)/self.factor_divide
            y_heatmap = np.linspace(-self.x_lim, self.x_lim, 50)/self.factor_divide
            
        z_heatmap = np.linspace(-60, 60, 9)/self.factor_divide
        
        data = {
                    'x2': np.linspace(0, self.x_lim, 100)/self.factor_divide,
                    'functions_single_cell': [lambda v: v**i for i in range(1, self.order+1, 2)],  
                    'single_cell_coef': self.single_cell_coef,
                    'x3': np.linspace(0, self.x_lim, 100)/self.factor_divide,
                    'functions_kernel1': self.basis['kernels_cohesion'],
                    'coef_kernel1': self.coef_kernel1,
                    'x4': np.linspace(0, self.x_lim, 100)/self.factor_divide,
                    'functions_kernel2': self.basis['kernels_alignment'],
                    'coef_kernel2': self.coef_kernel2,
                    'x_heatmap': x_heatmap,
                    'y_heatmap': y_heatmap,
                    'z_heatmap': z_heatmap
                }

        self.plot_forces(force_type, self.model_colors, ax2, ax3, ax4, ax42, **data)
        
        if force_type == "g(dx)_poly":
            ax3.set_ylabel(r"$g(r_{ij})$", fontsize=14)
            ax3.set_xlabel(r"$r_{ij}$", fontsize=14)
        elif force_type == "g(dv)_poly":
            ax4.set_ylabel(r"$\Delta v$", fontsize=14)
            ax4.set_xlabel(r"$\Delta x$", fontsize=14)
            if ax42:
                ax42.set_ylabel(r"$\Delta v$", fontsize=14)
                ax42.set_xlabel(r"$\Delta x$", fontsize=14)
        elif force_type == "g(vi)_poly":
            ax4.set_ylabel(r"$v_i$", fontsize=14)
            ax4.set_xlabel(r"$\Delta x$", fontsize=14)
            if ax42:
                ax42.set_ylabel(r"$v_i$", fontsize=14)
                ax42.set_xlabel(r"$\Delta x$", fontsize=14)
        elif force_type == "g(vj)_poly":
            ax4.set_ylabel(r"$v_j$", fontsize=14)
            ax4.set_xlabel(r"$\Delta x$", fontsize=14)
            if ax42:
                ax42.set_ylabel(r"$v_j$", fontsize=14)
                ax42.set_xlabel(r"$\Delta x$", fontsize=14)
        elif force_type == "g(r)r+h(r)dv":
            ax3.set_ylabel(r"$g(|\Delta r|)\Delta r$", fontsize=14)
            ax3.set_xlabel(r"$|\Delta r|$", fontsize=14)
            ax4.set_ylabel(r"$h(|\Delta r|)$", fontsize=14)
            ax4.set_xlabel(r"$|\Delta r|$", fontsize=14)
        elif force_type == "g(r)r+h(r,dv)dv":
            ax3.set_ylabel(r"$g(|\Delta r|)\Delta r$", fontsize=14)
            ax3.set_xlabel(r"$|\Delta r|$", fontsize=14)
            ax4.set_ylabel(r"$|\Delta v|$", fontsize=14)
            ax4.set_xlabel(r"$|\Delta r|$", fontsize=14)
            if ax42:
                ax42.set_ylabel(r"$|\Delta v|$", fontsize=14)
                ax42.set_xlabel(r"$|\Delta r|$", fontsize=14)
        elif force_type == "g(dx,dv)":
            ax4.set_ylabel(r"$\Delta v$", fontsize=14)
            ax4.set_xlabel(r"$\Delta x$", fontsize=14)
            if ax42:
                ax42.set_ylabel(r"$\Delta v$", fontsize=14)
                ax42.set_xlabel(r"$\Delta x$", fontsize=14)
        elif force_type == "g(dx,dv)_poly":
            ax4.set_ylabel(r"$\Delta v$", fontsize=14)
            ax4.set_xlabel(r"$\Delta x$", fontsize=14)
            if ax42:
                ax42.set_ylabel(r"$\Delta v$", fontsize=14)
                ax42.set_xlabel(r"$\Delta x$", fontsize=14)
        elif force_type == "g(dx,vi)_poly":
            ax4.set_ylabel(r"$v_i$", fontsize=14)
            ax4.set_xlabel(r"$\Delta x$", fontsize=14)
            if ax42:
                ax42.set_ylabel(r"$v_i$", fontsize=14)
                ax42.set_xlabel(r"$\Delta x$", fontsize=14)
        elif force_type == "g(dx,vj)_poly":
            ax4.set_ylabel(r"$v_j$", fontsize=14)
            ax4.set_xlabel(r"$\Delta x$", fontsize=14)
            if ax42:
                ax42.set_ylabel(r"$v_j$", fontsize=14)
                ax42.set_xlabel(r"$\Delta x$", fontsize=14)
        elif force_type == "g(dx,vij)+h(dx,vi)":
            ax4.set_ylabel(r"$v_{ij}$", fontsize=14)
            ax4.set_xlabel(r"$\Delta x$", fontsize=14)
            if ax42:
                ax42.set_ylabel(r"$v_{i}$", fontsize=14)
                ax42.set_xlabel(r"$\Delta x$", fontsize=14)        
        elif force_type == "g(dx,vij,vi)":
            ax3.set_title(r"$v_{i} = 0$")
            ax3.set_ylabel(r"$\Delta v$", fontsize=14)
            ax3.set_xlabel(r"$\Delta x$", fontsize=14)
            
            ax4.set_title(r"$v_{i} = 30$")
            ax4.set_ylabel(r"$\Delta v$", fontsize=14)
            ax4.set_xlabel(r"$\Delta x$", fontsize=14)
            if ax42:
                ax42.set_title(r"$v_{i} = 60$")
                ax42.set_ylabel(r"$\Delta v$", fontsize=14)
                ax42.set_xlabel(r"$\Delta x$", fontsize=14)
        elif force_type == "g(dx,vij,vi)_poly":
            ax3.set_title(r"$v_{i} = 0$")
            ax3.set_ylabel(r"$\Delta v$", fontsize=14)
            ax3.set_xlabel(r"$\Delta x$", fontsize=14)
            
            ax4.set_title(r"$v_{i} = 30$")
            ax4.set_ylabel(r"$\Delta v$", fontsize=14)
            ax4.set_xlabel(r"$\Delta x$", fontsize=14)
            if ax42:
                ax42.set_title(r"$v_{i} = 60$")
                ax42.set_ylabel(r"$\Delta v$", fontsize=14)
                ax42.set_xlabel(r"$\Delta x$", fontsize=14)
        elif force_type == "g(dx,vij,vj)_poly":
            ax3.set_title(r"$v_{j} = 0$")
            ax3.set_ylabel(r"$\Delta v$", fontsize=14)
            ax3.set_xlabel(r"$\Delta x$", fontsize=14)
            
            ax4.set_title(r"$v_{j} = 30$")
            ax4.set_ylabel(r"$\Delta v$", fontsize=14)
            ax4.set_xlabel(r"$\Delta x$", fontsize=14)
            if ax42:
                ax42.set_title(r"$v_{j} = 60$")
                ax42.set_ylabel(r"$\Delta v$", fontsize=14)
                ax42.set_xlabel(r"$\Delta x$", fontsize=14)
        elif force_type == "g(vij,vi)_poly":
            ax3.set_title(r"$v_{i} = 0$")
            ax3.set_ylabel(r"$\Delta v$", fontsize=14)
            ax3.set_xlabel(r"$\Delta x$", fontsize=14)
            
            ax4.set_title(r"$v_{i} = 30$")
            ax4.set_ylabel(r"$\Delta v$", fontsize=14)
            ax4.set_xlabel(r"$\Delta x$", fontsize=14)
            if ax42:
                ax42.set_title(r"$v_{i} = 60$")
                ax42.set_ylabel(r"$\Delta v$", fontsize=14)
                ax42.set_xlabel(r"$\Delta x$", fontsize=14)
        elif force_type == "g(vij,vj)_poly":
            ax3.set_title(r"$v_{j} = 0$")
            ax3.set_ylabel(r"$\Delta v$", fontsize=14)
            ax3.set_xlabel(r"$\Delta x$", fontsize=14)
            
            ax4.set_title(r"$v_{j} = 30$")
            ax4.set_ylabel(r"$\Delta v$", fontsize=14)
            ax4.set_xlabel(r"$\Delta x$", fontsize=14)
            if ax42:
                ax42.set_title(r"$v_{j} = 60$")
                ax42.set_ylabel(r"$\Delta v$", fontsize=14)
                ax42.set_xlabel(r"$\Delta x$", fontsize=14)
        elif force_type == "g(vi,vj)_poly":
            ax3.set_title(r"$v_{i} = 0$")
            ax3.set_ylabel(r"$v_{j}$", fontsize=14)
            ax3.set_xlabel(r"$\Delta x$", fontsize=14)
            
            ax4.set_title(r"$v_{i} = 30$")
            ax4.set_ylabel(r"$v_{j}$", fontsize=14)
            ax4.set_xlabel(r"$\Delta x$", fontsize=14)
            if ax42:
                ax42.set_title(r"$v_{i} = 60$")
                ax42.set_ylabel(r"$v_{j}$", fontsize=14)
                ax42.set_xlabel(r"$\Delta x$", fontsize=14)
        elif force_type == "g(dx,vi,vj)_poly":
            ax3.set_title(r"$v_{i} = 0$")
            ax3.set_ylabel(r"$v_{j}$", fontsize=14)
            ax3.set_xlabel(r"$\Delta x$", fontsize=14)
            
            ax4.set_title(r"$v_{i} = 30$")
            ax4.set_ylabel(r"$v_{j}$", fontsize=14)
            ax4.set_xlabel(r"$\Delta x$", fontsize=14)
            if ax42:
                ax42.set_title(r"$v_{i} = 60$")
                ax42.set_ylabel(r"$v_{j}$", fontsize=14)
                ax42.set_xlabel(r"$\Delta x$", fontsize=14)
                
        plt.savefig(save_path, bbox_inches = "tight", transparent = True, dpi = 200)
        if show:
            plt.show()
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
        ax.set_ylim(0, 0.05)
        
    def plot_auto_correlation(self, ax, autocorrelation_results, cell_type, color, 
                          ylabel='$\\Phi(t)/\\Phi(0)$', ylim=(np.e**-3, 1), 
                          xlim=(0, 3), yscale='log'):

        ax.hlines(0, -100, 100, lw=2)
        time_exp, normalized_statistic, normalized_sem = autocorrelation_results
        
        for n,N_cell in enumerate(self.N_cells_stats):
            ax.plot(time_exp, normalized_statistic[n], lw=2, zorder=3, label=cell_type, color=color)
            ax.fill_between(time_exp, normalized_statistic[n] - normalized_sem[n], normalized_statistic[n] + normalized_sem[n], color=color, alpha=0.2)
        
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
    
        ax.hlines(0, 0, self.x_lim, lw=2, color="white", zorder = 1)
        ax.spines['top'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['right'].set_linewidth(1.5)
        ax.tick_params(labelsize=14, length=6, width=1.5)
    
        bins, bin_means, bin_sems, mean_velocity, bin_means_average, bin_sems_average = velocity_corr_results
        for n,N_cell in enumerate(self.N_cells_stats):
            ax.plot(bins, bin_means[n], label=cell_type, lw=2, color=color, zorder = 2)
            ax.fill_between(bins, bin_means[n] - bin_sems[n], bin_means[n] + bin_sems[n], color=color, alpha=0.2, zorder = 2)
    
        ax.set_xlabel(r'$\Delta x$', fontsize=16)
        ax.set_ylabel(r'$\langle v_{i} v_{j} \rangle$', fontsize=16)
        ax.set_xlim(0, self.x_lim)
        
    def plot_distance_distribution(self, ax, distance_distribution, cell_type, color):
    
        ax.spines['top'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['right'].set_linewidth(1.5)
        ax.tick_params(labelsize=14, length=6, width=1.5)
    
        bin_centers, hist, hist_sems, hist_average, hist_sems_average = distance_distribution
        ax.hlines(1,0,self.x_lim, color = 'white', lw = 2, linestyle = '--', zorder = 1)
        for n,N_cell in enumerate(self.N_cells_stats):
            ax.plot(bin_centers, hist[n], label=cell_type, lw=2, color=color, zorder = 2)
            ax.fill_between(bin_centers, hist[n] - hist_sems[n], hist[n] + hist_sems[n], color=color, alpha=0.2, zorder = 2)
    
        ax.set_xlabel(r'$\Delta x$', fontsize=16)
        ax.set_ylabel(r'$g(\Delta x)$', fontsize=16)
        ax.set_xlim(0, self.x_lim)
        ax.set_ylim(0,1.6)
        ax.set_yticks([0,0.5,1,1.5])

    def plot_sliding_statistics(self, ax, sliding_statistics, cell_type, color, x):
        
        sliding_frequency, total_sliding_events, total_proximity_times, dots, error = sliding_statistics

        ax.plot(self.N_cells_stats, sliding_frequency, '.', color=color, markersize = 10)
        #ax.scatter(np.repeat(x, len(dots)), dots, zorder=3, alpha=0.5, marker="x", color="grey")
        ax.errorbar(self.N_cells_stats, sliding_frequency, error, color=color, elinewidth = 1.5, capsize = 4, capthick = 1.5, ecolor = 'white', lw = 2)
        
        ax.spines['top'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['right'].set_linewidth(1.5)
        ax.tick_params(labelsize=14, length=6, width=1.5)
        ax.set_ylabel('Sliding Frequency', fontsize=16)
        ax.set_ylim(0, 1)
        ax.set_xticks(self.N_cells_stats)
        ax.set_yticks([0,1])
        ax.set_xlabel('$N_\mathrm{cells}$', fontsize = 16)
        
    def plot_behavior_statistics(self, ax, behavior_stats, cell_type, color, dx):
        
        colors = ['dodgerblue', 'tomato']
        x_pos = np.array([1,2])
        
        i = 0
        ax.plot(self.N_cells_stats, behavior_stats[0][:,i],'.', color = color, markersize = 10)
        ax.errorbar(self.N_cells_stats, behavior_stats[0][:,i], behavior_stats[1][:,i], elinewidth = 1.5, capsize = 4, capthick = 1.5, ecolor = 'white')
        i = 2
        ax.plot(self.N_cells_stats, behavior_stats[0][:,i], '.', color = color, markersize = 10)
        ax.errorbar(self.N_cells_stats, behavior_stats[0][:,i], behavior_stats[1][:,i], elinewidth = 1.5, capsize = 4, capthick = 1.5, ecolor = 'white')
            
        ax.hlines(0,-10,10, lw = 1.5, color = 'white')
        ax.set_ylabel('percentage', fontsize = 16)
        ax.tick_params(labelsize=14, length=6, width=1.5)
        ax.set_xticks(self.N_cells_stats)

        ax.spines['top'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['right'].set_linewidth(1.5)
        ax.set_xlabel('$N_\mathrm{cells}$', fontsize = 16)
        ax.set_ylim(0, 1)
        ax.set_yticks([0,1])
        
    def plot_behavior_statistics_cells(self, ax, behavior_stats, cell_type, color, dx):
        
        colors = ['dodgerblue', 'tomato']
        
        i = 0
        ax.plot(self.N_cells_stats, behavior_stats[0][:,i],'.', color = color, markersize = 10)
        ax.errorbar(self.N_cells_stats, behavior_stats[0][:,i], behavior_stats[1][:,i], color = color, elinewidth = 1.5, capsize = 4, capthick = 1.5, ecolor = 'white', lw = 2)
        i = 2
        ax.plot(self.N_cells_stats, behavior_stats[0][:,i], '.', color = color, markersize = 10)
        ax.errorbar(self.N_cells_stats, behavior_stats[0][:,i], behavior_stats[1][:,i], color = color, elinewidth = 1.5, capsize = 4, capthick = 1.5, ecolor = 'white', lw = 2, linestyle = '--')
         
        
        ax.set_ylabel('percentage', fontsize = 16)
        ax.tick_params(labelsize=14, length=6, width=1.5)
        ax.set_xticks(self.N_cells_stats)
        ax.spines['top'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['right'].set_linewidth(1.5)
        ax.set_xlabel('$N_\mathrm{cells}$', fontsize = 16)
        ax.set_ylim(0, 1)
        ax.set_yticks([0,1])
            

    def plot_data_trajectories(self, ax_list, time, Data_full, cell_type, color):
        
        for l,ax in enumerate(ax_list):
            for i in range(Data_full.shape[2]):
                ax.plot(time, Data_full[l,:,:,0], lw=1, color = color)
                ax.set_xlim(0,50)
                ax.set_ylim(0,500)
                ax.spines['top'].set_linewidth(2)
                ax.spines['bottom'].set_linewidth(2)
                ax.spines['left'].set_linewidth(2)
                ax.spines['right'].set_linewidth(2)
                ax.tick_params(left = False, labelleft = False, bottom = False, labelbottom = False)
            
    def plot_line(self, ax, x, functions, coefficients, color='blue', multiply=1, label=None):
        
        y = sum(c * f(x) * self.factor_divide for f, c in zip(functions, coefficients))
        ax.plot(x*self.factor_divide, y, color=color, label=label, lw=3)
        ax.spines['top'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['right'].set_linewidth(1.5)
        ax.tick_params(labelsize=14, length=6, width=1.5)
        ax.hlines(0, 0, self.x_lim, color="grey")
        ax.set_xlim(np.min(x)*self.factor_divide, np.max(x)*self.factor_divide)

    def plot_heatmap(self, ax, x, y, functions, coefficients, hist, cmap='viridis'):
        
        thresh = 1
        
        X, Y = np.meshgrid(x, y)
        
        decay = 5/self.factor_divide
        v0 = self.v0/self.factor_divide
        dome = ((-1/(1+np.exp(-(np.abs(Y)-v0)/decay)))+1)
        
        Z = dome*sum(c * f(X, Y) for f, c in zip(functions, coefficients))*self.factor_divide

        z_min = np.min(Z)
        z_max = np.max(Z)
        limit = max(-z_min, z_max)
        
        Z[hist.T < thresh] = np.nan
        
        c = ax.imshow(Z, aspect='auto', cmap=cmap, extent=(x.min()*self.factor_divide, x.max()*self.factor_divide, y.min()*self.factor_divide, y.max()*self.factor_divide), origin='lower', vmin=-limit, vmax=limit)

        plt.colorbar(c, ax=ax)

        ax.tick_params(labelsize=14, length=6, width=1.5)
        ax.hlines(0, -self.x_lim, self.x_lim, color="grey")
        ax.vlines(0, -self.x_lim, self.x_lim, color="grey")
        ax.set_xlim(min(x)*self.factor_divide, max(x)*self.factor_divide)
        ax.set_ylim(min(y)*self.factor_divide, max(y)*self.factor_divide)
        
        
    def plot_heatmap_3D_slice(self, ax, x, y, z, functions, coefficients, hist ,z_val, cmap='viridis'):
        
        thresh = 1
        
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
        
        decay = 5/self.factor_divide
        v0 = self.v0/self.factor_divide
        dome = ((-1/(1+np.exp(-(np.abs(Y-Z)-v0)/decay)))+1)*((-1/(1+np.exp(-(np.abs(Z)-v0)/decay)))+1)
        
        F = dome*sum(c * f(X, Y, Z) for f, c in zip(functions, coefficients))*self.factor_divide
        #F[hist < thresh] = np.nan
        
        # Find the index closest to z_val
        z_idx = np.argmin(np.abs(z - z_val))
    
        # Extract the slice at z_val, 
        F_slice = F[:, :, z_idx]
        
        # Transpose the slice to correct axis orientation .T needed for the 3D case!
        F_slice = F_slice.T
        
        # Get the min and max for the color limits, 
        # Calculate the 10th and 90th percentiles
        F_min = np.nanpercentile(F_slice, 1)
        F_max = np.nanpercentile(F_slice, 99)
        limit = max(-F_min, F_max)
        limit = 100
        # Plot the heatmap for the slice
        c = ax.imshow(F_slice, aspect='auto', cmap=cmap, extent=(x.min()*self.factor_divide, x.max()*self.factor_divide, y.min()*self.factor_divide, y.max()*self.factor_divide), origin='lower', vmin=-limit, vmax=limit)
    
        # Add colorbar
        plt.colorbar(c, ax=ax)
    
        # Customize plot appearance
        ax.tick_params(labelsize=14, length=6, width=1.5)
        ax.hlines(0, y.min()*self.factor_divide, y.max()*self.factor_divide, color="grey")
        ax.vlines(0, x.min()*self.factor_divide, x.max()*self.factor_divide, color="grey")
        ax.set_xlim(min(x)*self.factor_divide, max(x)*self.factor_divide)
        ax.set_ylim(min(y)*self.factor_divide, max(y)*self.factor_divide)
            
    def plot_forces(self, force_type, colors, ax2, ax3, ax4, ax42=None, **data):
 
        self.plot_line(ax2, data['x2'], data['functions_single_cell'], data['single_cell_coef'], color=colors[85])
        
        if force_type == "g(dx)_poly":
            self.plot_line(ax3, data['x3'], data['functions_kernel2'], data['coef_kernel2'], multiply=data['x3'], color=colors[85])
            
        elif force_type == "g(dv)_poly":
            Hist = compute_phase_space_coverage_2D(self.Pairwise_distances_array/self.factor_divide, self.Pairwise_relative_velocities_array/self.factor_divide, data['x_heatmap'], data['y_heatmap'])
            self.plot_heatmap(ax4, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2'],Hist, cmap='bwr')
            
        elif force_type == "g(vi)_poly":
            Hist = compute_phase_space_coverage_2D_vi(self.Pairwise_distances_array/self.factor_divide, self.Velocity_array/self.factor_divide, data['x_heatmap'], data['y_heatmap'])
            self.plot_heatmap(ax4, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2'],Hist, cmap='bwr')
        
        elif force_type == "g(vj)_poly":
            Hist = compute_phase_space_coverage_2D_vj(self.Pairwise_distances_array/self.factor_divide, self.Velocity_array/self.factor_divide, data['x_heatmap'], data['y_heatmap'])
            self.plot_heatmap(ax4, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2'],Hist, cmap='bwr')

        elif force_type == "g(r)r+h(r)dv":
            self.plot_line(ax3, data['x3'], data['functions_kernel1'], data['coef_kernel1'], multiply=data['x3'], color=colors[85])
            
            self.plot_line(ax4, data['x4'], data['functions_kernel2'], data['coef_kernel2'], color=colors[85])

        elif force_type == "g(r)r+h(r,dv)dv":
            Hist = compute_phase_space_coverage_2D(np.abs(self.Pairwise_distances_array)/self.factor_divide, np.abs(self.Pairwise_relative_velocities_array)/self.factor_divide, data['x_heatmap'], data['y_heatmap'])

            self.plot_line(ax3, data['x3'], data['functions_kernel1'], data['coef_kernel1'], multiply=data['x3'], color=colors[85])
            
            self.plot_heatmap(ax4, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2'],Hist, cmap='bwr')

        elif force_type == "g(dx,dv)":
            Hist = compute_phase_space_coverage_2D(self.Pairwise_distances_array/self.factor_divide, self.Pairwise_relative_velocities_array/self.factor_divide, data['x_heatmap'], data['y_heatmap'])
            self.plot_heatmap(ax4, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2'],Hist, cmap='bwr')
        
        elif force_type == "g(dx,dv)_poly":
            Hist = compute_phase_space_coverage_2D(self.Pairwise_distances_array/self.factor_divide, self.Pairwise_relative_velocities_array/self.factor_divide, data['x_heatmap'], data['y_heatmap'])
            self.plot_heatmap(ax4, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2'],Hist, cmap='bwr')
        
        elif force_type == "g(dx,vi)_poly":
            Hist = compute_phase_space_coverage_2D_vi(self.Pairwise_distances_array/self.factor_divide, self.Velocity_array/self.factor_divide, data['x_heatmap'], data['y_heatmap'])
            self.plot_heatmap(ax4, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2'],Hist, cmap='bwr')
        
        elif force_type == "g(dx,vj)_poly":
            Hist = compute_phase_space_coverage_2D_vj(self.Pairwise_distances_array/self.factor_divide, self.Velocity_array/self.factor_divide, data['x_heatmap'], data['y_heatmap'])
            self.plot_heatmap(ax4, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2'],Hist, cmap='bwr')

        elif force_type == "g(dx,vij,vi)":
            Hist = compute_phase_space_coverage_vij(self.Pairwise_distances_array/self.factor_divide, self.Pairwise_relative_velocities_array/self.factor_divide, self.Velocity_array/self.factor_divide, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'] )
            self.plot_heatmap_3D_slice(ax3, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2'], Hist, z_val = 0,  cmap='bwr')
            self.plot_heatmap_3D_slice(ax4, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2'],  Hist, z_val = 30/self.factor_divide, cmap='bwr')
            self.plot_heatmap_3D_slice(ax42, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2'],  Hist, z_val = 60/self.factor_divide, cmap='bwr')
            
        elif force_type == "g(dx,vij,vi)_poly":
            Hist = compute_phase_space_coverage_vij(self.Pairwise_distances_array/self.factor_divide, self.Pairwise_relative_velocities_array/self.factor_divide, self.Velocity_array/self.factor_divide, data['x_heatmap']*self.factor_divide, data['y_heatmap']*self.factor_divide, data['z_heatmap']*self.factor_divide )
            self.plot_heatmap_3D_slice(ax3, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2'], Hist, z_val = 0,  cmap='bwr')
            self.plot_heatmap_3D_slice(ax4, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2'],  Hist, z_val = 30/self.factor_divide, cmap='bwr')
            self.plot_heatmap_3D_slice(ax42, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2'],  Hist, z_val = 60/self.factor_divide, cmap='bwr')
        
        elif force_type == "g(dx,vij,vj)_poly":
            Hist = compute_phase_space_coverage_vij_vj(self.Pairwise_distances_array/self.factor_divide, self.Pairwise_relative_velocities_array/self.factor_divide, self.Velocity_array/self.factor_divide, data['x_heatmap']*self.factor_divide, data['y_heatmap']*self.factor_divide, data['z_heatmap']*self.factor_divide )
            self.plot_heatmap_3D_slice(ax3, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2'], Hist, z_val = 0,  cmap='bwr')
            self.plot_heatmap_3D_slice(ax4, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2'],  Hist, z_val = 30/self.factor_divide, cmap='bwr')
            self.plot_heatmap_3D_slice(ax42, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2'],  Hist, z_val = 60/self.factor_divide, cmap='bwr')
            
        elif force_type == "g(vij,vi)_poly":
            Hist = compute_phase_space_coverage_vij(self.Pairwise_distances_array/self.factor_divide, self.Pairwise_relative_velocities_array/self.factor_divide, self.Velocity_array/self.factor_divide, data['x_heatmap']*self.factor_divide, data['y_heatmap']*self.factor_divide, data['z_heatmap']*self.factor_divide )
            self.plot_heatmap_3D_slice(ax3, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2'], Hist, z_val = 0,  cmap='bwr')
            self.plot_heatmap_3D_slice(ax4, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2'],  Hist, z_val = 30/self.factor_divide, cmap='bwr')
            self.plot_heatmap_3D_slice(ax42, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2'],  Hist, z_val = 60/self.factor_divide, cmap='bwr')
        
        elif force_type == "g(vij,vj)_poly":
            Hist = compute_phase_space_coverage_vij_vj(self.Pairwise_distances_array/self.factor_divide, self.Pairwise_relative_velocities_array/self.factor_divide, self.Velocity_array/self.factor_divide, data['x_heatmap']*self.factor_divide, data['y_heatmap']*self.factor_divide, data['z_heatmap']*self.factor_divide )
            self.plot_heatmap_3D_slice(ax3, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2'], Hist, z_val = 0,  cmap='bwr')
            self.plot_heatmap_3D_slice(ax4, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2'],  Hist, z_val = 30/self.factor_divide, cmap='bwr')
            self.plot_heatmap_3D_slice(ax42, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2'],  Hist, z_val = 60/self.factor_divide, cmap='bwr')
        
        elif force_type == "g(vi,vj)":
            Hist = compute_phase_space_coverage_vivj(self.Pairwise_distances_array/self.factor_divide, self.Velocity_array/self.factor_divide, self.Velocity_array/self.factor_divide,  data['x_heatmap']*self.factor_divide, data['y_heatmap']*self.factor_divide, data['z_heatmap']*self.factor_divide)
            self.plot_heatmap_3D_slice(ax3, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2'], Hist, z_val = 0,  cmap='bwr')
            self.plot_heatmap_3D_slice(ax4, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2'],  Hist, z_val = 30/self.factor_divide, cmap='bwr')
            self.plot_heatmap_3D_slice(ax42, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2'],  Hist, z_val = 60/self.factor_divide, cmap='bwr')
            
        elif force_type == "g(dx,vi,vj)":
            Hist = compute_phase_space_coverage_vivj(self.Pairwise_distances_array/self.factor_divide, self.Velocity_array/self.factor_divide, self.Velocity_array/self.factor_divide,  data['x_heatmap']*self.factor_divide, data['y_heatmap']*self.factor_divide, data['z_heatmap']*self.factor_divide)
            self.plot_heatmap_3D_slice(ax3, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2'], Hist, z_val = 0,  cmap='bwr')
            self.plot_heatmap_3D_slice(ax4, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2'],  Hist, z_val = 30/self.factor_divide, cmap='bwr')
            self.plot_heatmap_3D_slice(ax42, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2'],  Hist, z_val = 60/self.factor_divide, cmap='bwr')
            
          