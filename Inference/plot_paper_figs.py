import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from helper_functions import get_cell_type_index
from analysis import compute_phase_space_coverage_2D, compute_phase_space_coverage_2D_vi, compute_phase_space_coverage_2D_vj, compute_phase_space_coverage_vij, compute_phase_space_coverage_vivj, compute_phase_space_coverage_vij_vj
import matplotlib as mpl

class Plotter:
    def __init__(self, StatisticCalculator, basis, inference_results, Simulation_statistics_no, Simulation_statistics_mem, cell_type, factor_divide, v0, x_lim, N_cells_stats):
        
        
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
        
        self.Data_array_sim_no = Simulation_statistics_no.Data_array
        self.velocity_pdf_sim_no = Simulation_statistics_no.velocity_pdf
        self.autocorrelation_results_sim_no = Simulation_statistics_no.autocorrelation_results
        self.velocity_correlation_sim_no = Simulation_statistics_no.velocity_correlation
        self.distance_distribution_sim_no = Simulation_statistics_no.distance_distribution
        self.sliding_statistics_sim_no = Simulation_statistics_no.sliding_statistics
        self.behavior_stats_sim_no = Simulation_statistics_no.behavior_stats
        self.time_sim_oversampled = Simulation_statistics_no.time_exp_list
        
        self.Data_array_sim_mem = Simulation_statistics_mem.Data_array
        self.velocity_pdf_sim_mem = Simulation_statistics_mem.velocity_pdf
        self.autocorrelation_results_sim_mem = Simulation_statistics_mem.autocorrelation_results
        self.velocity_correlation_sim_mem = Simulation_statistics_mem.velocity_correlation
        self.distance_distribution_sim_mem = Simulation_statistics_mem.distance_distribution
        self.sliding_statistics_sim_mem = Simulation_statistics_mem.sliding_statistics
        self.behavior_stats_sim_mem = Simulation_statistics_mem.behavior_stats
        
        if inference_results:
            self.dim = inference_results[0]
            self.order = inference_results[1]
            self.coef_kernel2_mem = inference_results[2]
            self.coef_kernel1_mem = inference_results[3]
            self.single_cell_coef_mem = inference_results[5]
            self.coef_kernel2 = inference_results[6]
            self.coef_kernel1 = inference_results[7]
            self.single_cell_coef = inference_results[9]
            self.basis = basis
            self.tau = StatisticCalculator.tau_inf
            self.factor = StatisticCalculator.factor
        
        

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

    def plot_velocity_correlation_vs_distance(self, ax, velocity_corr_results, cell_type, color, linestyle = '-', lw=4, alpha= 0.3, outline_width = 1.5, labelsize = 15, fontsize = 15, label = 'label', n = 1):
    
        ax.hlines(0, 0, self.x_lim, lw=2, color="k", zorder = 1)
        ax.spines['top'].set_linewidth(outline_width)
        ax.spines['bottom'].set_linewidth(outline_width)
        ax.spines['left'].set_linewidth(outline_width)
        ax.spines['right'].set_linewidth(outline_width)
        ax.tick_params(labelsize=labelsize, length=6, width=outline_width)
        
        bins, bin_means, bin_sems, mean_vel, bin_means_average, bin_sems_average = velocity_corr_results
        ax.plot(bins, bin_means[n], label=label, lw=lw, color=color, zorder = 4, linestyle = linestyle)
        ax.fill_between(bins, bin_means[n] - bin_sems[n], bin_means[n] + bin_sems[n], color=color, alpha=alpha, zorder = 2)
    
        #ax.plot(bins, np.nanmean(bin_means[1:], axis = 0), label=label, lw=lw, color=color, zorder = 4, linestyle = linestyle)
        #ax.fill_between(bins, np.nanmean(bin_means[1:], axis = 0) - np.nanmean(bin_sems, axis = 0), np.nanmean(bin_means[1:], axis = 0) + np.nanmean(bin_sems, axis = 0), color=color, alpha=alpha, zorder = 2)
    
        ax.set_xlabel(r'$x_{ij}\ (\mathrm{\mu m})$', fontsize=fontsize)
        ax.set_ylabel(r'vel. corr. $C(x_{ij})$', fontsize=fontsize, labelpad = 5)
        ax.set_xlim(0, self.x_lim)
        ax.set_ylim(-0.5, 1.1)
        ax.set_yticks([-0.5,0,0.5,1])
        #ax.legend(loc = 'lower right', frameon = False, fontsize = fontsize-4)
        
    def plot_velocity_correlation_vs_distance_average(self, ax, velocity_corr_results, cell_type, color, linestyle = '-', lw=4, alpha= 0.3, outline_width = 1.5, labelsize = 15, fontsize = 15, label = 'label'):
    
        ax.hlines(0, 0, self.x_lim, lw=2, color="k", zorder = 1)
        ax.spines['top'].set_linewidth(outline_width)
        ax.spines['bottom'].set_linewidth(outline_width)
        ax.spines['left'].set_linewidth(outline_width)
        ax.spines['right'].set_linewidth(outline_width)
        ax.tick_params(labelsize=labelsize, length=6, width=outline_width)
        
        bins, bin_means, bin_sems, mean_vel, bin_means_average, bin_sems_average = velocity_corr_results
        ax.plot(bins, bin_means_average, label=label, lw=lw, color=color, zorder = 4, linestyle = linestyle)
        ax.fill_between(bins, bin_means_average - bin_sems_average, bin_means_average + bin_sems_average, color=color, alpha=alpha, zorder = 2)
    
        #ax.plot(bins, np.nanmean(bin_means[1:], axis = 0), label=label, lw=lw, color=color, zorder = 4, linestyle = linestyle)
        #ax.fill_between(bins, np.nanmean(bin_means[1:], axis = 0) - np.nanmean(bin_sems, axis = 0), np.nanmean(bin_means[1:], axis = 0) + np.nanmean(bin_sems, axis = 0), color=color, alpha=alpha, zorder = 2)
    
        ax.set_xlabel(r'$x_{ij}\ (\mathrm{\mu m})$', fontsize=fontsize)
        ax.set_ylabel(r'vel. corr. $C(x_{ij})$', fontsize=fontsize, labelpad = 5)
        ax.set_xlim(0, self.x_lim)
        ax.set_ylim(-0.5, 1.1)
        ax.set_yticks([-0.5,0,0.5,1])
        #ax.legend(loc = 'lower right', frameon = False, fontsize = fontsize-4)
        
    def plot_velocity_correlation_vs_distance_density(self, ax, velocity_corr_results, cell_type, color, linestyle = '-', lw=4, alpha= 0.3, outline_width = 1.5, labelsize = 15, fontsize = 15, label = 'label'):
    
        ax.hlines(0, 0, self.x_lim, lw=2, color="k", zorder = 1)
        ax.spines['top'].set_linewidth(outline_width)
        ax.spines['bottom'].set_linewidth(outline_width)
        ax.spines['left'].set_linewidth(outline_width)
        ax.spines['right'].set_linewidth(outline_width)
        ax.tick_params(labelsize=labelsize, length=6, width=outline_width)
        
        bins, bin_means, bin_sems, mean_vel, bin_means_average, bin_sems_average = velocity_corr_results
        
        c = np.array(np.arange(3,11,2))
        norm = mpl.colors.Normalize(vmin=c.min(), vmax=c.max())
        cmap = mpl.cm.ScalarMappable(norm=norm, cmap=mpl.cm.viridis)

        for n,N_cells in enumerate(self.N_cells_stats):
            ax.plot(bins, bin_means[n], label=label, lw=lw, color=cmap.to_rgba(N_cells), zorder = 4, linestyle = linestyle)
            ax.fill_between(bins, bin_means[n] - bin_sems[n], bin_means[n] + bin_sems[n], color=cmap.to_rgba(N_cells), alpha=alpha, zorder = 2)
    
        ax.set_xlabel(r'$x_{ij}\ (\mathrm{\mu m})$', fontsize=fontsize)
        ax.set_ylabel(r'vel. corr. $C(x_{ij})$', fontsize=fontsize, labelpad = 5)
        ax.set_xlim(0, self.x_lim)
        ax.set_ylim(-0.5, 1.1)
        ax.set_yticks([-0.5,0,0.5,1])
        #ax.legend(loc = 'lower right', frameon = False, fontsize = fontsize-4)
    
    def plot_distance_distribution(self, ax, distance_distribution, cell_type, color, linestyle = '-', lw=4, alpha = 0.3, outline_width = 1.5, labelsize = 15, fontsize = 15, label = 'label', n = 1):
    
        ax.spines['top'].set_linewidth(outline_width)
        ax.spines['bottom'].set_linewidth(outline_width)
        ax.spines['left'].set_linewidth(outline_width)
        ax.spines['right'].set_linewidth(outline_width)
        ax.tick_params(labelsize=labelsize, length=6, width=outline_width)
    
        bin_centers, hist, hist_sems, hist_average, hist_sems_average = distance_distribution
        ax.hlines(1,0,self.x_lim, color = 'k', lw = 2, linestyle = '--', zorder = 1)
        ax.plot(bin_centers, hist[n], label=label, lw=lw, color=color, zorder = 4, linestyle = linestyle)
        ax.fill_between(bin_centers, hist[n] - hist_sems[n], hist[n] + hist_sems[n], color=color, alpha=alpha, zorder = 2)
    
        #ax.plot(bin_centers, np.nanmean(hist, axis = 0), label=label, lw=lw, color=color, zorder = 4, linestyle = linestyle)
        #ax.fill_between(bin_centers, np.nanmean(hist, axis = 0) - np.nanmean(hist_sems, axis = 0), np.nanmean(hist, axis = 0) + np.nanmean(hist_sems, axis = 0), color=color, alpha=alpha, zorder = 2)
    
        ax.set_xlabel(r'$x_{ij}\ (\mathrm{\mu m})$', fontsize=fontsize)
        ax.set_ylabel(r'pair corr. $g(x_{ij})$', fontsize=fontsize, labelpad = 25)
        ax.set_xlim(0, self.x_lim)
        ax.set_ylim(0,2)
        ax.set_yticks([0,0.5,1,1.5,2])
        ax.legend(loc = 'lower center', frameon = False, fontsize = fontsize-8)
        
    def plot_distance_distribution_average(self, ax, distance_distribution, cell_type, color, linestyle = '-', lw=4, alpha = 0.3, outline_width = 1.5, labelsize = 15, fontsize = 15, label = 'label'):
    
        ax.spines['top'].set_linewidth(outline_width)
        ax.spines['bottom'].set_linewidth(outline_width)
        ax.spines['left'].set_linewidth(outline_width)
        ax.spines['right'].set_linewidth(outline_width)
        ax.tick_params(labelsize=labelsize, length=6, width=outline_width)
    
        bin_centers, hist, hist_sems, hist_average, hist_sems_average = distance_distribution
        ax.hlines(1,0,self.x_lim, color = 'k', lw = 2, linestyle = '--', zorder = 1)
        ax.plot(bin_centers, hist_average, label=label, lw=lw, color=color, zorder = 4, linestyle = linestyle)
        ax.fill_between(bin_centers, hist_average - hist_sems_average, hist_average + hist_sems_average, color=color, alpha=alpha, zorder = 2)
    
        #ax.plot(bin_centers, np.nanmean(hist, axis = 0), label=label, lw=lw, color=color, zorder = 4, linestyle = linestyle)
        #ax.fill_between(bin_centers, np.nanmean(hist, axis = 0) - np.nanmean(hist_sems, axis = 0), np.nanmean(hist, axis = 0) + np.nanmean(hist_sems, axis = 0), color=color, alpha=alpha, zorder = 2)
    
        ax.set_xlabel(r'$x_{ij}\ (\mathrm{\mu m})$', fontsize=fontsize)
        ax.set_ylabel(r'pair corr. $g(x_{ij})$', fontsize=fontsize, labelpad = 25)
        ax.set_xlim(0, self.x_lim)
        ax.set_ylim(0,2)
        ax.set_yticks([0,0.5,1,1.5,2])
        ax.legend(loc = 'lower center', frameon = False, fontsize = fontsize-8)
        
    def plot_distance_distribution_density(self, ax, distance_distribution, cell_type, color, linestyle = '-', lw=4, alpha = 0.3, outline_width = 1.5, labelsize = 15, fontsize = 15, label = 'label'):
    
        ax.spines['top'].set_linewidth(outline_width)
        ax.spines['bottom'].set_linewidth(outline_width)
        ax.spines['left'].set_linewidth(outline_width)
        ax.spines['right'].set_linewidth(outline_width)
        ax.tick_params(labelsize=labelsize, length=6, width=outline_width)
    
        bin_centers, hist, hist_sems, hist_average, hist_sems_average = distance_distribution
        ax.hlines(1,0,self.x_lim, color = 'k', lw = 2, linestyle = '--', zorder = 1)
        
        c = np.array(np.arange(3,11,2))
        norm = mpl.colors.Normalize(vmin=c.min(), vmax=c.max())
        cmap = mpl.cm.ScalarMappable(norm=norm, cmap=mpl.cm.viridis)

        for n,N_cells in enumerate(self.N_cells_stats):
            
            ax.plot(bin_centers, hist[n], label=label, lw=lw, color=cmap.to_rgba(N_cells), zorder = 4, linestyle = linestyle)
            ax.fill_between(bin_centers, hist[n] - hist_sems[n], hist[n] + hist_sems[n], color=cmap.to_rgba(N_cells), alpha=alpha, zorder = 2)
    
        ax.set_xlabel(r'$x_{ij}\ (\mathrm{\mu m})$', fontsize=fontsize)
        ax.set_ylabel(r'pair corr. $g(x_{ij})$', fontsize=fontsize, labelpad = 25)
        ax.set_xlim(0, self.x_lim)
        ax.set_ylim(0,2)
        ax.set_yticks([0,0.5,1,1.5,2])
        #ax.legend(loc = 'lower center', frameon = False, fontsize = fontsize-8)
        
    
    def plot_sliding_statistics_density(self, ax, sliding_statistics, cell_type, color, x, alpha = 1, outline_width = 1.5, labelsize = 15, fontsize = 15, label = 'label', edgecolor = 'k', linestyle="-", Fill = True):
        
        rand = np.random.normal(0,0.1,len(self.N_cells_stats))
        sliding_frequency, total_sliding_events, total_proximity_times, error = sliding_statistics
        
        ax.plot(self.N_cells_stats+x, sliding_frequency, color=color, markersize = 20, alpha = 0.3, lw = 3, linestyle = linestyle)
        ax.plot(self.N_cells_stats+x, sliding_frequency, '.', color=color, markersize = 20)
        ax.errorbar(self.N_cells_stats+x, sliding_frequency, 2*error, color=color, elinewidth = 2, capsize = 4, capthick = 2, ecolor = color, lw = 0, linestyle = linestyle)
        
        ax.spines['top'].set_linewidth(outline_width)
        ax.spines['bottom'].set_linewidth(outline_width)
        ax.spines['left'].set_linewidth(outline_width)
        ax.spines['right'].set_linewidth(outline_width)
        ax.tick_params(labelsize=labelsize, length=6, width=outline_width)
        ax.set_ylabel('sliding freq. ($\mathrm{h}^{-1}$)', fontsize=fontsize, labelpad = 22)
        ax.set_ylim(0, 1)
        ax.set_yticks([0,0.5,1])
        ax.set_xticks(self.N_cells_stats)
        ax.set_xlabel('$N_\mathrm{cells}$', fontsize = fontsize, labelpad = -10)
        
    def plot_sliding_statistics(self, ax, sliding_statistics, cell_type, color, x, alpha = 1, outline_width = 1.5, labelsize = 15, fontsize = 15, label = 'label', edgecolor = 'k', linestyle="-", Fill = True):
        
        sliding_frequency, total_sliding_events, total_proximity_times, error = sliding_statistics
        bar = ax.bar(x, np.nanmean(sliding_frequency), color=color, alpha = alpha, label = label, fill = Fill, lw = 4, edgecolor = edgecolor, linestyle = linestyle)
        #ax.scatter(np.repeat(x, len(dots)), dots, zorder=3, alpha=0.5, marker="x", color="grey")
        ax.errorbar(x, np.nanmean(sliding_frequency), np.nanmean(error), elinewidth = 2, capsize = 6, capthick = 2, ecolor = 'white')
        
        ax.spines['top'].set_linewidth(outline_width)
        ax.spines['bottom'].set_linewidth(outline_width)
        ax.spines['left'].set_linewidth(outline_width)
        ax.spines['right'].set_linewidth(outline_width)
        ax.tick_params(labelsize=labelsize, length=6, width=outline_width, bottom = False, labelbottom = False)
        ax.set_ylabel('sliding frequency ($\mathrm{h}^{-1}$)', fontsize=fontsize, labelpad = 22)
        ax.set_ylim(0, 1)
        ax.set(xticklabels=[])
        ax.set_yticks([0,0.5,1])
        #ax.legend(loc = 'upper left', frameon = False, fontsize = fontsize-6)
        
    def plot_behavior_statistics(self, ax, behavior_stats, cell_type, color, x, alpha = 1, outline_width = 1.5, labelsize = 15, fontsize = 15, label = 'label', edgecolor = 'k', linestyle="-", Fill = True):
        
        colors = ['dodgerblue', 'tomato']
        
        bar = ax.bar(x, np.nanmean(behavior_stats[0], axis = 0)[0]*100, color=color, alpha = alpha, label = label, fill = Fill, lw = 4, edgecolor = edgecolor, linestyle = linestyle, hatch = '//')  
        bar = ax.bar(x, np.nanmean(behavior_stats[0], axis = 0)[2]*100, color=color, alpha = alpha, label = label, fill = Fill, lw = 4, edgecolor = edgecolor, linestyle = linestyle, bottom = np.nanmean(behavior_stats[0], axis = 0)[0]*100, hatch = 'xx')     
        #bar = ax.bar(x, behavior_stats[0][4]*100, color=color, alpha = alpha, label = label, fill = Fill, lw = 4, edgecolor = edgecolor, linestyle = linestyle, bottom = behavior_stats[0][2]*100+behavior_stats[0][0]*100, hatch = '..')
        
        ax.errorbar(x, np.nanmean(behavior_stats[0], axis = 0)[0]*100, np.nanmean(behavior_stats[1], axis = 0)[0]*100, elinewidth = 2, capsize = 6, capthick = 2, ecolor = 'white')

        ax.errorbar(x, np.nanmean(behavior_stats[0], axis = 0)[0]*100+np.nanmean(behavior_stats[0], axis = 0)[2]*100, np.nanmean(behavior_stats[1], axis = 0)[2]*100, elinewidth = 2, capsize = 6, capthick = 2, ecolor = 'white')
        #i = 4
        #ax.errorbar(x, behavior_stats[0][0]*100+behavior_stats[0][2]*100+behavior_stats[0][4]*100, behavior_stats[3][i]*100, elinewidth = 2, capsize = 6, capthick = 2, ecolor = 'k')
        
        ax.spines['top'].set_linewidth(outline_width)
        ax.spines['bottom'].set_linewidth(outline_width)
        ax.spines['left'].set_linewidth(outline_width)
        ax.spines['right'].set_linewidth(outline_width)
        ax.tick_params(labelsize=labelsize, length=6, width=outline_width, bottom = False, labelbottom = False)
        ax.set_ylabel('behavior $(\%)$', fontsize=fontsize, labelpad = 20)
        ax.set_ylim(0, 100)
        ax.set(xticklabels=[])
        ax.set_yticks([0,50,100])
        #ax.legend(loc = 'upper right', frameon = False, fontsize = fontsize-4)
        
    def plot_behavior_statistics_density(self, ax, behavior_stats, cell_type, color, x, alpha = 1, x_axis = True, labelsize = 15, fontsize = 15, label = 'label', edgecolor = 'k', linestyle="-", Fill = True, behavior = 0, title = 'Behavior'):
        
        colors = ['dodgerblue', 'tomato']
        
        rand = np.random.normal(0,0.1,len(self.N_cells_stats))
        ax.plot(self.N_cells_stats+x, 100*behavior_stats[0][:,behavior], color = color, markersize = 20, alpha = 0.3, lw = 3, linestyle = linestyle)
        ax.plot(self.N_cells_stats+x, 100*behavior_stats[0][:,behavior], '.', color = color, markersize = 20)
        ax.errorbar(self.N_cells_stats+x, 100*behavior_stats[0][:,behavior], 2*100*behavior_stats[1][:,behavior], color = color, elinewidth = 2, capsize = 4, capthick = 2, ecolor = color, lw = 0, linestyle = linestyle)

        outline_width = 3
        ax.spines['top'].set_linewidth(outline_width)
        ax.spines['bottom'].set_linewidth(outline_width)
        ax.spines['left'].set_linewidth(outline_width)
        ax.spines['right'].set_linewidth(outline_width)
        ax.tick_params(labelsize=labelsize, length=6, width=outline_width)
        ax.set_ylabel('$(\%)$', fontsize=fontsize, labelpad = 20)
        ax.set_ylim(0, 50)
        ax.set_yticks([0,25,50])
        if x_axis:
            ax.set_xticks(self.N_cells_stats)
            ax.set_xlabel('$N_\mathrm{cells}$', fontsize = fontsize)   
            ax.tick_params(labelsize=labelsize, length=6, width=outline_width)
        else:
            ax.tick_params(labelsize=labelsize, length=6, width=outline_width, bottom = False, labelbottom = False)
        ax.set_title(title, fontsize = fontsize-5, y = 1.01)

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
 
        self.plot_line(ax2, data['x2'], data['functions_single_cell'], data['single_cell_coef'], color=colors[15])
        self.plot_line(ax2, data['x2'], data['functions_single_cell'], data['single_cell_coef_mem'], color=colors[85])
        
        if force_type == "g(dx)_poly":
            self.plot_line(ax3, data['x3'], data['functions_kernel2'], data['coef_kernel2'], multiply=data['x3'], color=colors[15])
            self.plot_line(ax3, data['x3'], data['functions_kernel2'], data['coef_kernel2_mem'], multiply=data['x3'], color=colors[85])
            
        elif force_type == "g(dv)_poly":
            Hist = compute_phase_space_coverage_2D(self.Pairwise_distances_array/self.factor_divide, self.Pairwise_relative_velocities_array/self.factor_divide, data['x_heatmap'], data['y_heatmap'])
            self.plot_heatmap(ax4, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2'],Hist, cmap='bwr')
            self.plot_heatmap(ax42, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'],Hist, cmap='bwr')
            
        elif force_type == "g(vi)_poly":
            Hist = compute_phase_space_coverage_2D_vi(self.Pairwise_distances_array/self.factor_divide, self.Velocity_array/self.factor_divide, data['x_heatmap'], data['y_heatmap'])
            self.plot_heatmap(ax4, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2'],Hist, cmap='bwr')
            self.plot_heatmap(ax42, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'],Hist, cmap='bwr')
        
        elif force_type == "g(vj)_poly":
            Hist = compute_phase_space_coverage_2D_vj(self.Pairwise_distances_array/self.factor_divide, self.Velocity_array/self.factor_divide, data['x_heatmap'], data['y_heatmap'])
            self.plot_heatmap(ax4, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2'],Hist, cmap='bwr')
            self.plot_heatmap(ax42, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'],Hist, cmap='bwr')

        elif force_type == "g(r)r+h(r)dv":
            self.plot_line(ax3, data['x3'], data['functions_kernel1'], data['coef_kernel1'], multiply=data['x3'], color=colors[15])
            self.plot_line(ax3, data['x3'], data['functions_kernel1'], data['coef_kernel1_mem'], multiply=data['x3'], color=colors[85])
            
            self.plot_line(ax4, data['x4'], data['functions_kernel2'], data['coef_kernel2'], color=colors[15])
            self.plot_line(ax4, data['x4'], data['functions_kernel2'], data['coef_kernel2_mem'], color=colors[85])

        elif force_type == "g(r)r+h(r,dv)dv":
            Hist = compute_phase_space_coverage_2D(np.abs(self.Pairwise_distances_array)/self.factor_divide, np.abs(self.Pairwise_relative_velocities_array)/self.factor_divide, data['x_heatmap'], data['y_heatmap'])

            self.plot_line(ax3, data['x3'], data['functions_kernel1'], data['coef_kernel1'], multiply=data['x3'], color=colors[15])
            self.plot_line(ax3, data['x3'], data['functions_kernel1'], data['coef_kernel1_mem'], multiply=data['x3'], color=colors[85])
            
            self.plot_heatmap(ax4, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2'],Hist, cmap='bwr')
            self.plot_heatmap(ax42, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'],Hist, cmap='bwr')

        elif force_type == "g(dx,dv)":
            Hist = compute_phase_space_coverage_2D(self.Pairwise_distances_array/self.factor_divide, self.Pairwise_relative_velocities_array/self.factor_divide, data['x_heatmap'], data['y_heatmap'])
            self.plot_heatmap(ax4, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2'],Hist, cmap='bwr')
            self.plot_heatmap(ax42, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'],Hist, cmap='bwr')
        
        elif force_type == "g(dx,dv)_poly":
            Hist = compute_phase_space_coverage_2D(self.Pairwise_distances_array/self.factor_divide, self.Pairwise_relative_velocities_array/self.factor_divide, data['x_heatmap'], data['y_heatmap'])
            self.plot_heatmap(ax4, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2'],Hist, cmap='bwr')
            self.plot_heatmap(ax42, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'],Hist, cmap='bwr')
        
        elif force_type == "g(dx,vi)_poly":
            Hist = compute_phase_space_coverage_2D_vi(self.Pairwise_distances_array/self.factor_divide, self.Velocity_array/self.factor_divide, data['x_heatmap'], data['y_heatmap'])
            self.plot_heatmap(ax4, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2'],Hist, cmap='bwr')
            self.plot_heatmap(ax42, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'],Hist, cmap='bwr')
        
        elif force_type == "g(dx,vj)_poly":
            Hist = compute_phase_space_coverage_2D_vj(self.Pairwise_distances_array/self.factor_divide, self.Velocity_array/self.factor_divide, data['x_heatmap'], data['y_heatmap'])
            self.plot_heatmap(ax4, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2'],Hist, cmap='bwr')
            self.plot_heatmap(ax42, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'],Hist, cmap='bwr')


        elif force_type == "g(dx,vij)+h(dx,vi)":
            Hist = compute_phase_space_coverage_2D(self.Pairwise_distances_array/self.factor_divide, self.Pairwise_relative_velocities_array/self.factor_divide, data['x_heatmap'], data['y_heatmap'])

            N = self.Velocity_array.shape[2]

            # Use np.expand_dims to add an axis and then np.repeat to repeat along that axis
            Velocity_array_expanded = np.expand_dims(self.Velocity_array, axis=3)  # Add a new axis at position 3
            Velocity_array_repeated = np.repeat(Velocity_array_expanded, repeats=N, axis=3)  # Repeat along the new axis
            
            Hist2 = compute_phase_space_coverage_2D(self.Pairwise_distances_array/self.factor_divide, Velocity_array_repeated/self.factor_divide, data['x_heatmap'], data['y_heatmap'])
                
            self.plot_heatmap(ax4, data['x_heatmap'], data['y_heatmap'], data['functions_kernel1'], data['coef_kernel1_mem'],Hist, cmap='bwr')
            self.plot_heatmap(ax42, data['x_heatmap'], data['y_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'],Hist2, cmap='bwr')
            
        elif force_type == "g(dx,vij,vi)":
            Hist = compute_phase_space_coverage_vij(self.Pairwise_distances_array/self.factor_divide, self.Pairwise_relative_velocities_array/self.factor_divide, self.Velocity_array/self.factor_divide, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'] )
            self.plot_heatmap_3D_slice(ax3, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'], Hist, z_val = 0,  cmap='bwr')
            self.plot_heatmap_3D_slice(ax4, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'],  Hist, z_val = 30/self.factor_divide, cmap='bwr')
            self.plot_heatmap_3D_slice(ax42, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'],  Hist, z_val = 60/self.factor_divide, cmap='bwr')
            
        elif force_type == "g(dx,vij,vi)_poly":
            Hist = compute_phase_space_coverage_vij(self.Pairwise_distances_array/self.factor_divide, self.Pairwise_relative_velocities_array/self.factor_divide, self.Velocity_array/self.factor_divide, data['x_heatmap']*self.factor_divide, data['y_heatmap']*self.factor_divide, data['z_heatmap']*self.factor_divide )
            self.plot_heatmap_3D_slice(ax3, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'], Hist, z_val = 0,  cmap='bwr')
            self.plot_heatmap_3D_slice(ax4, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'],  Hist, z_val = 30/self.factor_divide, cmap='bwr')
            self.plot_heatmap_3D_slice(ax42, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'],  Hist, z_val = 60/self.factor_divide, cmap='bwr')
        
        elif force_type == "g(dx,vij,vj)_poly":
            Hist = compute_phase_space_coverage_vij_vj(self.Pairwise_distances_array/self.factor_divide, self.Pairwise_relative_velocities_array/self.factor_divide, self.Velocity_array/self.factor_divide, data['x_heatmap']*self.factor_divide, data['y_heatmap']*self.factor_divide, data['z_heatmap']*self.factor_divide )
            self.plot_heatmap_3D_slice(ax3, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'], Hist, z_val = 0,  cmap='bwr')
            self.plot_heatmap_3D_slice(ax4, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'],  Hist, z_val = 30/self.factor_divide, cmap='bwr')
            self.plot_heatmap_3D_slice(ax42, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'],  Hist, z_val = 60/self.factor_divide, cmap='bwr')
            
        elif force_type == "g(vij,vi)_poly":
            Hist = compute_phase_space_coverage_vij(self.Pairwise_distances_array/self.factor_divide, self.Pairwise_relative_velocities_array/self.factor_divide, self.Velocity_array/self.factor_divide, data['x_heatmap']*self.factor_divide, data['y_heatmap']*self.factor_divide, data['z_heatmap']*self.factor_divide )
            self.plot_heatmap_3D_slice(ax3, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'], Hist, z_val = 0,  cmap='bwr')
            self.plot_heatmap_3D_slice(ax4, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'],  Hist, z_val = 30/self.factor_divide, cmap='bwr')
            self.plot_heatmap_3D_slice(ax42, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'],  Hist, z_val = 60/self.factor_divide, cmap='bwr')
        
        elif force_type == "g(vij,vj)_poly":
            Hist = compute_phase_space_coverage_vij_vj(self.Pairwise_distances_array/self.factor_divide, self.Pairwise_relative_velocities_array/self.factor_divide, self.Velocity_array/self.factor_divide, data['x_heatmap']*self.factor_divide, data['y_heatmap']*self.factor_divide, data['z_heatmap']*self.factor_divide )
            self.plot_heatmap_3D_slice(ax3, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'], Hist, z_val = 0,  cmap='bwr')
            self.plot_heatmap_3D_slice(ax4, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'],  Hist, z_val = 30/self.factor_divide, cmap='bwr')
            self.plot_heatmap_3D_slice(ax42, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'],  Hist, z_val = 60/self.factor_divide, cmap='bwr')
            
        elif force_type == "g(dx,vj,vi)":
            Hist = compute_phase_space_coverage_vivj(self.Pairwise_distances_array/self.factor_divide, self.Velocity_array/self.factor_divide, self.Velocity_array/self.factor_divide,  data['x_heatmap']*self.factor_divide, data['y_heatmap']*self.factor_divide, data['z_heatmap']*self.factor_divide)
            self.plot_heatmap_3D_slice(ax3, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'], Hist, z_val = 0,  cmap='bwr')
            self.plot_heatmap_3D_slice(ax4, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'],  Hist, z_val = 30/self.factor_divide, cmap='bwr')
            self.plot_heatmap_3D_slice(ax42, data['x_heatmap'], data['y_heatmap'], data['z_heatmap'], data['functions_kernel2'], data['coef_kernel2_mem'],  Hist, z_val = 60/self.factor_divide, cmap='bwr')
            
          