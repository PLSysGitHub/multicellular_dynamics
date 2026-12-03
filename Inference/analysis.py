import numpy as np
from sklearn.cluster import DBSCAN

class StatisticCalculator():
    def __init__(self, Multicellular_data, pairwise, bootstrapp, N_boot, N_cells, d_N):
        
        if bootstrapp:
            self.Data_array = Multicellular_data.Data_array_bootstrapped
            self.Velocity_array = Multicellular_data.Velocity_array_bootstrapped
        else:
            self.Data_array = Multicellular_data.Data_array
            self.Velocity_array = Multicellular_data.Velocity_array
        
        self.N_part = Multicellular_data.N_part
        self.timesteps = Multicellular_data.timesteps
        self.max_number_of_cells = Multicellular_data.max_number_of_cells
        self.deltat = Multicellular_data.deltat
        self.time_exp_list = Multicellular_data.time_exp_list
        self.tau_inf = Multicellular_data.tau_inf
        self.factor = Multicellular_data.factor
        self.N_cells = N_cells
        self.d_N = d_N
        self.rng = np.random.default_rng()
        self.mean_velocity = np.nanmean(np.abs(self.Velocity_array).flatten())
        self.RMS_velocity = np.sqrt(np.nanmean(self.Velocity_array.flatten()**2))
        
        if pairwise:
            self.Pairwise_distances_array = Multicellular_data.Pairwise_distances_array
            self.Pairwise_relative_velocities_array = Multicellular_data.Pairwise_relative_velocities_array
                   
            
    def run_statistic_calculation(self, bins_r, bins_v, bins_v2, cutoff, thresh_distance, n_cluster_thresh, dT, thresh_flocking, thresh_vel):
                    
        autocorrelation_results = self.velocity_autocorrelation()
        velocity_correlation = self.calculate_velocity_correlation_vs_distance(bins_r, cutoff)
        distance_distribution = self.calculate_distance_distribution()
        bins_vel_pdf = bins_v2
        velocity_pdf = self.calculate_velocity_pdf(bins_vel_pdf)
        sliding_statistics = self.calculate_sliding_statistics(distance_threshold=30)
        bins_v = np.linspace(0, cutoff, 4) 
        behavior_stats,flocking_speed_pdf = self.calculate_behavior_statistics_cells(thresh_distance, n_cluster_thresh, dT, thresh_flocking, thresh_vel, bins_vel_pdf)
        
        return autocorrelation_results,velocity_correlation,distance_distribution,velocity_pdf,sliding_statistics,behavior_stats,flocking_speed_pdf
    
    
    def velocity_autocorrelation(self):
        
        autocorrelation = np.zeros((len(self.N_cells),self.timesteps))
        autocorrelation_error = np.zeros((len(self.N_cells),self.timesteps))
        
        for n,N_cell in enumerate(self.N_cells):
            for tau in range(self.timesteps):
                products = []
                for exp in range(self.N_part):
                    for t in range(self.timesteps-tau):
                    
                        pos = self.Data_array[exp,t,:,0]
                        index_clean = np.where(np.isnan(pos) == False)[0]
                    
                        if (N_cell-(self.d_N+1)) < len(index_clean) < (N_cell+(self.d_N+1)):
                            
                            products.append(self.Velocity_array[exp, t, :, 0] * self.Velocity_array[exp, t+tau, :, 0])
                        

                autocorrelation[n,tau] = np.nanmean(np.array(products))
                autocorrelation_error[n,tau] = np.nanstd(np.array(products))/np.sqrt(len(products))
                
        normalized_autocorrelation = autocorrelation / autocorrelation[:,0][:,None]
        normalized_error = autocorrelation_error / autocorrelation[:,0][:,None]
        
        self.autocorrelation_results = [np.arange(self.timesteps)*self.deltat, 
                                        normalized_autocorrelation, 
                                        normalized_error]
        
        return self.autocorrelation_results
    
    
    def calculate_velocity_correlation_vs_distance(self, bins, cutoff):
        
        all_bin_means = []
        all_bin_sems = []
                
        for n,N_cell in enumerate(self.N_cells):
            
            distances = []
            correlations = []
            vels = []
            for exp in range(self.N_part):
                for t in range(self.timesteps):
                    pos = self.Data_array[exp,t,:,0]
                    index_clean = np.where(np.isnan(pos) == False)[0]
        
                    if (N_cell-(self.d_N+1)) < len(index_clean) < (N_cell+(self.d_N+1)):
                        
                        for i in range(self.max_number_of_cells):
                            vels.append(self.Velocity_array[exp,t,i,0])
                            
                            for j in range(i+1, self.max_number_of_cells):
        
                                dist = np.abs(self.Data_array[exp, t, i, 0] - self.Data_array[exp, t, j, 0])
                                
                                if ~np.isnan(dist) & ~np.isnan(self.Velocity_array[exp, t, i, 0]) & ~np.isnan(self.Velocity_array[exp, t, j, 0]):
                                    if np.abs(self.Velocity_array[exp, t, i, 0]) < cutoff and np.abs(self.Velocity_array[exp, t, j, 0]) < cutoff:
                                
                                        distances.append(dist)
                                        correlations.append(self.Velocity_array[exp, t, i, 0] * self.Velocity_array[exp, t, j, 0])

            
            distances = np.array(distances)
            correlations = np.array(correlations)
            velocities = np.array(vels)
            mean_speed = np.nanmean(np.abs(velocities))
            
            dbin = np.diff(bins)[0]
            bin_means = np.zeros(len(bins[:-1]))*np.nan
            bin_sems = np.zeros(len(bins[:-1]))*np.nan
            
            all_data_points = []
        
            for k in range(len(bins) - 1):
                mask = (distances >= bins[k]) & (distances < bins[k + 1])
                if len(mask)>0:
                    all_data_points.append(correlations[mask])
                    bin_means[k] = np.nanmean(correlations[mask])/mean_speed**2
                    bin_sems[k] = np.nanstd(correlations[mask]) / (np.sqrt(np.sum(mask))*mean_speed**2)
    
                else:
                    bin_means[k] = np.nan
                    bin_sems[k] = np.nan
                    
            all_bin_means.append(bin_means)
            all_bin_sems.append(bin_sems)
            
        
        
        distances_average = []
        correlations_average = []
        vels_average = []
        for exp in range(self.N_part):
            for t in range(self.timesteps):
                for i in range(self.max_number_of_cells):
                    vels_average.append(self.Velocity_array[exp,t,i,0])
                    for j in range(i+1, self.max_number_of_cells):

                        dist = np.abs(self.Data_array[exp, t, i, 0] - self.Data_array[exp, t, j, 0])
                        
                        if ~np.isnan(dist) & ~np.isnan(self.Velocity_array[exp, t, i, 0]) & ~np.isnan(self.Velocity_array[exp, t, j, 0]):
                            if np.abs(self.Velocity_array[exp, t, i, 0]) < cutoff and np.abs(self.Velocity_array[exp, t, j, 0]) < cutoff:
                                
                                distances_average.append(dist)
                                correlations_average.append(self.Velocity_array[exp, t, i, 0] * self.Velocity_array[exp, t, j, 0])
        
        distances_average = np.array(distances_average)
        correlations_average = np.array(correlations_average)
        velocities_average = np.array(vels_average)
        mean_speed_average = np.nanmean(np.abs(velocities_average))
        
        bin_means_average = np.zeros(len(bins[:-1]))*np.nan
        bin_sems_average = np.zeros(len(bins[:-1]))*np.nan
        for k in range(len(bins) - 1):
            mask = (distances_average >= bins[k]) & (distances_average < bins[k + 1])
            if len(mask)>0:
                bin_means_average[k] = np.nanmean(correlations_average[mask])/mean_speed_average**2
                bin_sems_average[k] = np.nanstd(correlations_average[mask]) / (np.sqrt(np.sum(mask))*mean_speed_average**2)

            else:
                bin_means_average[k] = np.nan
                bin_sems_average[k] = np.nan
                
        self.velocity_correlation = [bins[:-1]+dbin/2, np.stack(all_bin_means), np.stack(all_bin_sems), self.mean_velocity, bin_means_average, bin_sems_average]
        
        return self.velocity_correlation
    
    
    def calculate_distance_distribution(self):
 
        bins = np.arange(0,488,15)
        
        def P0(x, data_full):
            a = -2 * 488**(-2)
            b = 2 / 488
            return a * x + b
        
        all_pair_corrs = []
        all_pair_corr_err = []
        
        for n,N_cell in enumerate(self.N_cells):
            distances = []
            for exp in range(self.N_part):
                for t in range(self.timesteps):
                    
                    pos = self.Data_array[exp,t,:,0]
                    index_clean = np.where(np.isnan(pos) == False)[0]
                
                    if (N_cell-(self.d_N+1)) < len(index_clean) < (N_cell+(self.d_N+1)):
                        
                        for i in range(self.max_number_of_cells):
                            for j in range(i+1, self.max_number_of_cells):
        
                                dist = np.abs(self.Data_array[exp, t, i, 0] - self.Data_array[exp, t, j, 0])
                                distances.append(dist)
                                
            distances = np.array(distances)
            hist, bin_edges = np.histogram(distances, bins=bins, density=True)
            bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
            hist_sems = np.sqrt(hist) / np.sqrt(len(distances))
            pair_corr = hist / P0(bin_centers, self.Data_array)
            pair_corr_err = hist_sems / P0(bin_centers, self.Data_array)
            
            all_pair_corrs.append(pair_corr)
            all_pair_corr_err.append(pair_corr_err)
        
        
        distances_average = []
        
        for exp in range(self.N_part):
            for t in range(self.timesteps):
                for i in range(self.max_number_of_cells):
                    for j in range(i+1, self.max_number_of_cells):
    
                        dist = np.abs(self.Data_array[exp, t, i, 0] - self.Data_array[exp, t, j, 0])
                        distances_average.append(dist)
                                
        distances_average = np.array(distances_average)
        hist_average, bin_edges_average = np.histogram(distances_average, bins=bins, density=True)
        bin_centers_average = 0.5 * (bin_edges_average[1:] + bin_edges_average[:-1])
        hist_sems_average = np.sqrt(hist_average) / np.sqrt(len(distances_average))
        pair_corr_average = hist_average / P0(bin_centers_average, self.Data_array)
        pair_corr_err_average = hist_sems_average / P0(bin_centers_average, self.Data_array)
        
        self.distance_distribution = [bin_centers, np.stack(all_pair_corrs), np.stack(all_pair_corr_err), pair_corr_average, pair_corr_err_average]
        
        return self.distance_distribution
    
    
    def calculate_velocity_pdf(self, bins):
        
        all_hists = []
        all_hist_sems = []
        all_bin_centers = []
        
        for n,N_cell in enumerate(self.N_cells):
            velocities = []
            for exp in range(self.N_part):
                for t in range(self.timesteps):
                    
                    pos = self.Data_array[exp,t,:,0]
                    index_clean = np.where(np.isnan(pos) == False)[0]
                
                    if (N_cell-(self.d_N+1)) < len(index_clean) < (N_cell+(self.d_N+1)):
                        velocities.append(self.Velocity_array[exp,t,:,0])
                        
            
            vel_data = np.abs(np.array(velocities)).flatten()
            vel_data = vel_data[np.where(np.isnan(vel_data) == False)[0]]
            
            hist, bin_edges = np.histogram(vel_data, bins=bins, density=True)
            bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
            hist_sems = np.sqrt(hist) / np.sqrt(len(vel_data))
            
            all_hists.append(hist)
            all_hist_sems.append(hist_sems)
            all_bin_centers.append(bin_centers)
            
        self.velocity_pdf = [np.stack(all_bin_centers), np.stack(all_hists), np.stack(all_hist_sems)]
        return self.velocity_pdf
    
    def calculate_sliding_statistics(self, distance_threshold=30):
        
        sliding_events, proximity_times = self.calculate_sliding_and_proximity(distance_threshold)
        all_sliding_frequencies = []
        all_proximity_times = []
        all_total_sliding_events = []
        all_sliding_frequency_errors = []
        
        for n,N_cell in enumerate(self.N_cells):
            
            sliding_frequency = np.sum(sliding_events[n]) / ((np.sum(proximity_times[n])+1E-20)/2)
            all_sliding_frequencies.append(sliding_frequency)
            all_proximity_times.append((np.sum(proximity_times[n])+1E-20)/2)
            all_total_sliding_events.append(np.sum(sliding_events[n]))
            all_sliding_frequency_errors.append(0.1)
            
        self.sliding_statistics = [np.array(all_sliding_frequencies), np.array(all_total_sliding_events), np.array(all_proximity_times), np.array(all_sliding_frequency_errors)]
        return self.sliding_statistics

    
    def calculate_sliding_and_proximity(self, distance_threshold=30):
        
        sliding_events = np.zeros((len(self.N_cells), self.N_part, self.timesteps-1), dtype=int)
        proximity_times = np.zeros((len(self.N_cells), self.N_part, self.max_number_of_cells, self.max_number_of_cells))

        Data_array = self.Data_array
        for n,N_cell in enumerate(self.N_cells):
            for exp in range(self.N_part):
                for t in range(1, self.timesteps):
                    positions_prev = Data_array[exp, t-1, :, 0]
                    positions_curr = Data_array[exp, t, :, 0]
                    
                    index_clean = np.where(np.isnan(positions_curr) == False)[0]
                
                    if (N_cell-(self.d_N+1)) < len(index_clean) < (N_cell+(self.d_N+1)):
    
                        for i in range(self.max_number_of_cells):
                            for j in range(i+1, self.max_number_of_cells):
                                if (positions_prev[i] < positions_prev[j] and positions_curr[i] > positions_curr[j]) or \
                                   (positions_prev[i] > positions_prev[j] and positions_curr[i] < positions_curr[j]):
                                    sliding_events[n,exp, t-1] += 1
        
                        for i in range(self.max_number_of_cells):
                            for j in range(i+1, self.max_number_of_cells):
                                if abs(positions_curr[i] - positions_curr[j]) < distance_threshold:
                                    proximity_times[n,exp, i, j] += 1/6
                                    proximity_times[n,exp, j, i] += 1/6

        return sliding_events, proximity_times

    
    
    def calculate_behavior_statistics_cells(self, thresh_distance, n_cluster_thresh, dT, thresh_flocking, thresh_vel, bins):
        

        All_Collective_behaviors = np.zeros((len(self.N_cells),5))
        
        N_clusters = np.zeros((self.Data_array.shape[0],self.Data_array.shape[1]))
        flocking_lengths = []
        flocking_speeds = []
        
        for n,N_cell in enumerate(self.N_cells):
            n_flock = 0
            n_creep = 0
            n_slide = 0
            n_quies = 0
            n_cell = 0
            
            for exp in range(self.N_part):
                for t in range(self.timesteps):
    
                    pos = self.Data_array[exp,t,:,0]
                    vel = self.Velocity_array[exp,t,:,0]
    
                    index_clean = np.where(np.isnan(pos) == False)[0]
                    clean_positions = pos[index_clean]
                
                    if (N_cell-(self.d_N+1)) < len(index_clean) < (N_cell+(self.d_N+1)):
                        
                        n_cell += len(clean_positions)
                        clustering = DBSCAN(eps=thresh_distance, min_samples=n_cluster_thresh).fit(clean_positions.reshape(-1,1))
                        n_cluster = 0
                        
                        for cluster_id in np.arange(0,max(list(set(clustering.labels_)))+1):
    
                            cells_in_cluster = np.where(clustering.labels_ == cluster_id)[0]
                            ind = np.where(np.in1d(pos, clean_positions[cells_in_cluster]))[0]
    
                            if len(cells_in_cluster) >= n_cluster_thresh:
                                
                                n_cluster += 1
                                Local_order = []
                                Local_rms = []
    
                                for delt in np.arange(t-dT,t+dT+1):
                                    try:
                                        vel = self.Velocity_array[exp,delt,:,0][ind]
                                        Local_order.append(np.abs(np.nanmean(vel/np.abs(vel))))
                                        Local_rms.append(np.sqrt(np.nanmean(vel**2)))
                                    except IndexError:
                                        continue
    
                                Local_order = np.nanmean(np.array(Local_order))
                                Local_rms = np.nanmean(np.array(Local_rms))
    
                                if Local_order > thresh_flocking and Local_rms > thresh_vel:
                                    n_flock += len(ind)
                                    flocking_lengths.append(len(ind))
                                    flocking_speeds.append(np.abs(np.nanmean(self.Velocity_array[exp,t,:,0][ind])))
                                elif Local_order > thresh_flocking and Local_rms < thresh_vel:
                                    n_creep += len(ind)
                                elif Local_order < thresh_flocking and Local_rms > thresh_vel:
                                    n_slide += len(ind)
                                elif Local_order < thresh_flocking and Local_rms < thresh_vel:
                                    n_quies += len(ind)
                                    
                        N_clusters[exp,t] = n_cluster
            
            Collective_behavior = np.zeros(5)
            if n_cell > 0:
                
                Collective_behavior[0] = n_flock/n_cell
                Collective_behavior[1] = n_creep/n_cell
                Collective_behavior[2] = n_slide/n_cell
                Collective_behavior[3] = n_quies/n_cell
                Collective_behavior[4] = 1-np.sum(Collective_behavior[:4])
                
            All_Collective_behaviors[n] = Collective_behavior
        
        self.behavior_stats = [All_Collective_behaviors, np.ones_like(All_Collective_behaviors)*0.05] #these errors will be overwritten by the bootstrapped errors
        
        hist, bin_edges = np.histogram(np.array(flocking_speeds), bins=bins, density=True)
        bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
        hist_sems = np.sqrt(hist) / np.sqrt(len(flocking_speeds))
        self.flocking_speed_pdf = [bin_centers, hist, hist_sems, np.nanmean(np.array(flocking_speeds))]
        
        bins = np.arange(0,60,1)
        hist, bin_edges = np.histogram(np.array(flocking_lengths), bins=bins, density=True)
        bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
        hist_sems = np.sqrt(hist) / np.sqrt(len(flocking_lengths))
        self.flocking_length_pdf = [bin_centers, hist, hist_sems, np.nanmean(np.array(flocking_lengths)), np.nanstd(np.array(flocking_lengths))/np.sqrt(len(flocking_lengths))]
        
        return self.behavior_stats, self.flocking_speed_pdf  #added this final thing, but can be removed if issues arise
    
    
    
    
def compute_phase_space_coverage_2D(Positions, Velocities, x, y):
    
    bin_size_x = np.diff(x)[0]
    bin_size_y = np.diff(y)[0]
    bins_x = x - bin_size_x
    bins_y = y - bin_size_y
    bins_x = np.append(bins_x, x[-1]+bin_size_x/2)
    bins_y = np.append(bins_y, y[-1]+bin_size_y/2)
        
    all_positions = Positions.flatten()
    all_velocities = Velocities.flatten()
    H, xedges, yedges = np.histogram2d(all_positions, all_velocities, bins = [bins_x, bins_y], density = False)
    
    return H

def compute_phase_space_coverage_2D_vi(Distances, Vel1, x, y):
    
    bin_size_x = np.diff(x)[0]
    bin_size_y = np.diff(y)[0]
    bins_x = x - bin_size_x
    bins_y = y - bin_size_y
    bins_x = np.append(bins_x, x[-1]+bin_size_x/2)
    bins_y = np.append(bins_y, y[-1]+bin_size_y/2)

    all_positions = []
    all_velocities_1 = []

    for k in range(Vel1.shape[0]):
        for t in range(Vel1.shape[1]):
            for i in range(Vel1.shape[2]):
                for j in range(Vel1.shape[2]):
                
                    vel_i = Vel1[k,t,i,0]
                    relative_distance = Distances[k,t,i,j,0]
                    
                    all_velocities_1.append(vel_i)
                    all_positions.append(relative_distance)
                    
    All_data = np.stack((np.array(all_positions), np.array(all_velocities_1)), axis = 1)
    
    H, edges = np.histogramdd(All_data, bins = [bins_x, bins_y])
    
    return H

def compute_phase_space_coverage_2D_vj(Distances, Vel1, x, y):
    
    bin_size_x = np.diff(x)[0]
    bin_size_y = np.diff(y)[0]
    bins_x = x - bin_size_x
    bins_y = y - bin_size_y
    bins_x = np.append(bins_x, x[-1]+bin_size_x/2)
    bins_y = np.append(bins_y, y[-1]+bin_size_y/2)

    all_positions = []
    all_velocities_1 = []

    for k in range(Vel1.shape[0]):
        for t in range(Vel1.shape[1]):
            for i in range(Vel1.shape[2]):
                for j in range(Vel1.shape[2]):
                
                    vel_j = Vel1[k,t,j,0]
                    relative_distance = Distances[k,t,i,j,0]
                    
                    all_velocities_1.append(vel_j)
                    all_positions.append(relative_distance)
                    
    All_data = np.stack((np.array(all_positions), np.array(all_velocities_1)), axis = 1)
    
    H, edges = np.histogramdd(All_data, bins = [bins_x, bins_y])
    
    return H

def compute_phase_space_coverage_vivj(Distances, Vel1, Vel2, x, y, z):
    
    bin_size_x = np.diff(x)[0]
    bin_size_y = np.diff(y)[0]
    bin_size_z = np.diff(z)[0]
    bins_x = x - bin_size_x
    bins_y = y - bin_size_y
    bins_z = z - bin_size_z
    bins_x = np.append(bins_x, x[-1]+bin_size_x/2)
    bins_y = np.append(bins_y, y[-1]+bin_size_y/2)
    bins_z = np.append(bins_z, z[-1]+bin_size_z/2)
    
    all_positions = []
    all_velocities_1 = []
    all_velocities_2 = []
    
    for k in range(Vel1.shape[0]):
        for t in range(Vel1.shape[1]):
            for i in range(Vel1.shape[2]):
                for j in range(Vel1.shape[2]):
                
                    vel_i = Vel1[k,t,i,0]
                    vel_j = Vel2[k,t,j,0]
                    relative_distance = Distances[k,t,i,j,0]
                    
                    all_velocities_1.append(vel_i)
                    all_velocities_2.append(vel_j)
                    all_positions.append(relative_distance)
                    
    All_data = np.stack((np.array(all_positions), np.array(all_velocities_2), np.array(all_velocities_1)), axis = 1)
    
    H, edges = np.histogramdd(All_data, bins = [bins_x, bins_y, bins_z])
    
    return H
    
def compute_phase_space_coverage_vij(Distances, Relative_velocities, Vel, x, y, z):
    
    bin_size_x = np.diff(x)[0]
    bin_size_y = np.diff(y)[0]
    bin_size_z = np.diff(z)[0]
    bins_x = x - bin_size_x
    bins_y = y - bin_size_y
    bins_z = z - bin_size_z
    bins_x = np.append(bins_x, x[-1]+bin_size_x/2)
    bins_y = np.append(bins_y, y[-1]+bin_size_y/2)
    bins_z = np.append(bins_z, z[-1]+bin_size_z/2)
    
    all_positions = []
    all_velocities = []
    all_relative_velocities = []
    
    for k in range(Vel.shape[0]):
        for t in range(Vel.shape[1]):
            for i in range(Vel.shape[2]):
                for j in range(Vel.shape[2]):
                
                    vel_i = Vel[k,t,i,0]
                    delta_v = Relative_velocities[k,t,i,j,0]
                    relative_distance = Distances[k,t,i,j,0]
                    
                    all_velocities.append(vel_i)
                    all_relative_velocities.append(delta_v)
                    all_positions.append(relative_distance)
                    
    All_data = np.stack((np.array(all_positions), np.array(all_relative_velocities), np.array(all_velocities)), axis = 1)
    
    H, edges = np.histogramdd(All_data, bins = [bins_x, bins_y, bins_z])
    
    return H
    
def compute_phase_space_coverage_vij_vj(Distances, Relative_velocities, Vel, x, y, z):
    
    bin_size_x = np.diff(x)[0]
    bin_size_y = np.diff(y)[0]
    bin_size_z = np.diff(z)[0]
    bins_x = x - bin_size_x
    bins_y = y - bin_size_y
    bins_z = z - bin_size_z
    bins_x = np.append(bins_x, x[-1]+bin_size_x/2)
    bins_y = np.append(bins_y, y[-1]+bin_size_y/2)
    bins_z = np.append(bins_z, z[-1]+bin_size_z/2)
    
    all_positions = []
    all_velocities = []
    all_relative_velocities = []
    
    for k in range(Vel.shape[0]):
        for t in range(Vel.shape[1]):
            for i in range(Vel.shape[2]):
                for j in range(Vel.shape[2]):
                
                    vel_j = Vel[k,t,j,0]
                    delta_v = Relative_velocities[k,t,i,j,0]
                    relative_distance = Distances[k,t,i,j,0]
                    
                    all_velocities.append(vel_j)
                    all_relative_velocities.append(delta_v)
                    all_positions.append(relative_distance)
                    
    All_data = np.stack((np.array(all_positions), np.array(all_relative_velocities), np.array(all_velocities)), axis = 1)
    
    H, edges = np.histogramdd(All_data, bins = [bins_x, bins_y, bins_z])
    
    return H    
    

def compute_phase_space_coverage_vij_V(Distances, Relative_velocities, Vel, x, y, z):
    
    bin_size_x = np.diff(x)[0]
    bin_size_y = np.diff(y)[0]
    bin_size_z = np.diff(z)[0]
    bins_x = x - bin_size_x
    bins_y = y - bin_size_y
    bins_z = z - bin_size_z
    bins_x = np.append(bins_x, x[-1]+bin_size_x/2)
    bins_y = np.append(bins_y, y[-1]+bin_size_y/2)
    bins_z = np.append(bins_z, z[-1]+bin_size_z/2)
    
    all_positions = []
    all_velocities = []
    all_relative_velocities = []
    
    for k in range(Vel.shape[0]):
        for t in range(Vel.shape[1]):
            for i in range(Vel.shape[2]):
                for j in range(Vel.shape[2]):
                    
                    vel_i = Vel[k,t,j,0]
                    vel_j = Vel[k,t,j,0]
                    delta_v = Relative_velocities[k,t,i,j,0]
                    relative_distance = Distances[k,t,i,j,0]
                    
                    if relative_distance != 0 and delta_v != 0:
                    
                        all_velocities.append(vel_i+vel_j)
                        all_relative_velocities.append(delta_v)
                        all_positions.append(relative_distance)
                    
    All_data = np.stack((np.array(all_positions), np.array(all_relative_velocities), np.array(all_velocities)), axis = 1)
    
    H, edges = np.histogramdd(All_data, bins = [bins_x, bins_y, bins_z], density = True)
    
    return H    
    
    
    
    