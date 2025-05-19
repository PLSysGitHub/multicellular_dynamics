import numpy as np
from sklearn.cluster import DBSCAN

class StatisticCalculator():
    def __init__(self, Multicellular_data, pairwise = True, bootstrapp = False, N_boot = 40):
        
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
        behavior_stats,flocking_speed_pdf,flocking_length_pdf = self.calculate_behavior_statistics_cells(thresh_distance, n_cluster_thresh, dT, thresh_flocking, thresh_vel, bins_vel_pdf)
        
        return autocorrelation_results,velocity_correlation,distance_distribution,velocity_pdf,sliding_statistics,behavior_stats,flocking_speed_pdf
    
    
    def velocity_autocorrelation(self):
        
        autocorrelation = np.zeros(self.timesteps)
        autocorrelation_error = np.zeros(self.timesteps)
        
        for tau in range(self.timesteps):
            products = []
            for k in range(self.N_part):
                products += list(np.array([self.Velocity_array[k, t, :, 0] * self.Velocity_array[k, t+tau, :, 0] for t in range(self.timesteps-tau)]).flatten())
                
            autocorrelation[tau] = np.nanmean(np.array(products))
            autocorrelation_error[tau] = np.nanstd(np.array(products))/np.sqrt(len(products))
                
        normalized_autocorrelation = autocorrelation / autocorrelation[0]
        normalized_error = autocorrelation_error / autocorrelation[0]
        
        self.autocorrelation_results = [np.arange(self.timesteps)*self.deltat, 
                                        normalized_autocorrelation, 
                                        normalized_error]
        
        return self.autocorrelation_results
    
    
    def calculate_velocity_correlation_vs_distance(self, bins, cutoff):
        distances = []
        correlations = []
        for exp in range(self.N_part):
            for t in range(self.timesteps):
                for i in range(self.max_number_of_cells):
                    for j in range(i+1, self.max_number_of_cells):

                        dist = np.abs(self.Data_array[exp, t, i, 0] - self.Data_array[exp, t, j, 0])
                        
                        if ~np.isnan(dist) & ~np.isnan(self.Velocity_array[exp, t, i, 0]) & ~np.isnan(self.Velocity_array[exp, t, j, 0]):
                            if np.abs(self.Velocity_array[exp, t, i, 0]) < cutoff and np.abs(self.Velocity_array[exp, t, j, 0]) < cutoff:
                        
                                distances.append(dist)
                                correlations.append(self.Velocity_array[exp, t, i, 0] * self.Velocity_array[exp, t, j, 0])

        distances = np.array(distances)
        correlations = np.array(correlations)
        
        dbin = np.diff(bins)[0]
        bin_means = np.zeros(len(bins[:-1]))*np.nan
        bin_sems = np.zeros(len(bins[:-1]))*np.nan
        
        all_data_points = []
        
        for k in range(len(bins) - 1):
            mask = (distances >= bins[k]) & (distances < bins[k + 1])
            if len(mask)>0:
                all_data_points.append(correlations[mask])
                bin_means[k] = np.nanmean(correlations[mask])
                bin_sems[k] = np.nanstd(correlations[mask]) / np.sqrt(np.sum(mask))

            else:
                bin_means[k] = np.nan
                bin_sems[k] = np.nan
        
        self.velocity_correlation = [bins[:-1]+dbin/2, bin_means/self.mean_velocity**2, bin_sems/self.mean_velocity**2, self.mean_velocity]
        return self.velocity_correlation
    
    
    def calculate_distance_distribution(self):
 
        bins = np.arange(0,488,15)
        
        def P0(x, data_full):
            a = -2 * 488**(-2)
            b = 2 / 488
            return a * x + b
        
        distances = []
        for exp in range(self.N_part):
            for t in range(self.timesteps):
                for i in range(self.max_number_of_cells):
                    for j in range(i+1, self.max_number_of_cells):

                        dist = np.abs(self.Data_array[exp, t, i, 0] - self.Data_array[exp, t, j, 0])
                        distances.append(dist)
                        
        distances = np.array(distances)
        hist, bin_edges = np.histogram(distances, bins=bins, density=True)
        bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
        hist_sems = np.sqrt(hist) / np.sqrt(len(distances))

        self.distance_distribution = [bin_centers, hist / P0(bin_centers, self.Data_array), hist_sems / P0(bin_centers, self.Data_array)]
        return self.distance_distribution
    
    
    def calculate_velocity_pdf(self, bins):
        vel_data = np.abs(self.Velocity_array.flatten())
        vel_data = vel_data[~np.isnan(vel_data)]
        
        hist, bin_edges = np.histogram(vel_data, bins=bins, density=True)
        bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
        hist_sems = np.sqrt(hist) / np.sqrt(len(vel_data))

        self.velocity_pdf = [bin_centers, hist, hist_sems]
        return self.velocity_pdf
    
    def calculate_sliding_statistics(self, distance_threshold=30):
        
        sliding_events_sum, total_proximity_time, sliding_events, proximity_times = self.calculate_sliding_and_proximity(distance_threshold)
        sliding_frequency = np.sum(sliding_events_sum) / (np.sum(total_proximity_time)+1E-20)
        total_sliding_events = np.sum(sliding_events_sum)
        total_proximity_times = np.sum(total_proximity_time)
        dots = np.sum(sliding_events, axis=-1) / (np.sum(proximity_times, axis=(-1, -2))+1E-20)
        sliding_frequency_error = 0.1

        self.sliding_statistics = [sliding_frequency, total_sliding_events, total_proximity_times, dots, sliding_frequency_error]
        return self.sliding_statistics

    
    def calculate_sliding_and_proximity(self, distance_threshold=30):
        sliding_events = np.zeros((self.N_part, self.timesteps-1), dtype=int)
        proximity_times = np.zeros((self.N_part, self.max_number_of_cells, self.max_number_of_cells))

        Data_array = self.Data_array
            
        for exp in range(self.N_part):
            for t in range(1, self.timesteps):
                
                positions_prev = Data_array[exp, t-1, :, 0]
                positions_curr = Data_array[exp, t, :, 0]

                for i in range(self.max_number_of_cells):
                    for j in range(i+1, self.max_number_of_cells):
                        if (positions_prev[i] < positions_prev[j] and positions_curr[i] > positions_curr[j]) or \
                           (positions_prev[i] > positions_prev[j] and positions_curr[i] < positions_curr[j]):
                            sliding_events[exp, t-1] += 1

                for i in range(self.max_number_of_cells):
                    for j in range(i+1, self.max_number_of_cells):
                        if abs(positions_curr[i] - positions_curr[j]) < distance_threshold:
                            proximity_times[exp, i, j] += 1/6
                            proximity_times[exp, j, i] += 1/6

        total_proximity_time = np.sum(proximity_times, axis=(1, 2)) / 2
        sliding_events_sum = np.sum(sliding_events, axis=0)

        return sliding_events_sum, total_proximity_time, sliding_events, proximity_times / 2
    
    def calculate_velocity_correlation_vs_distance_velocity(self, bins_r, bins_v, cutoff):
        distances = []
        correlations = []
        speeds = []

        for exp in range(self.N_part):
            for t in range(self.timesteps):
                for i in range(self.max_number_of_cells):
                    for j in range(i+1, self.max_number_of_cells):

                        dist = np.abs(self.Data_array[exp, t, i, 0] - self.Data_array[exp, t, j, 0])
                        
                        if ~np.isnan(dist) & ~np.isnan(self.Velocity_array[exp, t, i, 0]) & ~np.isnan(self.Velocity_array[exp, t, j, 0]):
                            if np.abs(self.Velocity_array[exp, t, i, 0]) < cutoff and np.abs(self.Velocity_array[exp, t, j, 0]) < cutoff:
                        
                                distances.append(dist)
                                correlations.append(self.Velocity_array[exp, t, i, 0] * self.Velocity_array[exp, t, j, 0])
                                speeds.append(np.abs(self.Velocity_array[exp, t, i, 0]))

        distances = np.array(distances)
        correlations = np.array(correlations)
        speeds = np.array(speeds)
                
        dbinr = np.diff(bins_r)[0]
        dbinv = np.diff(bins_v)[0]
        bin_means = np.zeros((len(bins_r)-1, len(bins_v)-1))*np.nan
        bin_sems = np.zeros((len(bins_r)-1, len(bins_v)-1))*np.nan

        for k in range(len(bins_r) - 1):
            for l in range(len(bins_v) - 1):
                
                mask_r = (distances >= bins_r[k]) & (distances < bins_r[k + 1])
                mask_v = (speeds >= bins_v[l]) & (speeds < bins_v[l + 1])
                mask = np.logical_and(mask_r, mask_v)
                               
                if len(mask)>0:
                    bin_means[k,l] = np.nanmean(correlations[mask])
                    bin_sems[k,l] = np.nanstd(correlations[mask]) / np.sqrt(np.sum(mask))
                else:
                    bin_means[k,l] = np.nan
                    bin_sems[k,l] = np.nan
                
        self.velocity_correlation_velocity = [bins_r[:-1]+dbinr/2, bins_v[:-1]+dbinv/2, bin_means, bin_sems]
        return self.velocity_correlation_velocity
    
    
    def calculate_behavior_statistics(self, thresh_distance, n_cluster_thresh, dT, thresh_flocking, thresh_vel):
        
        n_flock = 0
        n_creep = 0
        n_slide = 0
        n_quies = 0
        n_cluster_list = 0
        
        N_clusters = np.zeros((self.Data_array.shape[0],self.Data_array.shape[1]))
        
        for exp in range(self.N_part):
            for t in range(self.timesteps):

                pos = self.Data_array[exp,t,:,0]
                vel = self.Velocity_array[exp,t,:,0]

                index_clean = np.where(np.isnan(pos) == False)[0]
                clean_positions = pos[index_clean]

                if len(clean_positions) > 0:

                    clustering = DBSCAN(eps=thresh_distance, min_samples=n_cluster_thresh).fit(clean_positions.reshape(-1,1))
                    n_cluster = 0

                    for cluster_id in np.arange(0,max(list(set(clustering.labels_)))+1):

                        cells_in_cluster = np.where(clustering.labels_ == cluster_id)[0]
                        ind = np.where(np.in1d(pos, clean_positions[cells_in_cluster]))[0]

                        if len(cells_in_cluster) >= n_cluster_thresh:
                            n_cluster += 1
                            n_cluster_list += 1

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
                                n_flock += 1
                            elif Local_order > thresh_flocking and Local_rms < thresh_vel:
                                n_creep += 1
                            elif Local_order < thresh_flocking and Local_rms > thresh_vel:
                                n_slide += 1
                            elif Local_order < thresh_flocking and Local_rms < thresh_vel:
                                n_quies += 1

                    N_clusters[exp,t] = n_cluster
         
        Collective_behavior = np.zeros(4)
        if n_cluster_list > 0:
            Collective_behavior[0] = n_flock/n_cluster_list
            Collective_behavior[1] = n_creep/n_cluster_list
            Collective_behavior[2] = n_slide/n_cluster_list
            Collective_behavior[3] = n_quies/n_cluster_list
        
        self.behavior_stats = [Collective_behavior, n_cluster_list, N_clusters, np.array([0.05,0.05,0.05,0.05])] #these errors will be overwritten by the bootstrapped errors
        
        return self.behavior_stats
    
    
    def calculate_behavior_statistics_cells(self, thresh_distance, n_cluster_thresh, dT, thresh_flocking, thresh_vel, bins):
        
        n_flock = 0
        n_creep = 0
        n_slide = 0
        n_quies = 0
        n_cell = 0
        
        N_clusters = np.zeros((self.Data_array.shape[0],self.Data_array.shape[1]))
        flocking_lengths = []
        flocking_speeds = []
        
        for exp in range(self.N_part):
            for t in range(self.timesteps):

                pos = self.Data_array[exp,t,:,0]
                vel = self.Velocity_array[exp,t,:,0]

                index_clean = np.where(np.isnan(pos) == False)[0]
                clean_positions = pos[index_clean]

                if len(clean_positions) > 0:
                    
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
        
        self.behavior_stats = [Collective_behavior, n_cell, N_clusters, np.array([0.05,0.05,0.05,0.05,0.05])] #these errors will be overwritten by the bootstrapped errors
        
        hist, bin_edges = np.histogram(np.array(flocking_speeds), bins=bins, density=True)
        bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
        hist_sems = np.sqrt(hist) / np.sqrt(len(flocking_speeds))
        self.flocking_speed_pdf = [bin_centers, hist, hist_sems, np.nanmean(np.array(flocking_speeds))]
        
        bins = np.arange(0,60,1)
        hist, bin_edges = np.histogram(np.array(flocking_lengths), bins=bins, density=True)
        bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
        hist_sems = np.sqrt(hist) / np.sqrt(len(flocking_lengths))
        self.flocking_length_pdf = [bin_centers, hist, hist_sems, np.nanmean(np.array(flocking_lengths))]
        
        return self.behavior_stats, self.flocking_speed_pdf, self.flocking_length_pdf
    
    
    def calculate_behavior_statistics_cells_density(self, thresh_distance, n_cluster_thresh, dT, thresh_flocking, thresh_vel, bins):
        
        N_cells = np.arange(3,15,2)
        All_Collective_behaviors = np.zeros((len(N_cells),5))
        
        N_clusters = np.zeros((self.Data_array.shape[0],self.Data_array.shape[1]))
        flocking_lengths = []
        flocking_speeds = []
        
        for n,N_cell in enumerate(N_cells):
            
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
                
                    if (N_cell-2) < len(clean_positions) < (N_cell+2):
                        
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
        
        self.behavior_stats_density = [All_Collective_behaviors, np.ones_like(All_Collective_behaviors)*0.05] #these errors will be overwritten by the bootstrapped errors
        
        hist, bin_edges = np.histogram(np.array(flocking_speeds), bins=bins, density=True)
        bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
        hist_sems = np.sqrt(hist) / np.sqrt(len(flocking_speeds))
        self.flocking_speed_pdf = [bin_centers, hist, hist_sems, np.nanmean(np.array(flocking_speeds))]
        
        bins = np.arange(0,60,1)
        hist, bin_edges = np.histogram(np.array(flocking_lengths), bins=bins, density=True)
        bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
        hist_sems = np.sqrt(hist) / np.sqrt(len(flocking_lengths))
        self.flocking_length_pdf = [bin_centers, hist, hist_sems, np.nanmean(np.array(flocking_lengths))]
        
        return self.behavior_stats_density
    
    
    
    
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
    
    
    
    