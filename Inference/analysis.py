import numpy as np

class StatisticCalculator():
    def __init__(self, Multicellular_data, pairwise = True, bootstrapp = False, N_boot = 40):
        
        self.Data_array = Multicellular_data.Data_array
        self.Velocity_array = Multicellular_data.Velocity_array
        self.bootstrapp = bootstrapp
        self.N_boot = N_boot
        self.N_part = Multicellular_data.N_part
        self.timesteps = Multicellular_data.timesteps
        self.max_number_of_cells = Multicellular_data.max_number_of_cells
        self.deltat = Multicellular_data.deltat
        self.time_exp_list = Multicellular_data.time_exp_list
        self.tau_inf = Multicellular_data.tau_inf
        self.factor = Multicellular_data.factor
        self.rng = np.random.default_rng()
        
        if pairwise:
            self.Pairwise_distances_array = Multicellular_data.Pairwise_distances_array
            self.Pairwise_relative_velocities_array = Multicellular_data.Pairwise_relative_velocities_array
            
    def bootstrap_mean_list(self,list_for_bootstrapping, N_boot):
        
        all_means = []
        for n in range(N_boot):
            bootstrapped_list = self.rng.choice(list_for_bootstrapping, len(list_for_bootstrapping), replace = True)
            all_means.append(np.nanmean(bootstrapped_list))
        
        return np.nanmean(np.array(all_means)), np.nanstd(np.array(all_means))
    
    def bootstrap_distribution(self,list_for_bootstrapping, N_boot, bins):
        
        all_hists = []
        for n in range(N_boot):
            bootstrapped_list = self.rng.choice(list_for_bootstrapping, len(list_for_bootstrapping), replace = True)
            hist, bin_edges = np.histogram(bootstrapped_list, bins=bins, density=True)
            all_hists.append(hist)
            
        return np.nanmean(np.array(all_hists), axis = 0), np.nanstd(np.array(all_hists), axis = 0), bin_edges
            
    def bootsrap_array(self):
        
        random_index = self.rng.choice(np.arange(0,self.N_part), self.N_part, replace = True)
        Data_array_bootstrapped = np.zeros_like(self.Data_array)
        for i_boot,i in enumerate(random_index):
            Data_array_bootstrapped[i_boot] = self.Data_array[i]
        
        return Data_array_bootstrapped
        
            
    def run_statistic_calculation(self, bins_r, bins_v, bins_v2, cutoff):
        
        autocorrelation_results = self.velocity_autocorrelation()
        bins_vel_corr = bins_r
        velocity_correlation = self.calculate_velocity_correlation_vs_distance(bins_vel_corr, cutoff)
        bins_dis = bins_r
        distance_distribution = self.calculate_distance_distribution(bins_dis)
        bins_vel_pdf = bins_v2
        velocity_pdf = self.calculate_velocity_pdf(bins_vel_pdf)
        sliding_statistics = self.calculate_sliding_statistics(distance_threshold=30)
        bins_r = bins_r
        bins_v = np.linspace(0, cutoff, 4)
        velocity_correlation_vel = self.calculate_velocity_correlation_vs_distance_velocity(bins_r, bins_v, cutoff)   
        
        return autocorrelation_results,velocity_correlation,distance_distribution,velocity_pdf,sliding_statistics,velocity_correlation_vel
    
    
    def velocity_autocorrelation(self):
        
        autocorrelation = np.zeros(self.timesteps)
        autocorrelation_error = np.zeros(self.timesteps)
        
        for tau in range(self.timesteps):
            products = []
            for k in range(self.N_part):
                products += list(np.array([self.Velocity_array[k, t, :, 0] * self.Velocity_array[k, t+tau, :, 0] for t in range(self.timesteps-tau)]).flatten())
                
            if self.bootstrapp:
                mean, std = self.bootstrap_mean_list(products, self.N_boot)
                autocorrelation[tau] = mean
                autocorrelation_error[tau] = std
            else:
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
        all_means_array = []
        
        for k in range(len(bins) - 1):
            mask = (distances >= bins[k]) & (distances < bins[k + 1])
            if len(mask)>0:
                all_data_points.append(correlations[mask])
                if self.bootstrapp:
                    bin_means[k], bin_sems[k], all_means = self.bootstrap_mean_list(correlations[mask], self.N_boot)
                    all_means_array.append(all_means)
                else:
                    bin_means[k] = np.nanmean(correlations[mask])
                    bin_sems[k] = np.nanstd(correlations[mask]) / np.sqrt(np.sum(mask))

            else:
                bin_means[k] = np.nan
                bin_sems[k] = np.nan
        
        self.velocity_correlation = [bins[:-1]+dbin/2, bin_means, bin_sems]
        return self.velocity_correlation
    
    
    def calculate_velocity_correlation_vs_distance_old(self, bins, cutoff):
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
        
        all_means = []
                
        for n in range(self.N_boot):
            
            random_index = self.rng.choice(np.arange(len(distances)), len(distances), replace = True)
            distances_boot = distances[random_index]
            correlations_boot = correlations[random_index]
            
            dbin = np.diff(bins)[0]
            bin_means = np.zeros(len(bins[:-1]))*np.nan
                        
            for k in range(len(bins) - 1):
                mask = (distances_boot >= bins[k]) & (distances_boot < bins[k + 1])
                if len(mask)>0:
                    bin_means[k] = np.nanmean(correlations_boot[mask])
                else:
                    bin_means[k] = np.nan
                    
                all_means.append(bin_means)
        
        all_means = np.array(all_means)
        
        self.velocity_correlation = [bins[:-1]+dbin/2, np.nanmean(all_means, axis = 0), np.nanstd(all_means, axis = 0), []]
        return self.velocity_correlation
    
    
    def calculate_velocity_correlation_vs_distance_old_old(self, bins, cutoff):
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
        
        all_means = []
        for k in range(len(bins) - 1):
            all_means.append([])
            
        for n in range(self.N_boot):
            
            random_index = self.rng.choice(np.arange(len(distances)), len(distances), replace = True)
            distances_boot = distances[random_index]
            correlations_boot = correlations[random_index]
            
            dbin = np.diff(bins)[0]
            
            for k in range(len(bins) - 1):
                mask = (distances_boot >= bins[k]) & (distances_boot < bins[k + 1])
                if len(mask)>0:
                    all_means[k] += list(correlations_boot[mask])
                    
        bin_means = np.zeros(len(bins[:-1]))*np.nan
        bin_sems = np.zeros(len(bins[:-1]))*np.nan
        for k in range(len(bins) - 1):
            bin_means[k] = np.nanmean(np.array(all_means[k]))
            bin_sems[k] = np.nanstd(np.array(all_means[k]))/np.sqrt(len(all_means[k]))
            
        self.velocity_correlation = [bins[:-1]+dbin/2, bin_means, bin_sems, []]
        return self.velocity_correlation
    
    
    def calculate_distance_distribution(self, bins):
 
        def P0(x, data_full):
            a = -2 * np.nanmax(data_full)**(-2)
            b = 2 / np.nanmax(data_full)
            return a * x + b

       
        distances = []

        for t in range(self.timesteps):
            for exp in range(self.N_part):
                for i in range(self.max_number_of_cells):
                    for j in range(i + 1, self.max_number_of_cells):
                        dist = np.abs(self.Data_array[exp, t, i, 0] - self.Data_array[exp, t, j, 0])
                        distances.extend(dist[~np.isnan(dist)])

        distances = np.array(distances)
        
        if self.bootstrapp:
            hist, hist_sems, bin_edges = self.bootstrap_distribution(distances, self.N_boot, bins)
            bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
        else:
            hist, bin_edges = np.histogram(distances, bins=bins, density=True)
            bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
            hist_sems = np.sqrt(hist) / np.sqrt(len(distances))

        self.distance_distribution = [bin_centers, hist / P0(bin_centers, self.Data_array), hist_sems / P0(bin_centers, self.Data_array)]
        return self.distance_distribution
    
    
    def calculate_velocity_pdf(self, bins):
        vel_data = np.abs(self.Velocity_array.flatten())
        vel_data = vel_data[~np.isnan(vel_data)]
        
        if self.bootstrapp:
            hist, hist_sems, bin_edges = self.bootstrap_distribution(vel_data, self.N_boot, bins)
            bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
        else:
            hist, bin_edges = np.histogram(vel_data, bins=bins, density=True)
            bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
            hist_sems = np.sqrt(hist) / np.sqrt(len(vel_data))

        self.velocity_pdf = [bin_centers, hist, hist_sems]
        return self.velocity_pdf
    
    def calculate_sliding_statistics(self, distance_threshold=30):
        
        if self.bootstrapp:
            all_sliding_frequencies = []
            all_total_sliding_events = []
            all_total_proximity_times = []
            
            for n in range(self.N_boot):
                sliding_events_sum, total_proximity_time, sliding_events, proximity_times = self.calculate_sliding_and_proximity(distance_threshold)
                sliding_frequency = np.sum(sliding_events_sum) / np.sum(total_proximity_time)
                total_sliding_events = np.sum(sliding_events_sum)
                total_proximity_times = np.sum(total_proximity_time)
                dots = np.sum(sliding_events, axis=-1) / np.sum(proximity_times, axis=(-1, -2))
                
                all_sliding_frequencies.append(sliding_frequency)
                all_total_sliding_events.append(total_sliding_events)
                all_total_proximity_times.append(total_proximity_times)
                
            sliding_frequency = np.nanmean(np.array(all_sliding_frequencies))
            sliding_frequency_error = np.nanstd(np.array(all_sliding_frequencies))
            total_sliding_events = np.nanmean(np.array(all_total_sliding_events))
            total_proximity_times = np.nanmean(np.array(all_total_proximity_times))
                
        else:
            sliding_events_sum, total_proximity_time, sliding_events, proximity_times = self.calculate_sliding_and_proximity(distance_threshold)
            sliding_frequency = np.sum(sliding_events_sum) / np.sum(total_proximity_time)
            total_sliding_events = np.sum(sliding_events_sum)
            total_proximity_times = np.sum(total_proximity_time)
            dots = np.sum(sliding_events, axis=-1) / np.sum(proximity_times, axis=(-1, -2))
            sliding_frequency_error = 1

        self.sliding_statistics = [sliding_frequency, total_sliding_events, total_proximity_times, dots, sliding_frequency_error]
        return self.sliding_statistics
            
    
    def calculate_sliding_and_proximity(self, distance_threshold=30):
        sliding_events = np.zeros((self.N_part, self.timesteps-1), dtype=int)
        proximity_times = np.zeros((self.N_part, self.max_number_of_cells, self.max_number_of_cells))

        if self.bootstrapp:
            Data_array = self.bootsrap_array()
        else:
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
                    if self.bootstrapp:
                        bin_means[k,l], bin_sems[k,l] = self.bootstrap_mean_list(correlations[mask], self.N_boot)
                    else:
                        bin_means[k,l] = np.nanmean(correlations[mask])
                        bin_sems[k,l] = np.nanstd(correlations[mask]) / np.sqrt(np.sum(mask))
                else:
                    bin_means[k,l] = np.nan
                    bin_sems[k,l] = np.nan
                
        self.velocity_correlation_velocity = [bins_r[:-1]+dbinr/2, bins_v[:-1]+dbinv/2, bin_means, bin_sems]
        return self.velocity_correlation_velocity
    
    
    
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
    
    
    
    
    
    