import numpy as np

class StatisticCalculator():
    def __init__(self, Multicellular_data, pairwise = True, bootstrapp = False):
        
        self.Data_array = Multicellular_data.Data_array
        self.Velocity_array = Multicellular_data.Velocity_array
        
        if bootstrapp:
          self.Data_array,self.Velocity_array = Multicellular_data.Data_array_bootstrapped, Multicellular_data.Velocity_array_bootstrapped
        
        self.N_part = Multicellular_data.N_part
        self.timesteps = Multicellular_data.timesteps
        self.max_number_of_cells = Multicellular_data.max_number_of_cells
        self.deltat = Multicellular_data.deltat
        self.time_exp_list = Multicellular_data.time_exp_list
        self.tau_inf = Multicellular_data.tau_inf
        self.factor = Multicellular_data.factor
        
        if pairwise:
            self.Pairwise_distances_array = Multicellular_data.Pairwise_distances_array
            self.Pairwise_relative_velocities_array = Multicellular_data.Pairwise_relative_velocities_array
            

    def velocity_autocorrelation(self):
        self.autocorrelation = np.zeros((self.N_part, self.timesteps))
        
        for k in range(self.N_part):
            for tau in range(self.timesteps):
                products = [self.Velocity_array[k, t, :, 0] * self.Velocity_array[k, t+tau, :, 0] 
                            for t in range(self.timesteps-tau)]
                self.autocorrelation[k, tau] = np.nanmean(np.array(products))
        
        mean_statistic = np.nanmean(self.autocorrelation, axis=0)
        std_statistic = np.nanstd(self.autocorrelation, axis=0)
        sem_statistic = std_statistic / np.sqrt(self.autocorrelation.shape[0])
        normalized_statistic = mean_statistic / mean_statistic[0]
        normalized_sem = sem_statistic / mean_statistic[0]
        
        self.autocorrelation_results = [np.arange(self.timesteps)*self.deltat, 
                                        normalized_statistic, 
                                        normalized_sem]
        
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
                            if np.abs(self.Velocity_array[exp, t, i, 0]) < cutoff:
                        
                                distances.append(dist)
                                correlations.append(self.Velocity_array[exp, t, i, 0] * self.Velocity_array[exp, t, j, 0])

        distances = np.array(distances)
        correlations = np.array(correlations)
        
        dbin = np.diff(bins)[0]
        bin_means = np.zeros(len(bins[:-1]))*np.nan
        bin_sems = np.zeros(len(bins[:-1]))*np.nan

        for k in range(len(bins) - 1):
            mask = (distances >= bins[k]) & (distances < bins[k + 1])
            if len(mask)>0:
                bin_means[k] = np.nanmean(correlations[mask])
                bin_sems[k] = np.nanstd(correlations[mask]) / np.sqrt(np.sum(mask))
            else:
                bin_means[k] = np.nan
                bin_sems[k] = np.nan
        
        self.velocity_correlation = [bins[:-1]+dbin/2, bin_means, bin_sems]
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
        sliding_frequency = np.sum(sliding_events_sum) / np.sum(total_proximity_time)
        total_sliding_events = np.sum(sliding_events_sum)
        total_proximity_times = np.sum(total_proximity_time)
        dots = np.sum(sliding_events, axis=-1) / np.sum(proximity_times, axis=(-1, -2))

        self.sliding_statistics = [sliding_frequency, total_sliding_events, total_proximity_times, dots]
        return self.sliding_statistics
    
    def calculate_sliding_and_proximity(self, distance_threshold=30):
        sliding_events = np.zeros((self.N_part, self.timesteps-1), dtype=int)
        proximity_times = np.zeros((self.N_part, self.max_number_of_cells, self.max_number_of_cells))

        for exp in range(self.N_part):
            for t in range(1, self.timesteps):
                
                positions_prev = self.Data_array[exp, t-1, :, 0]
                positions_curr = self.Data_array[exp, t, :, 0]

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
    
    def calculate_velocity_correlation_vs_distance_velocity(self, bins_r, bins_v):
        distances = []
        correlations = []
        speeds = []
        for t in range(self.timesteps):
            for exp in range(self.N_part):
                for i in range(self.max_number_of_cells):
                    for j in range(i + 1, self.max_number_of_cells):
                        dist = np.abs(self.Data_array[exp, t, i, 0] - self.Data_array[exp, t, j, 0])
                        valid_mask = ~np.isnan(dist) & ~np.isnan(self.Velocity_array[exp, t, i, 0]) & ~np.isnan(self.Velocity_array[exp, t, j, 0])
                        distances.extend(dist[valid_mask])
                        #correlations.extend((np.sign(self.Velocity_array[exp, t, i, 0]) * np.sign(self.Velocity_array[exp, t, j, 0]))[valid_mask])
                        correlations.extend((self.Velocity_array[exp, t, i, 0] * self.Velocity_array[exp, t, j, 0])[valid_mask])
                        #correlations.extend((self.Velocity_array[exp, t, i, 0] * self.Velocity_array[exp, t, j, 0] / np.abs(self.Velocity_array[exp, t, i, 0]))[valid_mask])
                        speeds.extend(np.abs(self.Velocity_array[exp, t, j, 0][valid_mask]))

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
    
    
    
    
    
    