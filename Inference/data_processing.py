import numpy as np

class Multicellular_data:
    def __init__(self, Data_array, deltat, tau_inf, factor, factor_divide, density, N_cells, d_N):
        
        self.rng = np.random.default_rng()
        self.Data_array = Data_array
        self.N_part = self.Data_array.shape[0]
        self.density = density
        self.N_cells = N_cells
        self.d_N = d_N
        self.preprocess_and_mirror_data() # KEEEEEPP HEEEEERRREEEE
        
        self.N_part_mirrored = int(self.Data_array.shape[0]*2)
        
        self.timesteps = self.Data_array.shape[1]
        self.max_number_of_cells = self.Data_array.shape[2]
        self.deltat = deltat
        self.time_exp_list = np.arange(0, self.timesteps * self.deltat, self.deltat)
        self.tau_inf = tau_inf
        self.factor = factor
        self.factor_divide = factor_divide
        
        self.Velocity_array = self.calculate_velocities(self.Data_array)
        self.Velocity_array_mirrored = self.calculate_velocities(self.Data_array_mirrored)
        
        self.bootstrapp_data()
        self.calculate_position_and_velocity_differences()
        
        
    def bootstrapp_data(self):
        
        nonempty_arrays = []
        for i in range(self.N_part):
            if len(np.where(np.isnan(self.Data_array[i].flatten())==False)[0])>0:
                nonempty_arrays.append(i)
        nonempty_arrays = np.array(nonempty_arrays)
        
        if len(nonempty_arrays) > 0:
            
            random_index = self.rng.choice(nonempty_arrays, self.N_part, replace = True)
            
            self.Data_array_bootstrapped = np.zeros_like(self.Data_array)
            self.Velocity_array_bootstrapped = np.zeros_like(self.Velocity_array)
            
            for i_boot,i in enumerate(random_index):
                
                self.Data_array_bootstrapped[i_boot] = self.Data_array[i]
                self.Velocity_array_bootstrapped[i_boot] = self.Velocity_array[i]
            
            self.enough_data = True
        
        else:
            self.enough_data = False

            
    
    def calculate_velocities(self, array):
        
        Velocity_array = np.zeros(array.shape)
        for k in range(array.shape[0]):
            for t in range(1, self.timesteps-1):
                Velocity_array[k, t, :, 0] = (array[k, t+1, :, 0] - array[k, t, :, 0]) / self.deltat
                Velocity_array[k, t, :, 1] = (array[k, t+1, :, 1] - array[k, t, :, 1]) / self.deltat
        Velocity_array[Velocity_array== 0] = np.nan
        return Velocity_array
    
    
    def calculate_position_and_velocity_differences(self):
        
        self.Pairwise_distances_array = np.zeros((self.N_part, self.timesteps, self.max_number_of_cells, self.max_number_of_cells, 1))
        self.Pairwise_relative_velocities_array = np.zeros((self.N_part, self.timesteps, self.max_number_of_cells, self.max_number_of_cells, 1))
        
        for k in range(self.N_part):
            for t in range(1, self.timesteps-1):
                positions = self.Data_array[k,t,:,0]
                self.Pairwise_distances_array[k,t,:,:,0] = positions[:, np.newaxis] - positions[np.newaxis, :]
                velocities = self.Velocity_array[k,t,:,0]
                self.Pairwise_relative_velocities_array[k,t,:,:,0] = velocities[:, np.newaxis] - velocities[np.newaxis, :]
    
    
    def preprocess_and_mirror_data(self):
        
        self.Data_array[self.Data_array == 0] = np.nan
        self.Data_array -= np.nanmin(self.Data_array)
        
        if self.density:
            
            N_part, N, N_possible_cells, N_dim = self.Data_array.shape
            filtered_data = np.full_like(self.Data_array, np.nan)  # Start with all NaNs
            
            for exp in range(N_part):
                for t in range(N):

                    x_positions = self.Data_array[exp,t,:,0]
                    y_positions = self.Data_array[exp,t,:,1]
                    index_clean = np.where(np.isnan(x_positions) == False)[0]
                    N_real_cells = len(index_clean)
                    if N_real_cells > self.N_cells-(self.d_N+1) and N_real_cells < self.N_cells+(self.d_N+1):
                        filtered_data[exp, t, :, 0] = x_positions
                        filtered_data[exp, t, :, 1] = y_positions
            
            self.Data_array = filtered_data
            
        self.Data_array_mirrored = np.append(self.Data_array, -self.Data_array + np.nanmax(self.Data_array), axis=0)
        

    def calculate_memory_effect(self):
        max_memory_steps = 10 * int(self.tau_inf / self.deltat)
        memory_kernel_values_cutoff = np.exp(-np.arange(max_memory_steps) * self.deltat / self.tau_inf)

        self.memory_effect = np.zeros_like(self.Velocity_array_mirrored)
        
        for experiment in range(self.N_part_mirrored):
            for timepoint in range(1, self.timesteps):
                start_index = max(0, timepoint - len(memory_kernel_values_cutoff))
                end_index = timepoint
                velocities_slice = self.Velocity_array_mirrored[experiment, start_index:end_index, :, 0]
                memory_kernel_slice = memory_kernel_values_cutoff[:end_index - start_index]
    
                memory_kernel_slice = memory_kernel_slice[::-1]
                memory_kernel_slice = memory_kernel_slice.reshape(len(memory_kernel_slice), 1)
    
                self.memory_effect[experiment, timepoint, :, 0] = self.factor * np.nansum(velocities_slice * memory_kernel_slice * self.deltat, axis=0)
    
                self.memory_effect[experiment, 0, :, 0] = 0
                self.memory_effect[experiment, 1, :, 0] = 0


    def process_data_windows(self):
        transformed_data = []

        for exp in range(self.N_part_mirrored):
            for timepoint in range(self.timesteps - 3):
                window = self.Data_array_mirrored[exp, timepoint:timepoint+4, :, 0:1]/self.factor_divide
                transformed_data.append(window)

        self.transformed_data_array = np.array(transformed_data)
        self.processed_data = []

        for window in self.transformed_data_array:
            valid_cells = []

            for cell_idx in range(window.shape[1]):
                cell_data = window[:, cell_idx, :]

                if not np.isnan(cell_data).any():
                    valid_cells.append(cell_data)

            if valid_cells:
                processed_window = np.stack(valid_cells, axis=1)
                self.processed_data.append(processed_window)
                

    def process_data_windows_memory(self):
        transformed_data_mem = []
        for exp in range(self.N_part_mirrored):
            for timepoint in range(self.timesteps - 3):
                window = self.memory_effect[exp, timepoint:timepoint+4, :, 0:1]/self.factor_divide
                transformed_data_mem.append(window)

        self.transformed_data_mem_array = np.array(transformed_data_mem)
        self.processed_data_mem = []
        i = 0

        for window in self.transformed_data_array:
            valid_cells = []
            window_mem = self.transformed_data_mem_array[i]

            for cell_idx in range(window.shape[1]):
                cell_data = window[:, cell_idx, :]
                cell_data_mem = window_mem[:, cell_idx, :]

                if not np.isnan(cell_data).any():
                    valid_cells.append(cell_data_mem)

            if valid_cells:
                processed_window = np.stack(valid_cells, axis=1)
                self.processed_data_mem.append(processed_window)
            i += 1
    
    
    def convert_data_to_ULI(self, percentile):
        self.calculate_memory_effect()
        self.process_data_windows()
        self.process_data_windows_memory()

        self.T_data = np.array([np.array([self.deltat * j for j in range(len(self.processed_data[0]))]) for _ in range(len(self.processed_data))])
        self.boundary_centre = np.nanmax(self.Data_array) / 2

        self.processed_data_mem_zero = []
        for mem in self.processed_data_mem:
            self.processed_data_mem_zero.append(np.zeros_like(mem))
            
        v0 = np.nanpercentile(np.abs(self.Velocity_array.flatten()), percentile)
        
        random_index = self.rng.choice(np.arange(0,len(self.processed_data)), len(self.processed_data), replace = True)
        
        self.processed_data_bootstrapped = []
        self.processed_data_mem_bootstrapped = []
        self.processed_data_mem_zero_bootstrapped = []
        
        for i in random_index:
            
            self.processed_data_bootstrapped.append(self.processed_data[i])
            self.processed_data_mem_bootstrapped.append(self.processed_data_mem[i])
            self.processed_data_mem_zero_bootstrapped.append(self.processed_data_mem_zero[i])
                    
        return self.processed_data, self.processed_data_mem, self.T_data, self.boundary_centre, self.processed_data_mem_zero, v0
