import numpy as np
import os
import sys
sys.path.append("SIFI_markov_memory_v0.3.1/")
import seaborn as sns
import matplotlib.pyplot as plt
from StochasticInertialForceInference import StochasticInertialForceInference
from StochasticInertialForceInference import StochasticTrajectoryData

class InferencePerformer:
    def __init__(self, Multicellular_data, basis, order, dim, bootstrapped):
        
        if not bootstrapped:
            self.processed_data = Multicellular_data.processed_data
            self.processed_data_mem = Multicellular_data.processed_data_mem
            self.processed_data_mem_zero = Multicellular_data.processed_data_mem_zero
        else:
            self.processed_data = Multicellular_data.processed_data_bootstrapped
            self.processed_data_mem = Multicellular_data.processed_data_mem_bootstrapped
            self.processed_data_mem_zero = Multicellular_data.processed_data_mem_zero_bootstrapped
            
        self.T_data = Multicellular_data.T_data
        self.basis = basis
        self.order = order
        self.dim = dim
        self.deltat = Multicellular_data.deltat
        self.timesteps = Multicellular_data.timesteps
        self.factor = Multicellular_data.factor
        self.tau_inf = Multicellular_data.tau_inf
        self.rng = np.random.default_rng()
        
    def perform_inference(self):
        # Perform the inference for memory and without memory effects
        
        self.F_ansatz_mem, self.F_coefficients_mem, self.D_coefficients_mem, self.partial_information_mem = self.ULI_memory(self.processed_data, self.T_data, self.processed_data_mem)
        self.F_ansatz_no, self.F_coefficients_no, self.D_coefficients_no, self.partial_information_no = self.ULI_no_memory(self.processed_data, self.T_data, self.processed_data_mem_zero)
        
        self.parameters = [self.F_coefficients_no, self.F_coefficients_mem]
        self.ansatzs = [self.F_ansatz_no, self.F_ansatz_mem]

        self.coef_kernel2_mem, self.coef_kernel1_mem, self.boundary_coef_mem, self.single_cell_coef_mem = self.extract_coefficients(self.F_coefficients_mem, self.basis['kernels_cohesion'], self.basis['kernels_alignment'])
        self.coef_kernel2, self.coef_kernel1, self.boundary_coef, self.single_cell_coef = self.extract_coefficients(self.F_coefficients_no, self.basis['kernels_cohesion'], self.basis['kernels_alignment'])
        
        self.inference_results = [self.dim, self.order, self.coef_kernel2_mem, self.coef_kernel1_mem, self.boundary_coef_mem, self.single_cell_coef_mem, self.coef_kernel2, self.coef_kernel1, self.boundary_coef, self.single_cell_coef, self.D_coefficients_mem, self.D_coefficients_no]
    
    def perform_simulations(self, N_particles, oversample, repeats, factor_divide, rate):
        
        self.dt_sim = self.deltat / oversample  # Time step size
        N_steps = self.timesteps * oversample  # Number of time steps
        noise_std = np.sqrt(2 * self.D_coefficients_mem[0][0]) * (1 / np.sqrt(self.dt_sim))  # Standard deviation of the noise
                        
        #self.Data_array_sim_no, self.Velocity_array_sim_no, succes_no = self.simulate_cells(self.F_ansatz_no, 0, repeats, N_steps, N_particles, self.dim, self.factor, self.tau_inf, self.dt_sim, noise_std, factor_divide)
        #self.Data_array_sim_mem, self.Velocity_array_sim_mem, succes_mem = self.simulate_cells(self.F_ansatz_mem, 1, repeats, N_steps, N_particles, self.dim, self.factor, self.tau_inf, self.dt_sim, noise_std, factor_divide)
        
        self.Data_array_sim_no, self.Velocity_array_sim_no, succes_no = self.simulate_cells_cell_division(self.F_ansatz_no, 0, repeats, N_steps, N_particles, self.dim, self.factor, self.tau_inf, self.dt_sim, noise_std, factor_divide, rate)
        self.Data_array_sim_mem, self.Velocity_array_sim_mem, succes_mem = self.simulate_cells_cell_division(self.F_ansatz_mem, 1, repeats, N_steps, N_particles, self.dim, self.factor, self.tau_inf, self.dt_sim, noise_std, factor_divide, rate)
        
        self.time_sim = np.arange(0,N_steps)*self.dt_sim
        self.time_sim_oversampled = np.arange(0,self.timesteps)*self.deltat
        
        return self.Data_array_sim_no, self.Data_array_sim_mem, self.time_sim, self.time_sim_oversampled
        

    def ULI_memory(self, processed_data, T_data, processed_data_mem):
        ULI_data_mem = StochasticTrajectoryData(processed_data, T_data, V_mem=processed_data_mem, trajectory_type='multiple', twoparticlemode=False)
        S2_mem = StochasticInertialForceInference(ULI_data_mem)
        S2_mem.compute_current(self.basis)
        S2_mem.compute_diffusion(method='noisy')
        S2_mem.compute_force()
        S2_mem.compute_force_error()
        
        F_ansatz_mem = S2_mem.F_ansatz
        F_coefficients_mem = S2_mem.F_coefficients
        D_coefficients_mem = S2_mem.D_average
        partial_information = S2_mem.partial_information
        
        return F_ansatz_mem, F_coefficients_mem, D_coefficients_mem, partial_information
    
    
    def ULI_no_memory(self, processed_data, T_data, processed_data_mem_zero):
        ULI_data_mem = StochasticTrajectoryData(processed_data, T_data, V_mem=processed_data_mem_zero, trajectory_type='multiple', twoparticlemode=False)
        S2_mem = StochasticInertialForceInference(ULI_data_mem)
        S2_mem.compute_current(self.basis)
        S2_mem.compute_diffusion(method='noisy')
        S2_mem.compute_force()
        S2_mem.compute_force_error()

        F_ansatz_no = S2_mem.F_ansatz
        D_coefficients_no = S2_mem.D_average
        F_coefficients_no = S2_mem.F_coefficients
        partial_information = S2_mem.partial_information
        
        return F_ansatz_no, F_coefficients_no, D_coefficients_no, partial_information
    
    
    def extract_coefficients(self, F_coefficients, kernels_1, kernels_2):
        coefficients_length = F_coefficients.shape[1]
        split_index_2 = coefficients_length - len(kernels_2)
        split_index_1 = split_index_2 - len(kernels_1)
        boundary_index = split_index_1 - 1
        
        coef_kernel2 = F_coefficients[0][split_index_2:]
        coef_kernel1 = F_coefficients[0][split_index_1:split_index_2]
        boundary_coef = F_coefficients[0][boundary_index]
        single_cell_coef = F_coefficients[0][0:boundary_index]

        return coef_kernel2, coef_kernel1, boundary_coef, single_cell_coef
    
    
    def simulate_cells(self, F_ansatz, idx, repeats, N, N_particles, dim, factor, tau_inf, dt_sim, noise_std, factor_divide):
        
        v_stat_list = np.zeros((repeats, N, N_particles, dim))
        pos_stat_list = np.zeros((repeats, N, N_particles, dim))
        
        for repeat in range(repeats):
            if idx == 0:
                gamma_m = 0
            else:
                gamma_m = factor

            tau = tau_inf

            max_memory_steps = 10 * int(tau / dt_sim)
            memory_kernel_values = np.exp(-1 * np.arange(max_memory_steps) * dt_sim / tau)

            cutoff_value = 0.001
            cutoff_index = np.argmax(memory_kernel_values < cutoff_value)
            if cutoff_index == 0:
                cutoff_index = max_memory_steps

            memory_kernel_values_cutoff = memory_kernel_values[:cutoff_index]

            pos_x = np.random.uniform(20,460, size = (N_particles, dim))/factor_divide
            vel_x = np.zeros((N_particles, dim))
            v_memory_list = np.zeros((N, N_particles, dim))

            pos_x_list = np.zeros((N, N_particles, dim))
            pos_x_list[0] = pos_x

            vel_x_list = np.zeros((N, N_particles, dim))
            v_memory_list_total = np.zeros((N, N_particles, dim))

            for i in range(1, N):
                if i < cutoff_index:
                    memory_effect_range = memory_kernel_values_cutoff[:i]
                else:
                    memory_effect_range = memory_kernel_values_cutoff

                memory_force = np.sum(v_memory_list[i-len(memory_effect_range):i][::-1] * memory_effect_range[:, None, None] * dt_sim, axis=0)

                noise = self.rng.normal(scale=noise_std, size=(N_particles, dim))

                acc = F_ansatz(pos_x, vel_x) + gamma_m * memory_force + noise

                vel_x += acc * dt_sim
                pos_x += vel_x * dt_sim

                v_memory_list[i] = vel_x

                pos_x_list[i] = pos_x
                vel_x_list[i] = vel_x
                v_memory_list_total[i] = gamma_m * memory_force
            
            # Check if cells escaped
            if np.max(np.abs(pos_x))<1000:
                v_stat_list[repeat] = vel_x_list
                pos_stat_list[repeat] = pos_x_list
                
            # Abort if they did   
            else:
                v_stat_list[repeat] = vel_x_list
                pos_stat_list[repeat] = pos_x_list
                return pos_stat_list, v_stat_list, False
           
        return pos_stat_list, v_stat_list, True
    
    
    def simulate_cells_cell_division(self, F_ansatz, idx, repeats, N, N_particles, dim, factor, tau_inf, dt_sim, noise_std, factor_divide, rate = 0.016):
        
        N_max = 25
        
        v_stat_list = np.zeros((repeats, N, N_max, dim))
        pos_stat_list = np.zeros((repeats, N, N_max, dim))
        
        
        for repeat in range(repeats):
            if idx == 0:
                gamma_m = 0
            else:
                gamma_m = factor

            tau = tau_inf

            max_memory_steps = 10 * int(tau / dt_sim)
            memory_kernel_values = np.exp(-1 * np.arange(max_memory_steps) * dt_sim / tau)
            cutoff_value = 0.001
            cutoff_index = np.argmax(memory_kernel_values < cutoff_value)
            if cutoff_index == 0:
                cutoff_index = max_memory_steps
            memory_kernel_values_cutoff = memory_kernel_values[:cutoff_index]

            number_of_particles = np.random.choice(np.array([N_particles-1, N_particles, N_particles+1]))
            pos_x = self.rng.uniform(20,460, size = (number_of_particles, dim))/factor_divide
            vel_x = np.zeros((number_of_particles, dim))

            pos_x_list = np.zeros((N, N_max, dim))
            pos_x_list[0,:number_of_particles] = pos_x
        
            vel_x_list = np.zeros((N, N_max, dim))
            vel_x_list[0,:number_of_particles] = vel_x
            
            v_memory_list = np.zeros((N, N_max, dim))
            v_memory_list_total = np.zeros((N, N_max, dim))
            
            for i in range(1, N):
                if i < cutoff_index:
                    memory_effect_range = memory_kernel_values_cutoff[:i]
                else:
                    memory_effect_range = memory_kernel_values_cutoff

                memory_force = np.sum(v_memory_list[i-len(memory_effect_range):i][::-1] * memory_effect_range[:, None, None] * dt_sim, axis=0)

                noise = self.rng.normal(scale=noise_std, size=(number_of_particles, dim))

                acc = F_ansatz(pos_x, vel_x) + gamma_m * memory_force[:number_of_particles] + noise

                vel_x += acc * dt_sim
                pos_x += vel_x * dt_sim

                v_memory_list[i,:number_of_particles] = vel_x
                pos_x_list[i,:number_of_particles] = pos_x
                vel_x_list[i,:number_of_particles] = vel_x
                v_memory_list_total[i] = factor * memory_force
        
                p = self.rng.random(number_of_particles)
                dividing = np.where(p < rate*dt_sim)[0]
                n_dividing = len(dividing)
                if number_of_particles + n_dividing <= N_max:
        
                    number_of_particles = number_of_particles + n_dividing
                    new_positions = pos_x[dividing] + 20*self.rng.normal(0,1,size = n_dividing).reshape(-1,1)/factor_divide
                    new_velocities = vel_x[dividing]*0
                    
                    pos_x = np.vstack((pos_x, new_positions))
                    vel_x = np.vstack((vel_x, new_velocities))
            
            
            # Check if cells escaped
            if np.max(np.abs(pos_x))<1000:
                v_stat_list[repeat] = vel_x_list
                pos_stat_list[repeat] = pos_x_list
                
            # Abort if they did   
            else:
                v_stat_list[repeat] = vel_x_list
                pos_stat_list[repeat] = pos_x_list
                return pos_stat_list, v_stat_list, False
        
        pos_stat_list[pos_stat_list == 0] = np.nan
        v_stat_list[v_stat_list == 0] = np.nan

        return pos_stat_list, v_stat_list, True
    
