import numpy as np
import matplotlib.pyplot as plt
from IPython.display import clear_output
from collections import Counter

class Cell_sheet:
    
    def __init__(self, number_of_particles, radius_of_cell, length, params, kernels_coh, 
                 kernels_al, factor, noise_amplitude, noise_crossover, offset, noise_slope, v0, gamma, zeta, 
                 alpha, non_linear, hardness, rate, max_neighbors, nearest_neighbor_distance): 
        
        self.number_of_particles = number_of_particles
        self.radius_of_cell = radius_of_cell
        self.length = length
        self.params = params
        self.kernels_coh = kernels_coh
        self.kernels_al = kernels_al
        self.factor = factor
        self.noise_amplitude = noise_amplitude
        self.noise_crossover = noise_crossover
        self.noise_offset = offset
        self.noise_slope = noise_slope
        self.v0 = v0
        self.gamma = gamma
        self.zeta = zeta
        self.alpha = alpha
        self.non_linear = non_linear
        self.hardness = hardness
        self.rate = rate
        self.max_neighbors = max_neighbors
        self.nearest_neighbor_distance = nearest_neighbor_distance*self.radius_of_cell
        
        self.initialize_positions()   
        self.initialize_velocities()

        
    def initialize_positions(self):
        '''
        Initialize particles at random positions within a square of length.
        '''
        x = np.random.uniform(0, self.length, size = self.number_of_particles)
        y = np.random.uniform(0, self.length, size = self.number_of_particles)
        self.start_of_life = np.zeros(self.number_of_particles)
        self.positions = np.hstack((x.reshape(-1,1), y.reshape(-1,1)))
        
    
    def input_initial_positions(self, positions):
        
        self.positions = positions
        self.number_of_particles = len(positions)
        self.start_of_life = np.zeros(len(positions))
        self.velocities = np.random.normal(0,1,size = (self.number_of_particles,2))
        self.velocities = self.v0*self.velocities/np.linalg.norm(self.velocities, axis = 1)[:,None]
        
                
    def initialize_velocities(self):
        '''
        Initialize random particle velocities drawn from a normal distribution.
        '''
        self.velocities = np.random.normal(0,1,size = (self.number_of_particles,2))
        self.velocities = self.v0*self.velocities/np.linalg.norm(self.velocities, axis = 1)[:,None]
                
            
    def stack(self, recorded_list):
        '''
        Helper function to stack arrays of positions/velocities with a changing number of particles
        '''
        length = self.number_of_particles
        Trajectory = np.zeros((len(recorded_list),length,2))
        for t,positions in enumerate(recorded_list):
            missing_length = length - len(positions)
            new_positions = np.vstack((positions,np.full((missing_length,2), np.nan)))
            Trajectory[t,:,:] = new_positions
            
        return Trajectory
    
    
    def plot(self, factor = 1.):
        '''
        Create a simple plot to display positions and velocities of particles
        '''
        fig = plt.figure(figsize=(8,8))
        ax = fig.add_subplot(111)
        
        ax.plot(self.positions[:,0], self.positions[:,1], '.', markersize = 20, color = 'black', alpha = 0.5)
        
        q = ax.quiver(self.positions[:,0], self.positions[:,1], self.velocities[:,0], self.velocities[:,1], color = 'black')  
        
        
        for i in range(self.number_of_particles):
            if np.isnan(self.positions[i,0]) == False and np.isnan(self.positions[i,1]) == False:
                circle1 = plt.Circle((self.positions[i,0], self.positions[i,1]), self.radius_of_cell, color='black', fill = False)
                ax.add_patch(circle1)
        

        ax.plot([0,0,self.length,self.length,0],[0,self.length,self.length,0,0], color = 'red')
        size = self.length
        ax.set_xlim(0,size)
        ax.set_ylim(0,size)
        plt.axis('off')         
    
        plt.show()
        plt.close(fig)   
                    
        
    def cell_division_exp(self,t):
        '''
        Crude implementation of cell division. A random number of cells divide according to a division rate. New cells are only added if the mother cell has less than a
        certain number of nearest neighbors
        '''
                
        vectors = np.random.normal(0,1,size=(self.number_of_particles,2))
        new_position = self.positions + 2*self.radius_of_cell*vectors/np.linalg.norm(vectors, axis = 1)[:,None]
        
        p = np.random.uniform(0,1, size = self.number_of_particles)
        dividing = np.where(p < self.rate)[0]

        n_dividing = len(dividing)
        
        self.positions = np.vstack((self.positions, new_position[dividing]))
        new_velocities = np.random.normal(0,1,size = (n_dividing,2))
        self.velocities = np.vstack((self.velocities, new_velocities))
        self.number_of_particles += n_dividing
        self.start_of_life = np.append(self.start_of_life, t*np.ones(n_dividing))


    def cell_division_density(self,t):
        '''
        Crude implementation of cell division. A random number of cells divide according to a division rate. New cells are only added if the mother cell has less than a
        certain number of nearest neighbors
        '''
                
        vectors = np.random.normal(0,1,size=(self.number_of_particles,2))
        new_position = self.positions + 2*self.radius_of_cell*vectors/np.linalg.norm(vectors, axis = 1)[:,None]
        
        p = np.random.uniform(0,1, size = self.number_of_particles)
        dividing = np.where(p < self.rate)[0]
                    
        neighbors = list(np.where(self.Distances < self.nearest_neighbor_distance)[0])
        nn = np.array(list(dict(sorted(Counter(neighbors).items())).values())) #determine the number of nearest neighbors for each particle        
        free_particles = np.where(nn - 1 <=self.max_neighbors) #ignore the particle itself when determining the number of nearest neighbors

        free_dividing = np.intersect1d(dividing, free_particles) #only free and randomly selected cells divide
        n_dividing = len(free_dividing)
        
        self.positions = np.vstack((self.positions, new_position[free_dividing]))
        new_velocities = np.random.normal(0,1,size = (n_dividing,2))
        self.velocities = np.vstack((self.velocities, new_velocities))
        self.number_of_particles += n_dividing
        self.start_of_life = np.append(self.start_of_life, t*np.ones(n_dividing))

                                
    def cell_division_constant(self,t):
        '''
        Crude implementation of cell division. A random number of cells divide according to a division rate. New cells are only added if the mother cell has less than a
        certain number of nearest neighbors
        '''
                
        vectors = np.random.normal(0,1,size=(self.number_of_particles,2))
        new_position = self.positions + 2*self.radius_of_cell*vectors/np.linalg.norm(vectors, axis = 1)[:,None]
        
        p = np.random.uniform(0,1)
        
        if p < self.rate:
            n_dividing = 1
            dividing = np.random.choice(np.arange(0,self.number_of_particles), n_dividing, replace = False)
            
            self.positions = np.vstack((self.positions, new_position[dividing]))
            new_velocities = np.random.normal(0,1,size = (n_dividing,2))
            self.velocities = np.vstack((self.velocities, new_velocities))
            self.number_of_particles += n_dividing
            self.start_of_life = np.append(self.start_of_life, t*np.ones(n_dividing))
                
        
    def find_distances(self, boundary_condition):
        '''
        Compute relative distances and relative velocities between all particles. Distances in a system with periodic boundary conditions are implemented here.
        '''
        if boundary_condition != 'periodic':
            self.Distance_vectors = (self.positions[self.r] - self.positions[self.c]).reshape(self.number_of_particles,self.number_of_particles,2)
        
        else:
            self.Distance_vectors = (self.positions[self.r] - self.positions[self.c]).reshape(self.number_of_particles,self.number_of_particles,2)%self.length
            self.Distance_vectors[self.Distance_vectors > 0.5*self.length] -= self.length
            self.Distance_vectors[self.Distance_vectors <= -0.5*self.length] += self.length
        
        self.Distances = np.linalg.norm(self.Distance_vectors, axis = 2)
        self.Relative_velocities = (self.velocities[self.r] - self.velocities[self.c]).reshape(self.number_of_particles,self.number_of_particles,2)
        self.Relative_speed = np.linalg.norm(self.Relative_velocities, axis = 2)
           
    
    def Forces(self):
        '''
        Compute all interactions between cells using interaction kernels that are defined outside of this class
        '''
        Fradial = lambda r : sum( self.kernels_coh[i](r) * self.params[0][i]   for i in range(len(self.kernels_coh)) )
        force_function = Fradial(self.Distances)
        Force_contributions = -force_function[:,:,None]*self.Distance_vectors#/np.linalg.norm(self.Distance_vectors, axis = 2)[:,:,None]
        Forces_pair = np.nansum(Force_contributions, axis = 0)

        Falign = lambda r : sum( self.kernels_al[i](r) * self.params[1][i]   for i in range(len(self.kernels_al)) )
        force_function = Falign(self.Distances)
        Force_contributions = -force_function[:,:,None]*self.Relative_velocities
        Forces_align = np.nansum(Force_contributions, axis = 0)
            
        #print(Forces_pair[:20])
        #print(Forces_align[:20])
        
        return Forces_pair + Forces_align
        

    def boundary(self):
        '''
        Simple implementation of a reflective boundary condition
        '''
        index_above = np.where(self.positions[:,1]>self.length)[0]
        index_below = np.where(self.positions[:,1]<0)[0]
        index_positive_polarities = np.where(self.velocities[:,1]>0)[0]
        index_negative_polarities = np.where(self.velocities[:,1]<0)[0]
        index_correct_above = np.intersect1d(index_above,index_positive_polarities)
        index_correct_below = np.intersect1d(index_below,index_negative_polarities)
        
        self.velocities[:,1][index_correct_above] = -self.velocities[:,1][index_correct_above]
        self.velocities[:,1][index_correct_below] = -self.velocities[:,1][index_correct_below]
        
        index_right = np.where(self.positions[:,0]>self.length)[0]
        index_left = np.where(self.positions[:,0]<0)[0]
        index_positive_polarities = np.where(self.velocities[:,0]>0)[0]
        index_negative_polarities = np.where(self.velocities[:,0]<0)[0]
        index_correct_right = np.intersect1d(index_right,index_positive_polarities)
        index_correct_left = np.intersect1d(index_left,index_negative_polarities)
        
        self.velocities[:,0][index_correct_right] = -self.velocities[:,0][index_correct_right]
        self.velocities[:,0][index_correct_left] = -self.velocities[:,0][index_correct_left]
         
            
    def boundary_force(self):
        '''
        Simple implementation of a boundary force
        '''
        Forces = np.zeros((self.number_of_particles, 2))
        
        index_above = np.where(self.positions[:,1]>self.length)[0]
        index_below = np.where(self.positions[:,1]<0)[0]
        index_right = np.where(self.positions[:,0]>self.length)[0]
        index_left = np.where(self.positions[:,0]<0)[0]
        
        Forces[index_above] = -self.hardness*(self.positions[:,1][index_above] - self.length)[:,None]*np.repeat(np.array([0,1]).reshape(1,-1), axis = 0, repeats = len(index_above))
        Forces[index_below] = -self.hardness*(self.positions[:,1][index_below])[:,None]*np.repeat(np.array([0,1]).reshape(1,-1), axis = 0, repeats = len(index_below))
        Forces[index_right] = -self.hardness*(self.positions[:,0][index_right] - self.length)[:,None]*np.repeat(np.array([1,0]).reshape(1,-1), axis = 0, repeats = len(index_right))
        Forces[index_left] = -self.hardness*(self.positions[:,0][index_left])[:,None]*np.repeat(np.array([1,0]).reshape(1,-1), axis = 0, repeats = len(index_left))
        
        return Forces
    
    
    def memory_new(self,timedelta,t):
        
        memory = np.zeros((self.number_of_particles,2))
        
        for s in range(t):
            memory_new = np.exp(-self.zeta*timedelta*((t-1) - self.All_times[:self.number_of_particles,s]))[:,None]*self.All_velocities[:self.number_of_particles,s]*timedelta + memory
            memory = memory_new
        
        return (self.alpha**2)*memory
    
    
    def memory(self,timedelta,t):
        
        memory = np.zeros((self.number_of_particles,2))
        for s,vel in enumerate(self.all_velocities_list):
            memory_new = vel*np.exp(-self.zeta*timedelta*((t-1)-s))*timedelta + memory
            memory = memory_new
        return (self.alpha**2)*memory
    
    
    def Noise(self,noise):
        
        if noise == 'multiplicative_crossover':
            Noise = np.ones((self.number_of_particles,2))*self.noise_amplitude
            index_low = np.where(np.linalg.norm(self.velocities, axis = 1) < self.noise_crossover)
            Noise[index_low] = self.noise_slope*np.linalg.norm(self.velocities[index_low], axis = 1)[:,None] + self.noise_offset
            return Noise
        
        elif noise == 'multiplicative':
            Noise = (self.noise_amplitude)*np.linalg.norm(self.velocities, axis = 1)[:,None] + self.noise_offset
            return Noise
        
        elif noise == 'density':
            Noise = np.ones(self.number_of_particles)*self.noise_amplitude
            neighbors = list(np.where(self.Distances < self.nearest_neighbor_distance)[0])
            nn = np.array(list(dict(sorted(Counter(neighbors).items())).values())) #determine the number of nearest neighbors for each particle           
            index_neighbors = np.where(nn-1 > 0)[0]
            Noise[index_neighbors] = self.noise_amplitude*np.exp(-((nn[index_neighbors]-1)**8)/15000) + 10
            return Noise[:,None]
        
        elif noise == 'constant':
            return self.noise_amplitude
        
    
    def propulsion(self, propulsion,timedelta,t):
        '''
        Implementation of the single cell behavior
        '''
        if propulsion == 'friction':
            return -self.gamma*self.velocities
        
        elif propulsion == 'non_linear_friction_2':
            return -self.gamma*self.velocities - self.non_linear*(np.linalg.norm(self.velocities, axis = 1)[:,None])*self.velocities
        
        elif propulsion == 'non_linear_friction_3':
            return -self.gamma*self.velocities - self.non_linear*(np.linalg.norm(self.velocities, axis = 1)[:,None]**2)*self.velocities
        
        elif propulsion == 'non_linear_friction_2_memory':
            return -self.gamma*self.velocities - self.non_linear*(np.linalg.norm(self.velocities, axis = 1)[:,None])*self.velocities + self.memory_new(timedelta,t)
        
        elif propulsion == 'non_linear_friction_3_memory':
            return -self.gamma*self.velocities - self.non_linear*(np.linalg.norm(self.velocities, axis = 1)[:,None]**2)*self.velocities + self.memory_new(timedelta,t)
        
        elif propulsion == 'friction_memory':
            return -self.gamma*self.velocities + self.memory_new(timedelta,t)
        
        elif propulsion == 'self-propulsion':
            return self.gamma*(self.v0**2 - np.linalg.norm(self.velocities, axis = 1)**2)[:,None]*self.velocities
        
        elif propulsion == 'friction-regularized':
            return -self.gamma*self.velocities - self.v0*np.power(np.linalg.norm(self.velocities, axis = 1),2)[:,None]*self.velocities
               
    
    def propagate(self, timesteps, timedelta, delta, max_number, propulsion, boundary_condition, reproduce, noise, log = False):
        '''
        Euler-maruyama forward integration of the underdamped Langevin equation
        '''
        self.All_positions = np.zeros((max_number,timesteps,2))
        self.All_velocities = np.zeros((max_number,timesteps,2))
        self.All_times = np.zeros((max_number,timesteps))
        
        self.All_positions_oversampled = np.zeros((max_number,delta,2))        
        self.All_velocities_oversampled = np.zeros((max_number,delta,2))
        
        t_oversampled = 0
        
        for t in range(timesteps):
            
            if log:
                if (t%(timesteps/10.) == 0):
                    print(t/timesteps)
                    print('N = '+str(self.number_of_particles))
                    print(np.nanmean(np.linalg.norm(self.velocities, axis = 1)))
                    
            
            self.r = np.repeat(np.arange(0,self.number_of_particles), self.number_of_particles)
            self.c = np.array([np.arange(0,self.number_of_particles) for n in range(self.number_of_particles)]).flatten()                

            if boundary_condition == 'velocity_reflection':
                
                self.find_distances(boundary_condition)
                Noise = self.Noise(noise)*np.sqrt(1/timedelta)*np.random.normal(0,1,size = (self.number_of_particles,2))
                self.velocities_new = self.velocities + (self.propulsion(propulsion,timedelta,t) + self.Forces() + Noise)*timedelta
                self.velocities = self.velocities_new 
                self.boundary()
                
            elif boundary_condition == 'periodic':
                
                self.find_distances(boundary_condition)
                Noise = self.Noise(noise)*np.sqrt(1/timedelta)*np.random.normal(0,1,size = (self.number_of_particles,2))
                self.velocities_new = self.velocities + (self.propulsion(propulsion,timedelta,t) + self.Forces() + Noise)*timedelta
                self.velocities = self.velocities_new 
                
            elif boundary_condition == 'soft_walls':
                
                self.find_distances(boundary_condition)
                Noise = self.Noise(noise)*np.sqrt(1/timedelta)*np.random.normal(0,1,size = (self.number_of_particles,2))
                self.velocities_new = self.velocities + (self.propulsion(propulsion,timedelta,t) + self.Forces() + Noise + self.boundary_force())*timedelta
                self.velocities = self.velocities_new 
                
            elif boundary_condition == 'no':
                
                self.find_distances(boundary_condition)
                Noise = self.Noise(noise)*np.sqrt(1/timedelta)*np.random.normal(0,1,size = (self.number_of_particles,2))
                self.velocities_new = self.velocities + (self.propulsion(propulsion,timedelta,t) + Noise)*timedelta
                self.velocities = self.velocities_new 
            
            if log:
                if (t%(timesteps/10.) == 0):
                    neighbors = list(np.where(self.Distances < self.nearest_neighbor_distance)[0])
                    nn = np.array(list(dict(sorted(Counter(neighbors).items())).values()))
                    print(np.nanmean(nn-1))
                    
                clear_output(wait=True)
                
            self.positions_new = self.positions + timedelta*self.velocities
            self.positions = self.positions_new
                        
            if t < timesteps-1:
                if reproduce:
                    self.cell_division_constant(t)
                    
            self.All_positions[:self.number_of_particles,t] = self.positions
            self.All_velocities[:self.number_of_particles,t] = self.velocities
                        
            if (t%(timesteps/delta)) == 0:
                #print(self.positions)
                self.All_positions_oversampled[:self.number_of_particles,t_oversampled] = self.positions
                self.All_velocities_oversampled[:self.number_of_particles,t_oversampled] = self.velocities
                t_oversampled += 1
                        
            self.All_times[:self.number_of_particles,t] = t - self.start_of_life
                    
        return (self.All_positions_oversampled, self.All_velocities_oversampled)
    
