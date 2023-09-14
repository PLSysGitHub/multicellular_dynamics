import numpy as np
import matplotlib.pyplot as plt
from IPython.display import clear_output
from collections import Counter

class Cell_sheet:
    
    def __init__(self, number_of_particles, radius_of_protrusion, radius_of_nucleus, length, hardness, noise_amplitude, noise_amplitude_n, eta_p, k_p, eta_n, k_n, alpha, beta, epsilon_NR, epsilon_PA, rate):
        
        self.number_of_particles = number_of_particles
        self.radius_of_protrusion = radius_of_protrusion
        self.radius_of_nucleus = radius_of_nucleus
        
        self.length = length
        self.hardness = hardness

        self.noise_amplitude = noise_amplitude
        self.noise_amplitude_n = noise_amplitude_n
        self.eta_p = eta_p
        self.k_p = k_p
        self.eta_n = eta_n
        self.k_n = k_n
        self.alpha = alpha
        self.beta = beta
        self.epsilon_PA = epsilon_PA
        self.epsilon_NR = epsilon_NR
        self.rate = rate
        
        self.initialize_cells()   
        self.initialize_polarities()

        
    def initialize_cells(self):
        '''
        Initialize particles at random positions within a square of length.
        '''
        x = np.random.uniform(0, self.length, size = self.number_of_particles)
        y = np.random.uniform(0, self.length, size = self.number_of_particles)
        self.nucleus_positions = np.hstack((x.reshape(-1,1), y.reshape(-1,1)))
        
        random_vectors = np.random.normal(0, 1, size = (self.number_of_particles,2))
        self.protrusion_positions = self.nucleus_positions + 1*self.radius_of_nucleus*random_vectors
               
        
    def input_initial_positions(self, positions):
        
        self.nucleus_positions = positions
        self.number_of_particles = len(positions)
        random_vectors = np.random.normal(0, 1, size = (self.number_of_particles,2))
        self.protrusion_positions = self.nucleus_positions + 1*self.radius_of_nucleus*random_vectors
        self.polarities = np.random.normal(0,1,size = (self.number_of_particles,2))
                        
    def initialize_polarities(self):
        '''
        Initialize random particle velocities drawn from a normal distribution.
        '''
        self.polarities = np.random.normal(0,1,size = (self.number_of_particles,2))
                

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
        
        ax.plot(self.nucleus_positions[:,0], self.nucleus_positions[:,1], '.', markersize = 20, color = 'black', alpha = 0.7)
        ax.plot(self.protrusion_positions[:,0], self.protrusion_positions[:,1], '.', markersize = 20, color = 'grey', alpha = 0.5)
        ax.plot([self.nucleus_positions[:,0], self.protrusion_positions[:,0]], [self.nucleus_positions[:,1], self.protrusion_positions[:,1]], lw = 3, color = 'grey', alpha = 0.5)
        
        q = ax.quiver(self.protrusion_positions[:,0], self.protrusion_positions[:,1], self.polarities[:,0], self.polarities[:,1], color = 'red')  
        
        
        #for i in range(self.number_of_particles):
        #    if np.isnan(self.nucleus_positions[i,0]) == False and np.isnan(self.nucleus_positions[i,1]) == False:
        #        circle1 = plt.Circle((self.nucleus_positions[i,0], self.nucleus_positions[i,1]), self.radius_of_nucleus, color='black', fill = False)
        #        ax.add_patch(circle1)
        

        ax.plot([0,0,self.length,self.length,0],[0,self.length,self.length,0,0], color = 'black')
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
        new_nucleus_position = self.nucleus_positions + 2*self.radius_of_nucleus*vectors/np.linalg.norm(vectors, axis = 1)[:,None]
        
        random_vectors = np.random.normal(0, 1, size = (self.number_of_particles,2))
        new_protrusion_position = new_nucleus_position + 1*self.radius_of_nucleus*random_vectors
        
        p = np.random.uniform(0,1, size = self.number_of_particles)
        dividing = np.where(p < self.rate)[0]
        n_dividing = len(dividing)
        
        self.nucleus_positions = np.vstack((self.nucleus_positions, new_nucleus_position[dividing]))
        self.protrusion_positions = np.vstack((self.protrusion_positions, new_protrusion_position[dividing]))
        
        new_polarities = np.random.normal(0,1,size = (n_dividing,2))
        self.polarities = np.vstack((self.polarities, new_polarities))
        self.number_of_particles += n_dividing


        
    def find_distances_nucleus(self, boundary_condition):
        '''
        Compute relative distances and relative velocities between all particles. Distances in a system with periodic boundary conditions are implemented here.
        '''
        if boundary_condition != 'periodic':
            self.Distance_vectors_nucleus = (self.nucleus_positions[self.r] - self.nucleus_positions[self.c]).reshape(self.number_of_particles,self.number_of_particles,2)
        
        else:
            self.Distance_vectors_nucleus = (self.nucleus_positions[self.r] - self.nucleus_positions[self.c]).reshape(self.number_of_particles,self.number_of_particles,2)%self.length
            self.Distance_vectors_nucleus[self.Distance_vectors_nucleus > 0.5*self.length] -= self.length
            self.Distance_vectors_nucleus[self.Distance_vectors_nucleus <= -0.5*self.length] += self.length
        
        self.Distances_nucleus = np.linalg.norm(self.Distance_vectors_nucleus, axis = 2)
        
    
    def find_distances_protrusion(self, boundary_condition):
        '''
        Compute relative distances and relative velocities between all particles. Distances in a system with periodic boundary conditions are implemented here.
        '''
        if boundary_condition != 'periodic':
            self.Distance_vectors_protrusion = (self.protrusion_positions[self.r] - self.protrusion_positions[self.c]).reshape(self.number_of_particles,self.number_of_particles,2)
        
        else:
            self.Distance_vectors_protrusion = (self.protrusion_positions[self.r] - self.protrusion_positions[self.c]).reshape(self.number_of_particles,self.number_of_particles,2)%self.length
            self.Distance_vectors_protrusion[self.Distance_vectors_protrusion > 0.5*self.length] -= self.length
            self.Distance_vectors_protrusion[self.Distance_vectors_protrusion <= -0.5*self.length] += self.length
        
        self.Distances_protrusion = np.linalg.norm(self.Distance_vectors_protrusion, axis = 2)
        
        
    def find_relative_polarities(self, boundary_condition):
        '''
        Compute relative distances and relative velocities between all particles. Distances in a system with periodic boundary conditions are implemented here.
        '''

        self.Relative_polarity_directions = (self.polarities[self.r] - self.polarities[self.c]).reshape(self.number_of_particles,self.number_of_particles,2)
        self.Relative_polarity = np.linalg.norm(self.Relative_polarity_directions, axis = 2)

    
    def Forces(self, epsilon, distances, directions, radius):
        '''
        Compute all interactions between cells using interaction kernels that are defined outside of this class
        '''
        
        Force_contributions = epsilon*np.exp(-distances/radius)[:,:,None]*directions
        Forces = np.nansum(Force_contributions, axis = 0)
        
        return Forces
                
            
    def boundary_force(self, positions):
        '''
        Simple implementation of a boundary force
        '''
        Forces = np.zeros((self.number_of_particles, 2))
        
        index_above = np.where(positions[:,1]>self.length)[0]
        index_below = np.where(positions[:,1]<0)[0]
        index_right = np.where(positions[:,0]>self.length)[0]
        index_left = np.where(positions[:,0]<0)[0]
        
        Forces[index_above] = -self.hardness*(positions[:,1][index_above] - self.length)[:,None]*np.repeat(np.array([0,1]).reshape(1,-1), axis = 0, repeats = len(index_above))
        Forces[index_below] = -self.hardness*(positions[:,1][index_below])[:,None]*np.repeat(np.array([0,1]).reshape(1,-1), axis = 0, repeats = len(index_below))
        Forces[index_right] = -self.hardness*(positions[:,0][index_right] - self.length)[:,None]*np.repeat(np.array([1,0]).reshape(1,-1), axis = 0, repeats = len(index_right))
        Forces[index_left] = -self.hardness*(positions[:,0][index_left])[:,None]*np.repeat(np.array([1,0]).reshape(1,-1), axis = 0, repeats = len(index_left))
        
        return Forces


    def boundary(self, positions):
        '''
        Simple implementation of a reflective boundary condition
        '''
        index_above = np.where(positions[:,1]>self.length)[0]
        index_below = np.where(positions[:,1]<0)[0]
        index_positive_polarities = np.where(self.polarities[:,1]>0)[0]
        index_negative_polarities = np.where(self.polarities[:,1]<0)[0]
        index_correct_above = np.intersect1d(index_above,index_positive_polarities)
        index_correct_below = np.intersect1d(index_below,index_negative_polarities)
        
        self.polarities[:,1][index_correct_above] = -self.polarities[:,1][index_correct_above]
        self.polarities[:,1][index_correct_below] = -self.polarities[:,1][index_correct_below]
        
        index_right = np.where(positions[:,0]>self.length)[0]
        index_left = np.where(positions[:,0]<0)[0]
        index_positive_polarities = np.where(self.polarities[:,0]>0)[0]
        index_negative_polarities = np.where(self.polarities[:,0]<0)[0]
        index_correct_right = np.intersect1d(index_right,index_positive_polarities)
        index_correct_left = np.intersect1d(index_left,index_negative_polarities)
        
        self.polarities[:,0][index_correct_right] = -self.polarities[:,0][index_correct_right]
        self.polarities[:,0][index_correct_left] = -self.polarities[:,0][index_correct_left]
        
    
    def propagate(self, timesteps, timedelta, delta, max_number, boundary_condition, reproduce, log, interacting):
        '''
        Euler-maruyama forward integration of the underdamped Langevin equation
        '''
        
        self.All_nucleus_positions = np.zeros((max_number,delta,2))       
        self.All_protrusion_positions = np.zeros((max_number,delta,2))    
        self.All_polarities = np.zeros((max_number,delta,2))
        
        t_oversampled = 0
        
        for t in range(timesteps):
            
            if log:
                if (t%(timesteps/10.) == 0):
                    print(t/timesteps)
                    print('N = '+str(self.number_of_particles))
                    clear_output(wait=True)
                    
            if interacting:
                self.r = np.repeat(np.arange(0,self.number_of_particles), self.number_of_particles)
                self.c = np.array([np.arange(0,self.number_of_particles) for n in range(self.number_of_particles)]).flatten()                
                    
                self.find_distances_nucleus(boundary_condition)
                self.find_distances_protrusion(boundary_condition)
                self.find_relative_polarities(boundary_condition)
            
            Noise = self.noise_amplitude*np.sqrt(1/timedelta)*np.random.normal(0,1,size = (self.number_of_particles,2))
            if interacting:
                self.polarities_new = self.polarities + (self.alpha*self.polarities - self.beta*(np.linalg.norm(self.polarities, axis = 1)[:,None]**2)*self.polarities + Noise + self.Forces(self.epsilon_PA, self.Distances_protrusion, self.Relative_polarity_directions, self.radius_of_protrusion))*timedelta
            else:
                self.polarities_new = self.polarities + (self.alpha*self.polarities - self.beta*(np.linalg.norm(self.polarities, axis = 1)[:,None]**2)*self.polarities + Noise)*timedelta
                
            self.polarities = self.polarities_new 
            self.boundary(self.protrusion_positions)
            
            Noise = self.noise_amplitude_n*np.sqrt(1/timedelta)*np.random.normal(0,1,size = (self.number_of_particles,2))    
            self.protrusion_positions_new = self.protrusion_positions + (timedelta/self.eta_p)*(-self.k_p*(self.protrusion_positions - self.nucleus_positions) + self.boundary_force(self.protrusion_positions) + Noise + self.polarities)
            self.protrusion_positions = self.protrusion_positions_new
            
            if interacting:
                self.nucleus_positions_new = self.nucleus_positions + (timedelta/self.eta_n)*(self.k_n*(self.protrusion_positions - self.nucleus_positions) + self.Forces(self.epsilon_NR, self.Distances_nucleus, self.Distance_vectors_nucleus, self.radius_of_nucleus))
            else:
                self.nucleus_positions_new = self.nucleus_positions + (timedelta/self.eta_n)*(self.k_n*(self.protrusion_positions - self.nucleus_positions))
            self.nucleus_positions = self.nucleus_positions_new
                        
            if t < timesteps-1:
                if reproduce:
                    self.cell_division_exp(t)
                                            
            if (t%(timesteps/delta)) == 0:
                self.All_nucleus_positions[:self.number_of_particles,t_oversampled] = self.nucleus_positions
                self.All_protrusion_positions[:self.number_of_particles,t_oversampled] = self.protrusion_positions
                self.All_polarities[:self.number_of_particles,t_oversampled] = self.polarities
                t_oversampled += 1
                        
        return (self.All_nucleus_positions, self.All_protrusion_positions, self.All_polarities)
    
