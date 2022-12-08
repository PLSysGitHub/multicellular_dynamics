import numpy as np
import matplotlib.pyplot as plt
from IPython.display import clear_output
from collections import Counter

class Cell_sheet:
    
    def __init__(self, number_of_particles, radius_of_cell, length, params, kernels, factor, noise_amplitude, v0, gamma, hardness, rate): 
        
        self.number_of_particles = number_of_particles
        self.radius_of_cell = radius_of_cell
        self.length = length
        self.params = params
        self.kernels = kernels
        self.factor = factor
        self.noise_amplitude = noise_amplitude
        self.v0 = v0
        self.gamma = gamma
        self.hardness = hardness
        self.rate = rate
        
        self.initialize_positions()   
        self.initialize_velocities()
        
        
    def initialize_positions(self):
        '''
        Initialize particles at random positions within a square of length.
        '''
        x = np.random.uniform(0, self.length, size = self.number_of_particles)
        y = np.random.uniform(0, self.length, size = self.number_of_particles)
        self.positions = np.hstack((x.reshape(-1,1), y.reshape(-1,1)))

        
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
    
    
    def plot(self, elev = 0, azimuth = 0, factor = 1.):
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
                           
                    
    def cell_division_v1(self):
        '''
        Crude implementation of cell division. A random number of cells divide according to a division rate. New cells are added only if the dividing cell has one nearest
        neighbor. 
        '''
        p = np.random.uniform(0,1, size = self.number_of_particles)
        dividing = np.where(p < self.rate)[0]
        n_divisions = len(dividing)
        #new_positions = np.hstack((np.random.uniform(0,self.length, size = (n_divisions,1)), np.random.uniform(0,self.length, size = (n_divisions,1))))
        random_vectors = np.random.normal(0,1,size=(n_divisions,2))
        new_positions = self.positions[dividing] + 2*self.radius_of_cell*random_vectors/np.linalg.norm(random_vectors, axis = 1)[:,None]
        
        for new_position in new_positions:
            all_distances = self.positions-np.repeat(new_position.reshape(1,-1), axis = 0, repeats = self.number_of_particles)
            neighbors = np.where(np.linalg.norm(all_distances, axis = 1) < 4*self.radius_of_cell)[0]
            
            if len(neighbors) <= 2:
        
                self.positions = np.vstack((self.positions, new_position))
                new_velocities = np.random.normal(0,1,size = (1,2))
                self.velocities = np.vstack((self.velocities, new_velocities))
                self.number_of_particles += 1
        
        
    def cell_division_v2(self):
        '''
        Crude implementation of cell division. A random number of cells divide according to a division rate. New cells are added away from all nearest neighbors
        '''
        #max_neighbors = int(np.random.normal(3,3))
        max_neighbors = 3
        nearest_neighbor_distance = 2*self.radius_of_cell
        
        p = np.random.uniform(0,1, size = self.number_of_particles)
        dividing = np.where(p < self.rate)[0]
        
        for dividing_cell in dividing:
            
            neighbors1 = np.where(self.Distances[dividing_cell] > 0)[0]
            neighbors2 = np.where(self.Distances[dividing_cell] < nearest_neighbor_distance)[0]
            neighbors = np.intersect1d(neighbors1,neighbors2)

            if len(neighbors) <= max_neighbors:
                
                if len(neighbors) > 0:
                    vector = np.zeros(2)
                    for neighbor in neighbors:
                        vector += self.Distance_vectors[dividing_cell,neighbor]/max_neighbors
                else:
                    vector = np.random.normal(0,1,size=(2))
                     
                new_position = self.positions[dividing_cell] + 2*self.radius_of_cell*vector/np.linalg.norm(vector)
                self.positions = np.vstack((self.positions, new_position))
                new_velocities = np.random.normal(0,1,size = (1,2))
                self.velocities = np.vstack((self.velocities, new_velocities))
                self.number_of_particles += 1
                
                
    def cell_division_v3(self):
        '''
        Crude implementation of cell division. A random number of cells divide according to a division rate. New cells are only added if the mother cell has less than a
        certain number of nearest 
        '''
        
        max_neighbors = 3
        nearest_neighbor_distance = 2*self.radius_of_cell
        
        vectors = np.random.normal(0,1,size=(self.number_of_particles,2))
        new_position = self.positions + 2*self.radius_of_cell*vectors/np.linalg.norm(vectors, axis = 1)[:,None]
        
        p = np.random.uniform(0,1, size = self.number_of_particles)
        dividing = np.where(p < self.rate)[0]
                    
        neighbors = list(np.where(self.Distances < nearest_neighbor_distance)[0])
        nn = np.array(list(dict(sorted(Counter(neighbors).items())).values())) #determine the number of nearest neighbors for each particle        
        free_particles = np.where(nn - 1 <=max_neighbors) #ignore the particle itself when determining the number of nearest neighbors

        free_dividing = np.intersect1d(dividing, free_particles) #only free and randomly selected cells divide
        n_dividing = len(free_dividing)
        
        self.positions = np.vstack((self.positions, new_position[free_dividing]))
        new_velocities = np.random.normal(0,1,size = (n_dividing,2))
        self.velocities = np.vstack((self.velocities, new_velocities))
        self.number_of_particles += n_dividing
        
                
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
        Fradial = lambda r : sum( self.kernels[i](r) * self.params[0][i]   for i in range(len(self.kernels)) )
        force_function = Fradial(self.Distances)
        Force_contributions = -force_function[:,:,None]*self.Distance_vectors
        Forces_pair = np.nansum(Force_contributions, axis = 0)

        Falign = lambda r : sum( self.kernels[i](r) * self.params[1][i]   for i in range(len(self.kernels)) )
        force_function = Falign(self.Distances)
        Force_contributions = -force_function[:,:,None]*self.Relative_velocities
        Forces_align = np.nansum(Force_contributions, axis = 0)
            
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
    
    
    def propulsion(self, propulsion):
        '''
        Implementation of the single cell behavior
        '''
        if propulsion == 'friction':
            return -self.gamma*self.velocities
        
        elif propulsion == 'self-propulsion':
            return self.gamma*(self.v0**2 - np.linalg.norm(self.velocities, axis = 1)**2)[:,None]*self.velocities
        
        elif propulsion == 'friction-regularized':
            return -self.gamma*self.velocities - self.v0*np.power(np.linalg.norm(self.velocities, axis = 1),2)[:,None]*self.velocities
        
    
    def propagate(self, timesteps, timedelta, delta, propulsion, boundary_condition, reproduce, log = False):
        '''
        Euler-maruyama forward integration of the underdamped Langevin equation
        '''
        self.Trajectory_list = []
        self.Velocity_list = []

        for t in range(timesteps):
            
            if log:
                if (t%(timesteps/10.) == 0):
                    print(t/timesteps)
                    print('N = '+str(self.number_of_particles))
                clear_output(wait=True)
            
            self.r = np.repeat(np.arange(0,self.number_of_particles), self.number_of_particles)
            self.c = np.array([np.arange(0,self.number_of_particles) for n in range(self.number_of_particles)]).flatten()                

            if boundary_condition == 'velocity_reflection':
                
                self.find_distances(boundary_condition)
                Noise = np.sqrt(self.noise_amplitude/timedelta)*np.random.normal(0,1,size = (self.number_of_particles,2))
                self.velocities_new = self.velocities + (self.propulsion(propulsion) + self.Forces() + Noise)*timedelta
                self.velocities = self.velocities_new 
                self.boundary()
                
            elif boundary_condition == 'periodic':
                
                self.find_distances(boundary_condition)
                Noise = np.sqrt(self.noise_amplitude/timedelta)*np.random.normal(0,1,size = (self.number_of_particles,2))
                self.velocities_new = self.velocities + (self.propulsion(propulsion) + self.Forces() + Noise)*timedelta
                self.velocities = self.velocities_new 
                
            elif boundary_condition == 'soft_walls':
                
                self.find_distances(boundary_condition)
                Noise = np.sqrt(self.noise_amplitude/timedelta)*np.random.normal(0,1,size = (self.number_of_particles,2))
                self.velocities_new = self.velocities + (self.propulsion(propulsion) + self.Forces() + Noise + self.boundary_force())*timedelta
                self.velocities = self.velocities_new 
                
                
            if (t%(timesteps/delta)) == 0:
                self.Trajectory_list.append(self.positions)
                self.Velocity_list.append(self.velocities)

            self.positions_new = self.positions + timedelta*self.velocities
            self.positions = self.positions_new
            
            if t < timesteps-1:
                if reproduce:
                    self.cell_division_v3()
        
        self.Trajectory = self.stack(self.Trajectory_list)    
        self.Velocity = self.stack(self.Velocity_list)   
        
        
        return (self.Trajectory, self.Velocity)