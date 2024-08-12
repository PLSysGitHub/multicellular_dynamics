import numpy as np
import matplotlib.pyplot as plt
from IPython.display import clear_output
from collections import Counter

class Vicsek:
    
    def __init__(self, number_of_particles, length, radius_of_interaction, v0, noise_amplitude): 
        
        self.number_of_particles = number_of_particles
        self.length = length
        print(r'density = '+str(self.number_of_particles/self.length**2)+' m^-2')
        self.radius_of_interaction = radius_of_interaction
        self.v0 = v0
        self.noise_amplitude = noise_amplitude
        
        self.initialize_positions()   
        self.initialize_angles()

        
    def initialize_positions(self):
        '''
        Initialize particles at random positions within a square of length.
        '''
        x = np.random.uniform(0, self.length, size = self.number_of_particles)
        y = np.random.uniform(0, self.length, size = self.number_of_particles)
        self.start_of_life = np.zeros(self.number_of_particles)
        self.positions = np.hstack((x.reshape(-1,1), y.reshape(-1,1)))
        
                
    def initialize_angles(self):
        '''
        Initialize random particle velocities drawn from a normal distribution.
        '''
        self.angles = np.random.uniform(0,2*np.pi,size = self.number_of_particles)
                   
    
    def plot(self, factor = 1.):
        '''
        Create a simple plot to display positions and poarlities of particles
        '''
        fig = plt.figure(figsize=(8,8))
        ax = fig.add_subplot(111)
        
        ax.plot(self.positions[:,0], self.positions[:,1], '.', markersize = 20, color = 'black', alpha = 0.5)
        
        q = ax.quiver(self.positions[:,0], self.positions[:,1], np.cos(self.angles), np.sin(self.angles), self.angles)  
        
        
        for i in range(self.number_of_particles):
            if np.isnan(self.positions[i,0]) == False and np.isnan(self.positions[i,1]) == False:
                circle1 = plt.Circle((self.positions[i,0], self.positions[i,1]), self.radius_of_interaction, color='black', fill = True, alpha = 0.1)
                ax.add_patch(circle1)
        

        ax.plot([0,0,self.length,self.length,0],[0,self.length,self.length,0,0], color = 'red')
        size = self.length
        ax.set_xlim(0,size)
        ax.set_ylim(0,size)
        plt.axis('off')         
    
        plt.show()
        plt.close(fig)   
                                   
        
    def find_distances(self):
        '''
        Compute relative distances and relative velocities between all particles. Distances in a system with periodic boundary conditions are implemented here.
        '''
        
        self.r = np.repeat(np.arange(0,self.number_of_particles), self.number_of_particles)
        self.c = np.array([np.arange(0,self.number_of_particles) for n in range(self.number_of_particles)]).flatten()  
        
        self.Distance_vectors = (self.positions[self.r] - self.positions[self.c]).reshape(self.number_of_particles,self.number_of_particles,2)
        self.Distance_vectors[self.Distance_vectors > 0.5*self.length] -= self.length
        self.Distance_vectors[self.Distance_vectors <= -0.5*self.length] += self.length
        
        self.Distances = np.linalg.norm(self.Distance_vectors, axis = 2)
    
        
    def alignment(self):
        
        angle_matrix = np.repeat(self.angles.reshape(1,-1), axis = 0, repeats = self.number_of_particles)
        angle_matrix[self.Distances>self.radius_of_interaction] = np.nan
        np.fill_diagonal(angle_matrix, np.nan)
        average_angle = np.angle(np.nansum(np.exp(1j*angle_matrix), axis = 1))

        return average_angle
        
        
    def propagate(self, timesteps, timedelta, delta, max_number, propulsion, boundary_condition, reproduce, noise, log = False):
        '''
        Euler-maruyama forward integration of the underdamped Langevin equation
        '''
        self.All_positions = np.zeros((max_number,timesteps,2))
        self.All_polarities = np.zeros((max_number,timesteps,2))
 
        Noise = np.sqrt(2*self.noise_amplitude)*np.random.normal(0,1,size = (self.number_of_particles,timesteps))
        
        for t in range(timesteps):
            
            if log:
                if (t%(timesteps/10.) == 0):
                    print(t/timesteps)
                   
            self.find_distances()
            self.angles_new = self.alignment() + Noise[:,t]
            self.angle = self.angles_new
            self.polarities = np.hstack((np.cos(self.angles).reshape(-1,1), np.sin(self.angles).reshape(-1,1)))
          
            self.positions_new = self.positions + timedelta*self.v0*self.polarities
            self.positions = self.positions_new
            self.positions = self.positions%self.length
                    
            self.All_positions[:,t] = self.positions
            self.All_polarities[:,t] = self.polarities
                                                                    
        return (self.All_positions, self.All_polarities)
    

if __name__ == '__main__':
    
    
    Vicsek = Vicsek(10,10,2,1,0.1)
    Vicsek.plot()
    #Vicsek.find_distances()
    #Vicsek.alignment()
    