import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import sqrtm
import random
from tqdm import tqdm

class UnderdampedLangevinProcess(object):
    """A simple class to simulate underdamped Langevin processes.

    dX/dt = V(t)
    dV/dt = F(X,V) + \sqrt{2 D} xi

    The resulting simulated data is a 3D array:
    - 1st index is time index
    - 2nd is an index for multiple independent copies of the process,
      or, in the case of interacting particles systems, a particle
      index. Note that we haven't implemented multi-particles
      multi-copies simulations: independent copies are considered as
      non-interacting particles. 
    - 3rd is spatial/phase space index

    The optional argument "oversampling" allows to simulate
    intermediate points but only record a fraction of them, in cases
    where the dynamics is sensitive to the integration timestep.

    The optional argument "prerun" allows to simulate an initial
    equilibration phase (number of time steps, using the first time
    interval for dt).

    """
    
    def __init__(self, F, D, tlist, initial_position, initial_velocity = 0., oversampling = 20, prerun = 0):
        self.Nparticles,self.d = initial_position.shape
        self.oversampling = oversampling
        self.prerun = prerun
        self.F = F

        if hasattr(D,'shape'): # Constant diffusion tensor provided as an array
            Dc = 1.*D
            if Dc.shape == (self.d,self.d):
                Dc = np.array([ Dc for i in range(self.Nparticles)])
            elif Dc.shape != (self.Nparticles,self.d,self.d):
                raise ValueError("Diffusion matrix shape is wrong:",Dc.shape," while dim is:",self.d)
            self.__D__ = Dc
            self.D = lambda X,V : self.__D__
            self.__sqrt2D__ = np.array([ sqrtm(2 * self.__D__[i,:,:]) for i in range(self.Nparticles) ])
            self.sqrt2D = lambda X,V : self.__sqrt2D__
            self.divD = lambda X,V : np.zeros((self.Nparticles,self.d))
        else: 
            self.D = D
            if self.d >= 2:
                def sqrt2D(X,V):
                    D = self.D(X,V)
                    return np.array([ sqrtm(2 * D[i,:,:]) for i in range(self.Nparticles) ])
            else:
                def sqrt2D(X,V):
                    return (2*self.D(X,V))**0.5
            self.sqrt2D = sqrt2D

        self.t = tlist

        self.Ntimesteps = len(self.t) 
        self.dt = self.t[1:] - self.t[:-1]
        self.simulate(initial_position,oversampling,prerun,initial_velocity)

        
    def dv(self,x,v,dt):
        """ The velocity increment in time dt."""
        return dt * self.F(x,v)   +  np.einsum('imn,in->im',self.sqrt2D(x,v), np.random.normal(size=(self.Nparticles,self.d)) ) * dt**0.5

    
        
    def simulate(self,initial_position,oversampling,prerun,initial_velocity):
        # pre-equilibration:
        dt = self.dt[0] / oversampling
        x = 1. * initial_position
        x_prev =  x - initial_velocity * dt
        v = (x - x_prev )/dt
        for j in range( prerun*oversampling ):
            v = (x - x_prev )/dt
            dv = self.dv(x,v,dt)
            # Verlet integration
            x_prev,x = x, 2*x - x_prev + dv * dt
            
        # Start recording:
        self.data = np.zeros((self.Ntimesteps,self.Nparticles,self.d))
        self.data_v = np.zeros((self.Ntimesteps,self.Nparticles,self.d))
        for i,delta_t in enumerate(self.dt):
            self.data[i,:,:] = x
            self.data_v[i,:,:] = v 
            dt = delta_t / oversampling
            for j in range( oversampling ):
                v = (x - x_prev )/dt
                dv = self.dv(x,v,dt)
                # Verlet integration
                x_prev,x = x, 2*x - x_prev + dv * dt 


        self.data[-1,:,:] = x


class UnderdampedLangevinProcess_cell_division(object):
    """A simple class to simulate underdamped Langevin processes with cell division

    dX/dt = V(t)
    dV/dt = F(X,V) + \sqrt{2 D} xi

    The resulting simulated data is a 3D array:
    - 1st index is time index
    - 2nd is an index for multiple independent copies of the process,
      or, in the case of interacting particles systems, a particle
      index. Note that we haven't implemented multi-particles
      multi-copies simulations: independent copies are considered as
      non-interacting particles. 
    - 3rd is spatial/phase space index

    The optional argument "oversampling" allows to simulate
    intermediate points but only record a fraction of them, in cases
    where the dynamics is sensitive to the integration timestep.

    The optional argument "prerun" allows to simulate an initial
    equilibration phase (number of time steps, using the first time
    interval for dt).

    """
    
    def __init__(self, F, D, tlist, sim_particles, initial_position, initial_velocity = 0., oversampling = 20, prerun = 0, ):
        self.Nparticles,self.d = initial_position.shape        
        self.oversampling = oversampling
        self.prerun = prerun
        self.F = F
        self.sim_particles = sim_particles
        self.t = tlist
        self.D = np.sqrt(2*np.mean([D[i][i] for i in range(len(D))]))
        self.Ntimesteps = len(self.t) 
        self.dt = self.t[1:] - self.t[:-1]
        self.simulate(initial_position, sim_particles, oversampling,prerun,initial_velocity)

        
    def dv(self,x,v,dt):
        """ The velocity increment in time dt."""
        return dt * self.F(x,v) - 0.0001*v**3 * dt  +  self.D * np.random.normal(size=(self.Nparticles,self.d))  * dt**0.5

    
        
    def simulate(self,initial_position,sim_particles,oversampling,prerun,initial_velocity):
        # pre-equilibration:
        dt = self.dt[0] / oversampling
        x = 1. * initial_position
        x_prev =  x - initial_velocity * dt
        v = (x - x_prev )/dt
        for j in range( prerun*oversampling ):
            v = (x - x_prev )/dt
            dv = self.dv(x,v,dt)

            # Verlet integration
            x_prev,x = x, 2*x - x_prev + dv * dt
            
        # Start recording:
        self.data = [[] for i in range(self.Ntimesteps)]
        self.data_v = [[] for i in range(self.Ntimesteps)]

        for i,delta_t in tqdm(enumerate((self.dt))):
            # Check and add new cells if necessary
            for j in range(sim_particles[i]-self.Nparticles):
                
                # Choose a random cell
                new_cell = random.choice(x)
               

                # Place it at a random distance (between 15 and 20 micron) with 0 velocity
                r = 15+5*np.sqrt(random.random())
                phi = 2*np.pi*random.random()
                new_cell_xy = np.array([new_cell + np.array([r*np.cos(phi), r*np.sin(phi)])])

                x = np.append(x, new_cell_xy, axis = 0)
                x_prev = np.append(x_prev, new_cell_xy, axis = 0)
                v = np.append(v, np.array([[0,0]]), axis = 0)

            #Update the number of particles    
            self.Nparticles = sim_particles[i]

            self.data[i] = x
            self.data_v[i] = v 

            dt = delta_t / oversampling

            for j in range( oversampling ):
                v = (x - x_prev )/dt
                dv = self.dv(x,v,dt)
                # Verlet integration
                x_prev,x = x, 2*x - x_prev + dv * dt 

        self.data[-1] = x
        self.data_tot = [self.data, self.data_v]
        

class UnderdampedLangevinProcess_cell_division_noise(object):
    """A simple class to simulate underdamped Langevin processes with cell division

    dX/dt = V(t)
    dV/dt = F(X,V) + \sqrt{2 D} xi

    The resulting simulated data is a 3D array:
    - 1st index is time index
    - 2nd is an index for multiple independent copies of the process,
      or, in the case of interacting particles systems, a particle
      index. Note that we haven't implemented multi-particles
      multi-copies simulations: independent copies are considered as
      non-interacting particles. 
    - 3rd is spatial/phase space index

    The optional argument "oversampling" allows to simulate
    intermediate points but only record a fraction of them, in cases
    where the dynamics is sensitive to the integration timestep.

    The optional argument "prerun" allows to simulate an initial
    equilibration phase (number of time steps, using the first time
    interval for dt).

    """
    
    def __init__(self, F, D, tlist, sim_particles, initial_position, initial_velocity = 0., oversampling = 20, prerun = 0, ):
        self.Nparticles,self.d = initial_position.shape        
        self.oversampling = oversampling
        self.prerun = prerun
        self.F = F
        self.sim_particles = sim_particles
        self.t = tlist
        if hasattr(D,'shape'): # Constant diffusion tensor provided as an array
            Dc = 1.*D
            if Dc.shape == (self.d,self.d):
                Dc = np.array([ Dc for i in range(self.Nparticles)])
            elif Dc.shape != (self.Nparticles,self.d,self.d):
                raise ValueError("Diffusion matrix shape is wrong:",Dc.shape," while dim is:",self.d)
            self.__D__ = Dc
            self.D = lambda X,V : self.__D__
            self.__sqrt2D__ = np.array([ sqrtm(2 * self.__D__[i,:,:]) for i in range(self.Nparticles) ])
            self.sqrt2D = lambda X,V : self.__sqrt2D__
            self.divD = lambda X,V : np.zeros((self.Nparticles,self.d))
        else: 

            self.D = D
            if self.d >= 2:

                def sqrt2D(X,V):
                    D = np.abs(self.D(X,V))
                    return np.array([ sqrtm(2 * D[i,:,:]) for i in range(self.Nparticles) ])

            else:
                def sqrt2D(X,V):
                    return (2*self.D(X,V))**0.5

            self.sqrt2D = sqrt2D

        self.Ntimesteps = len(self.t) 
        self.dt = self.t[1:] - self.t[:-1]
        self.simulate(initial_position, sim_particles, oversampling,prerun,initial_velocity)

        
    def dv(self,x,v,dt):
        """ The velocity increment in time dt."""

        return np.real(dt * self.F(x,v)   +  np.einsum('imn,in->im',self.sqrt2D(x,v), np.random.normal(size=(self.Nparticles,self.d)) )  * dt**0.5)
    
    
        
    def simulate(self,initial_position,sim_particles,oversampling,prerun,initial_velocity):
        # pre-equilibration:
        dt = self.dt[0] / oversampling
        x = 1. * initial_position
        x_prev =  x - initial_velocity * dt
        v = (x - x_prev )/dt
        for j in range( prerun*oversampling ):
            v = (x - x_prev )/dt
            dv = self.dv(x,v,dt)

            # Verlet integration
            x_prev,x = x, 2*x - x_prev + dv * dt
            
        # Start recording:
        self.data = [[] for i in range(self.Ntimesteps)]
        self.data_v = [[] for i in range(self.Ntimesteps)]

        for i,delta_t in tqdm(enumerate((self.dt))):
            # Check and add new cells if necessary
            for j in range(sim_particles[i]-self.Nparticles):
                
                # Choose a random cell
                new_cell = random.choice(x)
               

                # Place it at a random distance (between 15 and 20 micron) with 0 velocity
                r = 15+5*np.sqrt(random.random())
                phi = 2*np.pi*random.random()
                new_cell_xy = np.array([new_cell + np.array([r*np.cos(phi), r*np.sin(phi)])])

                x = np.append(x, new_cell_xy, axis = 0)
                x_prev = np.append(x_prev, new_cell_xy, axis = 0)
                v = np.append(v, np.array([[0,0]]), axis = 0)

            #Update the number of particles    
            self.Nparticles = sim_particles[i]

            self.data[i] = x
            self.data_v[i] = v 

            dt = delta_t / oversampling

            for j in range( oversampling ):
                v = (x - x_prev )/dt
                dv = self.dv(x,v,dt)
                # Verlet integration
                x_prev,x = x, 2*x - x_prev + dv * dt 

        self.data[-1] = x
        self.data_tot = [self.data, self.data_v]



class UnderdampedLangevinProcess_cell_division_memory(object):
    """A simple class to simulate underdamped Langevin processes with cell division

    dX/dt = V(t)
    dV/dt = F(X,V) + \sqrt{2 D} xi

    The resulting simulated data is a 3D array:
    - 1st index is time index
    - 2nd is an index for multiple independent copies of the process,
      or, in the case of interacting particles systems, a particle
      index. Note that we haven't implemented multi-particles
      multi-copies simulations: independent copies are considered as
      non-interacting particles. 
    - 3rd is spatial/phase space index

    The optional argument "oversampling" allows to simulate
    intermediate points but only record a fraction of them, in cases
    where the dynamics is sensitive to the integration timestep.

    The optional argument "prerun" allows to simulate an initial
    equilibration phase (number of time steps, using the first time
    interval for dt).

    """
    
    def __init__(self, F, D, tlist, sim_particles, initial_position,  memory_strength, memory_decay,initial_velocity=0., oversampling=20, prerun=0):
        self.Nparticles, self.d = initial_position.shape        
        self.oversampling = oversampling
        self.prerun = prerun
        self.F = F
        self.sim_particles = sim_particles
        self.t = tlist
        self.D = np.sqrt(2 * np.mean([D[i][i] for i in range(len(D))]))
        self.Ntimesteps = len(self.t) 
        self.dt = self.t[1:] - self.t[:-1]
        self.simulate(initial_position, sim_particles, oversampling, prerun, initial_velocity, memory_strength, memory_decay)


        
    def dv(self, x, v, dt, memory_strength, memory_decay):
        # Calculate the memory term for all particles
        decay_factors = memory_decay * np.exp(-memory_decay * self.dt[-1])
        print("decay_factors:" , decay_factors)
        memory_term = np.sum(self.memory * decay_factors, axis=2)
        print("memory term:", memory_term)
        # Vectorized memory-influenced velocity increment
        dv_memory = memory_strength * memory_term
        # Vectorized random noise term
        noise_term = self.D * np.random.normal(size=(self.Nparticles, self.d)) * dt**0.5
    
        # Vectorized force term based on the original Langevingevin equation
        force_term = self.F(x, v)
        return dt * (force_term + dv_memory) + noise_term
    
        
    def simulate(self, initial_position, sim_particles, oversampling, prerun, initial_velocity, memory_strength, memory_decay):
        # pre-equilibration:
        dt = self.dt[0] / oversampling
        x = 1. * initial_position
        x_prev =  x - initial_velocity * dt
        v = (x - x_prev )/dt
        # Initialize memory array for storing past velocities
        self.memory = np.zeros((self.Nparticles, self.d, oversampling * len(self.dt)))
    
        for i in tqdm(range(prerun * oversampling * len(self.dt))):
            v = (x - x_prev) / dt
            dv = self.dv(x, v, dt, memory_strength, memory_decay)
            # Update memory for each particle
            self.memory[:, :, 1:] = self.memory[:, :, :-1]
            self.memory[:, :, 0] = v

            # Verlet integration
            x_prev, x = x, 2 * x - x_prev + dv * dt
            
        # Start recording:
        self.data = [[] for i in range(self.Ntimesteps)]
        self.data_v = [[] for i in range(self.Ntimesteps)]

        for i,delta_t in tqdm(enumerate((self.dt))):
            # Check and add new cells if necessary
            for j in range(sim_particles[i]-self.Nparticles):
                
                # Choose a random cell
                new_cell = random.choice(x)
                
                # Place it at a random distance (between 15 and 20 micron) with 0 velocity
                r = 15+5*np.sqrt(random.random())
                phi = 2*np.pi*random.random()
                new_cell_xy = np.array([new_cell + np.array([r*np.cos(phi), r*np.sin(phi)])])

                x = np.append(x, new_cell_xy, axis = 0)
                x_prev = np.append(x_prev, new_cell_xy, axis = 0)
                v = np.append(v, np.array([[0,0]]), axis = 0)
                
                self.memory = np.pad(self.memory, ((0, 1), (0, 0), (0, 0)), mode='constant', constant_values=0)

            #Update the number of particles    
            self.Nparticles = sim_particles[i]
                    
                
            self.data[i] = x
            self.data_v[i] = v 

            dt = delta_t / oversampling

            for j in range( oversampling ): 
                v = (x - x_prev )/dt
                dv = self.dv(x,v,dt, memory_strength, memory_decay)
                # Verlet integration
                x_prev,x = x, 2*x - x_prev + dv * dt 
                self.memory[:, :, oversampling*i+j] = v

        self.data[-1] = x
        self.data_tot = [self.data, self.data_v]
        












































class UnderdampedLangevinProcess_cell_division_memory_v2(object):
    """A simple class to simulate underdamped Langevin processes with cell division

    dX/dt = V(t)
    dV/dt = F(X,V) + \sqrt{2 D} xi

    The resulting simulated data is a 3D array:
    - 1st index is time index
    - 2nd is an index for multiple independent copies of the process,
      or, in the case of interacting particles systems, a particle
      index. Note that we haven't implemented multi-particles
      multi-copies simulations: independent copies are considered as
      non-interacting particles. 
    - 3rd is spatial/phase space index

    The optional argument "oversampling" allows to simulate
    intermediate points but only record a fraction of them, in cases
    where the dynamics is sensitive to the integration timestep.

    The optional argument "prerun" allows to simulate an initial
    equilibration phase (number of time steps, using the first time
    interval for dt).

    """
    
    def __init__(self, F, D, tlist, sim_particles, initial_position, memory_strength, memory_decay, initial_velocity=0., oversampling=20, prerun=0):
        self.Nparticles, self.d = initial_position.shape        
        self.oversampling = oversampling
        self.prerun = prerun
        self.F = F
        self.sim_particles = sim_particles
        self.t = tlist
        self.D = np.sqrt(2 * np.mean([D[i][i] for i in range(len(D))]))
        self.Ntimesteps = len(self.t) 
        self.dt = self.t[1:] - self.t[:-1]
        self.simulate(initial_position, sim_particles, oversampling, prerun, initial_velocity, memory_strength, memory_decay)


        
    def dv(self, x, v, dt, memory_strength, memory_decay):
        # Calculate the memory term for all particless
        memory_term = np.sum(self.memory, axis=2)*dt
        # Vectorized memory-influenced velocity increment
        b = np.linalg.norm(memory_term, axis = 1).reshape(-1, 1)

        dv_memory = memory_strength * memory_term * dt

        # Vectorized random noise term
        noise_term = self.D * np.random.normal(size=(self.Nparticles, self.d)) * dt**0.5
        
        # Vectorized force term based on the original Langevingevin equation
        force_term = self.F(x, v)
        return dt * (force_term + dv_memory) + noise_term
    
        
    def simulate(self, initial_position, sim_particles, oversampling, prerun, initial_velocity, memory_strength, memory_decay):
        # pre-equilibration:
        dt = self.dt[0] / oversampling
        x = 1. * initial_position
        x_prev =  x - initial_velocity * dt
        v = (x - x_prev )/dt
        # Initialize memory array for storing past velocities
        self.memory = np.zeros((self.Nparticles, self.d, oversampling * len(self.dt)))

            
        # Start recording:
        self.data = [[] for i in range(self.Ntimesteps)]
        self.data_v = [[] for i in range(self.Ntimesteps)]
        
        # Initialize decay factors for the memory kernel

        for i,delta_t in tqdm(enumerate((self.dt))):
            # Check and add new cells if necessary
            for j in range(sim_particles[i]-self.Nparticles):
                
                # Choose a random cell
                new_cell = random.choice(x)
                
                # Place it at a random distance (between 15 and 20 micron) with 0 velocity
                r = 15+5*np.sqrt(random.random())
                phi = 2*np.pi*random.random()
                new_cell_xy = np.array([new_cell + np.array([r*np.cos(phi), r*np.sin(phi)])])

                x = np.append(x, new_cell_xy, axis = 0)
                x_prev = np.append(x_prev, new_cell_xy, axis = 0)
                v = np.append(v, np.array([[0,0]]), axis = 0)
                
                self.memory = np.pad(self.memory, ((0, 1), (0, 0), (0, 0)), mode='constant', constant_values=0)

            #Update the number of particles    
            self.Nparticles = sim_particles[i]
                    
                
            self.data[i] = x
            self.data_v[i] = v 

            dt = delta_t / oversampling

            for j in range( oversampling ): 
                v = (x - x_prev )/dt
                dv = self.dv(x,v,dt, memory_strength, memory_decay)
                # Verlet integration
                x_prev,x = x, 2*x - x_prev + dv * dt 
                
                self.memory[:, :, :-1] = self.memory[:, :, 1:] * np.exp(-memory_decay * dt)
                self.memory[:, :, -1] = v
                



        self.data[-1] = x
        self.data_tot = [self.data, self.data_v]
        
