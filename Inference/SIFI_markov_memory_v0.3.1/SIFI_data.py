import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import sqrtm
from scipy.linalg import LinAlgError
from tqdm import tqdm
import concurrent.futures
from pathos.multiprocessing import ProcessPool

class StochasticTrajectoryData(object):
    """This class is a formatter and wrapper class for stochastic
    trajectories. It performs basic operations (discrete derivative,
    mid-point "Stratonovich" positions), and provides plotting
    functions for the trajectory and inferred force and diffusion
    fields (2D with matplotlib, 3D with mayavi2).

    """ 
    def __init__(self,X=None,t=None, V_mem = None, V=None,trajectory_type="single",twoparticlemode=False):
        """Two possible types of input:
        
        - "single" (default): A single time-lapse trajectory. X is a
          list of length Nsteps of Nparticles x d numpy arrays, where
          d is the dimensionality of phase space, Nsteps the length of
          the trajectory, and Nparticles the number of particles
          (assumed identical with constant number of particles.). Note
          that dt should be constant along the trajectory.

          If V=dX/dt is provided, it will be used; otherwise it will be
          computed using centered discrete differences.

        - "multiple": concatenate multiple "single" trajectories,
          possibly of different length or number of particles. This is
          useful when multiple short trajectories of the same system
          are available, or for multi-particles tracks with variable
          number of particles (which should be chopped down into small
          bits with constant number of particles). In this case X,t,
          and V are lists of the same length (V optional) of arrays as
          in 'single'. 

        Note that there is a real stuctural difference between the two
        types of data: 'single' has time x particles x dimension numpy
        arrays, while 'multiple' has time-lists of particles x
        dimension numpy arrays. The core inference method is made
        compatible with both, but the plotting routines are designed
        for the 'single' data structure.

        """
        self.trajectory_type = trajectory_type
        if trajectory_type == 'single':
            X = np.stack(X) 
            Nparticles,self.d = X[0].shape
            self.Ntrajectories = 1
            self.t = t[1:-2]
            self.dt = t[2:-1] - t[1:-2]
            self.X = X
            self.X_ito = 1. * X[1:-2]
            self.N_t = [ self.X_ito.shape[0] ]
            self.X_smooth = 1./3  * ( X[:-3] + X[1:-2] + X[2:-1] )
            self.X_strat = 0.5  *  ( X[1:-2] + X[2:-1] )
            self.v_mem = V_mem[1:-2]
            self.dX_plus  = X[3:] - X[2:-1]
            self.dX  = X[2:-1] - X[1:-2]
            self.dX_minus = X[1:-2] - X[:-3] 
            self.array12 = np.sign(self.X)+2 #1: left, 2: right
            self.Nparticles = [ X.shape[0] for X in self.X_ito ]
            self.Ntrajectories = 1
            # Total time-per-particle in the trajectory
            self.tauN = np.einsum('t,t->',self.dt,self.Nparticles)
            
            if V is None:
                alpha = 0.5
                self.v_hat = np.einsum('tim,t->tim',alpha * self.dX - (alpha - 1.) * self.dX_minus, 1. /self.dt)
                self.v_hat_nosym = np.einsum('tim,t->tim', 1. * self.dX_minus, 1. /self.dt)
                
                #self.dX_all = X[1:-1] - X[:-2]
                #self.v_hat_nosym = np.einsum('tim,t->tim', self.dX_all , 1. /self.dt)
            else:
                self.v_hat = V[1:-2]
                
            self.a_hat = np.einsum('tim,t->tim',self.dX - self.dX_minus, 1. /self.dt**2)
            if(twoparticlemode): #only for 2 particle systems!
                self.rij = np.abs(self.X_ito[:,0,0] - self.X_ito[:,1,0]) 
                self.xij = self.X_ito[:,0,0] - self.X_ito[:,1,0]
                self.vij = self.v_hat[:,0,0] - self.v_hat[:,1,0]
                self.vij_nosym = self.v_hat_nosym[:,0,0] - self.v_hat_nosym[:,1,0]
                self.same_opp = np.sign(self.X_ito[:,0,0])*np.sign(self.X_ito[:,1,0]) #same side: 1; opposite side: -1
                

        elif trajectory_type == 'multiple':
            # Concatenate multiple trajectories
            self.Ntrajectories = len(X)
            self.d = 1
            self.t = None    # This argument becomes invalid: no
                             # absolute time (only used for plotting
                             # anyways)
            self.dt,self.N_t,self.X,self.X_ito,self.X_smooth,self.X_strat,self.dX_plus,self.dX,self.dX_minus,\
                self.array12,self.Nparticles,self.v_hat,self.v_mem,self.v_hat_nosym,self.a_hat = [],[],[],[],[],[],[],[],[],[],[],[],[],[],[]
            self.tauN = 0.
            if(twoparticlemode):
                self.rij,self.xij,self.vij,self.vij_nosym,self.same_opp = [],[],[],[],[]
            
            for i in range(self.Ntrajectories):
                data_single = StochasticTrajectoryData(X=X[i],t=t[i], V_mem = V_mem[i], V=( None if V is None else V[i]),trajectory_type="single",twoparticlemode=twoparticlemode)
                self.dt       += list(data_single.dt) 
                self.N_t      += list(data_single.N_t) 
                self.X        += list(data_single.X) 
                self.X_ito    += list(data_single.X_ito) 
                self.X_smooth += list(data_single.X_smooth)
                self.X_strat  += list(data_single.X_strat)
                self.dX_plus  += list(data_single.dX_plus)
                self.dX       += list(data_single.dX)
                self.dX_minus += list(data_single.dX_minus)
                self.array12  += list(data_single.array12)
                self.Nparticles += list(data_single.Nparticles)
                self.v_hat    += list(data_single.v_hat)
                self.v_mem    += list(data_single.v_mem)
                self.v_hat_nosym    += list(data_single.v_hat_nosym)
                self.a_hat    += list(data_single.a_hat)
                self.tauN     += data_single.tauN   

                if(twoparticlemode):
                    self.rij      += list(data_single.rij)
                    self.xij      += list(data_single.xij)
                    self.vij      += list(data_single.vij)
                    self.vij_nosym      += list(data_single.vij_nosym)
                    self.same_opp += list(data_single.same_opp)
            
                if self.d != data_single.d:
                    raise ValueError("Dataset has non-homogeneous dimension:",self.d,data_single.d)
            self.dt = np.array(self.dt)
            #self.t = np.linspace(0,self.tauN-1,self.tauN)*self.dt[0]


    def inner_product_empirical(self,f,g,integration_style='Ito',args=None):
        # Time integration of two functions (with indices) of the
        # position along the trajectory, with averaging over particle
        # indices.

        # Two ways of calling it (can be mixed):
        #  - with an array (t-1) x Nparticles x dim (eg for Xdot)
        
        #  - with a dxN-dimensional callable function f(X) (eg for the
        #    moments); will apply it on all time-points and particles,
        #    with corresponding arguments.
        if integration_style=='Ito':
            X = self.X_ito
            V = self.v_hat
            dt = self.dt
        elif integration_style=='Smooth':
            X = self.X_smooth
            V = self.v_hat
            dt = self.dt
        elif integration_style=='Dnoisy':
            self.dX_plus, self.dX_minus, self.X_strat = np.array(self.dX_plus, dtype = "object"), np.array(self.dX_minus, dtype = "object"), np.array(self.X_strat, dtype = "object")
            X = self.X_strat + 0.25*(np.array(self.dX_plus)-np.array(self.dX_minus))
            V = [  (4 * self.dX[t] + 1 * (self.dX_plus[t]+self.dX_minus[t])) / (6 * self.dt[t]) for t in range(len(self.dX)) ]
            dt = self.dt
            
        else:
            raise KeyError("Wrong integration_style keyword.")

        func = lambda t : np.einsum('im,in->mn', f(X[t],V[t]) if callable(f) else f[t] , g(X[t],V[t]) if callable(g) else g[t] )
        return self.trajectory_integral(func,dt)

    def trajectory_integral(self,func,dt=None):
        # A helper function to perform trajectory integrals with
        # constant memory use. The function takes integers as
        # argument.
        if dt is None:
            dt = self.dt
        result = 0. # Generic initialization - works with any
                    # array-like function.
        for t,ddt in enumerate(dt):
            result += ddt * func(t)
        return result / self.tauN
    

    def trajectory_integral_mp(self, func, dt=None):
        if dt is None:
            dt = self.dt
        result = 0.
        with ProcessPool(nodes=10) as pool:
            results = pool.map(lambda args: dt[args[0]] * func(args[0]), 
                            enumerate(dt))
            result = sum(results)
        return result / self.tauN
    

    def trajectory_integral_mp_chunked(self, func, dt=None, chunk_size=100):
        if dt is None:
            dt = self.dt
        result = 0.
        chunks = [dt[i:i+chunk_size] for i in range(0, len(dt), chunk_size)]
        with ProcessPool() as pool:
            results = pool.map(lambda chunk: sum([chunk[i] * func(i + j*chunk_size) 
                                                for i in range(len(chunk))]), 
                            range(len(chunks)))
            result = sum(results)
        return result / self.tauN



    def result_multithread(func, ddt, t):
        return ddt * func(t)
    
    def plot_phase_space_forces(self,field,N = 10,scale=1.,x_range=1,v_range=1,autoscale=False,color='g',radius=None,positions = None,**kwargs):
        """Plot the force field in the (x,vx) space for a 1D process
        """

        """
        This part does not work for multiple particles due to list structure... same for _map
        x_range = range_factor_x * (self.X_ito[:,0,0].max() - self.X_ito[:,0,0].min())
        x_center = 0.5 * (self.X_ito[:,0,0].max() + self.X_ito[:,0,0].min())

        v_range = range_factor_v * abs(self.v_hat[:,0,0]).max() 
        v_center = 0.
        """
        """
        This part should work
        x_range  = ( self.X_ito.max(axis=(0,1)) - self.X_ito.min(axis=(0,1)) ).max()
        v_range  = np.abs(self.v_hat).max(axis=(0,1))
        """
        
        x_center = 0.
        v_center = 0.
   
        gridX,gridV = [],[]
        Fx,Fv = [],[]
        for x in np.linspace(x_center - 0.5*x_range,x_center + 0.5*x_range,N):
            for v in np.linspace(v_center - 0.5*v_range,v_center + 0.5*v_range,N):
                gridX.append(x)
                gridV.append(v)
                Fx.append(v)
                Fv.append(float(field(np.array([[x]]),np.array([[v]]))))

        plt.quiver(gridX,gridV,scale*np.array(Fx),scale*np.array(Fv),scale = 1.0,units = 'xy',color = color,minlength=0.,**kwargs)
        
    def plot_phase_space_forces_cut(self,field,N = 10,scale=1.,x_range=1,v_range=1,autoscale=False,color='g',radius=None,positions = None,**kwargs):
        """Plot the force field in the (x,vx) space for a 1D process
        """

        """
        This part does not work for multiple particles due to list structure... same for _map
        x_range = range_factor_x * (self.X_ito[:,0,0].max() - self.X_ito[:,0,0].min())
        x_center = 0.5 * (self.X_ito[:,0,0].max() + self.X_ito[:,0,0].min())

        v_range = range_factor_v * abs(self.v_hat[:,0,0]).max() 
        v_center = 0.
        """
        """
        This part should work
        x_range  = ( self.X_ito.max(axis=(0,1)) - self.X_ito.min(axis=(0,1)) ).max()
        v_range  = np.abs(self.v_hat).max(axis=(0,1))
        """
        
        x_center = 0.
        v_center = 0.
   
        gridX,gridV = [],[]
        Fx,Fv = [],[]
        for x in np.linspace(x_center - 0.5*x_range,x_center + 0.5*x_range,N):
            for v in np.linspace(v_center - 0.5*v_range,v_center + 0.5*v_range,N):
                gridX.append(x)
                gridV.append(v)
                Fx.append(v)
                Fv.append(float(field(np.array([[x,0]]),np.array([[v,0]]))[0][0]))

        plt.quiver(gridX,gridV,scale*np.array(Fx),scale*np.array(Fv),scale = 1.0,units = 'xy',color = color,minlength=0.,**kwargs)

    def plot_phase_space_map(self,field,N = 10,x_range=1,v_range=1,color='g',**kwargs):
        """Plot the force field in the (x,vx) space for a 1D process
        """

        """
        This part should work
        x_range  = ( self.X_ito.max(axis=(0,1)) - self.X_ito.min(axis=(0,1)) ).max()
        v_range  = np.abs(self.v_hat).max(axis=(0,1))
        """
        x_center = 0.
        v_center = 0.

        gridX = np.linspace(x_center - 0.5*x_range,x_center + 0.5*x_range,N)
        gridV = np.linspace(v_center - 0.5*v_range,v_center + 0.5*v_range,N)

        Fv = np.array([field(np.array([[x]]),np.array([[v]])) for v in gridV for x in gridX])

        X, Y = np.meshgrid(gridX, gridV)
        Z = np.array(Fv).reshape(N,N)
        
        plt.pcolor(X, Y, Z,**kwargs)


    def unwrap_all(self,q,mode='particle',dim=0):
        """"""
        if(mode=='twoparticle'):
            q1=[]
            q2=[]
        else:
            q_all=[]
            
        count = 0
        for j in range(0,self.Ntrajectories):
            for t in range(0,self.N_t[j]):
                if(mode=='particle'):
                    for k in [0,1]:
                        q_all.append(q[count+t][k][dim])
                elif(mode=='system'):
                    q_all.append(q[count+t])
                elif(mode=='twoparticle'):
                    q1.append(q[count+t][0][dim])
                    q2.append(q[count+t][1][dim])
            count += self.N_t[j]
        if(mode=='twoparticle'):
            q_all=[q1,q2]
        return q_all

    def unwrap_trajectory(self,q,cell_index,mode='twoparticle',dim=0):
        if(mode=='twoparticle'):
            q1=[]
            q2=[]
        else:
            q_sys=[]

        if cell_index > 0:
            t_start = int(np.sum(self.N_t[:cell_index]))
        else:
            t_start = 0
        for t in range(0,self.N_t[cell_index]):
            if(mode=='twoparticle'):
                q1.append(q[t_start+t][0][dim])
                q2.append(q[t_start+t][1][dim])
            elif(mode=='system'):
                q_sys.append(q[t_start+t])
        if(mode=='twoparticle'):
            q_sys=[q1,q2]
        return q_sys
    
    
    def calc_allstays(self):
        allstays_same = []
        allstays_opp = []
        
        for j in range(0,self.Ntrajectories):
            if(self.trajectory_type=="single"):
                array12_j = [1 if x < 0 else 2 for x in self.same_opp[:,0]]
            elif(self.trajectory_type=="multiple"):
                same_opp = self.unwrap_trajectory(self.same_opp,j,mode='system')
                array12_j = [1 if x < 0 else 2 for x in same_opp]
            
            diffcellpos = np.diff(array12_j)
            N_transitions = len(np.where(diffcellpos != 0)[0])
            if N_transitions > 1:
                jumplocations = np.where(diffcellpos != 0)[0]
                startofmeas = jumplocations[0]+1
                endofmeas = jumplocations[-1]+1
                
                array12_j[:startofmeas] = [0] * startofmeas
                array12_j[endofmeas:] = [0] * (self.N_t[j]-endofmeas)
                
                a = 0
                while a < self.N_t[j]-1:
                    b = a
                    while array12_j[b]==array12_j[a] and b<self.N_t[j]-1:
                        b += 1
                        
                    if(array12_j[a] == 1): 
                        allstays_opp.append(b-a)
                    elif(array12_j[a] == 2):
                        allstays_same.append(b-a)
                    a = b
                
        allstays = allstays_opp + allstays_same #concatenating lists
        allstays_resc = np.array(allstays)*self.dt[0]
        allstays_opp_resc = np.array(allstays_opp)*self.dt[0]
        allstays_same_resc = np.array(allstays_same)*self.dt[0]
        
        return allstays_resc,allstays_same_resc,allstays_opp_resc


    def transition_times_fromopp(self,j):
        
        if(self.trajectory_type=="single"):
            array12_j = [1 if x < 0 else 2 for x in self.same_opp[:,0]]
        elif(self.trajectory_type=="multiple"):
            same_opp = self.unwrap_trajectory(self.same_opp,j,mode='system')
            array12_j = [1 if x < 0 else 2 for x in same_opp]
        
        diffcellpos = np.diff(array12_j)
        jumplocations_opp_to_same = np.where(diffcellpos == 1)[0]

        return jumplocations_opp_to_same



    def calc_slide_reverse(self,r_threshold,dT,N_t_max):
        slide=0
        reverse=0
        for j in range(0,self.Ntrajectories):
            if(self.trajectory_type=="single"):
                for t in range(0,self.N_t[j]-1):
                    if(self.rij[t,0]>r_threshold and np.abs(self.rij[t+1,0])<r_threshold):
                        if(t > dT and t < self.N_t[j]-dT):
                            if(np.sign(self.xij[t-dT,0]) == np.sign(self.xij[t+dT,0])):
                                reverse += 1
                            else:
                                slide += 1
            elif(self.trajectory_type=="multiple"):
                dx_j = self.unwrap_trajectory(self.xij,j,mode='system')
                for t in range(0,self.N_t[j]-1):
                    if(np.abs(dx_j[t])>r_threshold and np.abs(dx_j[t+1])<r_threshold):
                        if(t > dT and t < self.N_t[j]-dT):
                            if(np.sign(dx_j[t-dT]) == np.sign(dx_j[t+dT])):
                                reverse += 1
                            else:
                                slide += 1
        total = reverse+slide
        if total>0:
            ratio=(reverse-slide)/total
        else:
            ratio=0
        return ratio
    
    def calc_slide_reverse_v2(self,r_threshold,dT,N_t_max):
        slide=0
        reverse=0
        for j in range(0,self.Ntrajectories):
            if(self.trajectory_type=="multiple"):
                same_opp = self.unwrap_trajectory(self.same_opp,j,mode='system')
                array12_j = [1 if x < 0 else 2 for x in same_opp]
                
                diffcellpos = np.diff(array12_j)
                jumplocations_opp_to_same = np.where(diffcellpos == 1)[0]   
                dx_j = self.unwrap_trajectory(self.xij,j,mode='system')

                N_jumps = len(jumplocations_opp_to_same)
                for it in range(0,N_jumps):
                    t = jumplocations_opp_to_same[it]
                    
                    if(t > 0 and t < self.N_t[j]-dT):
                        if(np.sign(dx_j[t-1]) == np.sign(dx_j[t+dT])):
                            reverse += 1 
                        else:
                            slide += 1
        total = reverse+slide
        if total>0:
            ratio=(reverse-slide)/total
        else:
            ratio=0
        return ratio
    
    def calc_slide_reverse_v3(self,r_threshold,dT,N_t_max):
        slide=0
        reverse=0
        coll_times = []
        for j in range(0,self.Ntrajectories):
            dx_j = self.unwrap_trajectory(self.xij,j,mode='system')
            same_opp = self.unwrap_trajectory(self.same_opp,j,mode='system')
            
            coll_times.append([])
            coll_j = 0
            for t in range(0,self.N_t[j]-1):
                if(np.abs(dx_j[t])>r_threshold and np.abs(dx_j[t+1])<r_threshold and t>dT):
                    if(coll_j==0 or t-coll_times[j][-1]>dT):
                        if(same_opp[t-dT]==-1):
                            if(t > dT and t < self.N_t[j]-dT):
                                if(np.sign(dx_j[t-dT]) == np.sign(dx_j[t+dT])):
                                    reverse += 1
                                    coll_j += 1
                                    coll_times[j].append(t)
                                else:
                                    slide += 1
                                    coll_j += 1
                                    coll_times[j].append(t)
        total = reverse+slide
        if total>0:
            ratio=(reverse-slide)/total
        else:
            ratio=0
        return ratio
  
    def corr_x1x2(self,N_t_max,dim=0):
        
        sum_tot = np.zeros(N_t_max)
        CF12 = np.zeros(N_t_max)
        for j in range(0,self.Ntrajectories):
            if(self.trajectory_type=="multiple"):
                x_j = self.unwrap_trajectory(self.X,j,dim=dim)
            tracklength = self.N_t[j]
            
            CF_j = np.zeros(N_t_max)
            for delta in range(0,tracklength):
                N = tracklength - delta
                sum_CFj = 0
                for k in range(0,2):
                    k_other = 1-k
                    for t in range(0,N):
                        if(self.trajectory_type=="single"):
                            sum_CFj += self.X[t+delta,k,dim]*self.X[t,k_other,dim]
                        elif(self.trajectory_type=="multiple"):
                            sum_CFj += x_j[k][t+delta]*x_j[k_other][t]
                CF_j[delta] = sum_CFj/(2*N) #loop over every system twice
            
            sum_tot += CF_j

        CF12 = sum_tot/self.Ntrajectories
            
        time = np.linspace(0,N_t_max-1,N_t_max)*self.dt[0]
    
        return CF12,time
    
    
    def corr_v1v2(self,N_t_max,mode='same',dim=0):
        sum_tot = np.zeros(N_t_max)
        CF12 = np.zeros(N_t_max)
        for j in range(0,self.Ntrajectories):

            if(self.trajectory_type=="multiple"):
                same_opp = self.unwrap_trajectory(self.same_opp,j,mode='system')
                v_j = self.unwrap_trajectory(self.v_hat,j,dim=dim)
            tracklength = self.N_t[j]
            
            CF_j = np.zeros(N_t_max)
            for delta in range(0,tracklength):
                N = tracklength - delta
                sum_CFj = 0
                for k in range(0,2):
                    k_other = 1-k
                    for t in range(0,N):
                        if(self.trajectory_type=="single"):
                            same_opp_t = self.same_opp[t,0]
                            same_opp_t_delta = self.same_opp[t+delta,0]
                        elif(self.trajectory_type=="multiple"):
                            same_opp_t = same_opp[t]
                            same_opp_t_delta = same_opp[t+delta]
                        if(mode=='same'):
                            criterion = same_opp_t==1 and same_opp_t_delta==1
                        else:
                            criterion = same_opp_t==-1 and same_opp_t_delta==-1
                            
                        if(criterion):
                            if(self.trajectory_type=="single"):
                                sum_CFj += self.v_hat[t+delta,k,dim]*self.v_hat[t,k_other,dim]
                            elif(self.trajectory_type=="multiple"):
                                sum_CFj += v_j[k][t+delta]*v_j[k_other][t]
                            
                    CF_j[delta] = sum_CFj/(2*N)
            
            sum_tot += CF_j
        
        CF12 = sum_tot/self.Ntrajectories    
        time = np.linspace(0,N_t_max-1,N_t_max)*self.dt[0]
        
        return CF12,time



def axisvector(index,dim):
    """d-dimensional vector pointing in direction index."""
    return np.array([ 1. if i == index else 0. for i in range(dim)])
 


def data_multiparticle_parser(time_index,particle_index,X,dt,max_dx = 1e100):
    """A helper class to initialize StochasticTrajectoryData with typical
    particle tracking data. dt is a scalar (constant between time
    increments); time and particle indices are integer arrays, and X
    is an array with the same length as the index arrays. 

    max_dx is an optional argument to filter out NaN's and tracking
    identity errors.

    Note that this is written conservatively and works well only for
    datasets with very few NaN's / particle loss: each one wastes a
    full 4 time steps for all particles (could be improved).

    """

    Npts = len(time_index)
    tn_to_x = {(time_index[i],particle_index[i]) : X[i] for i in range(Npts) }
    # t - > list of n
    tvals = sorted(set(time_index))
    t_to_nlist = { t : []  for t in tvals }
    for ind,n in enumerate(particle_index):
        t_to_nlist[time_index[ind]].append(n)
        
    t_to_tnlist = [ (t,tuple(sorted(t_to_nlist[t]))) for t in tvals ] 
    
    # break into bits with same n set and no jump larger than dx
    datasets = [  ]
    tsets = []
    t_prev,n_prev = t_to_tnlist[0]
    current_set = [ (t_prev,n_prev) ]
    for (t,nlist) in t_to_tnlist[1:]+[(None,None)]:
        if nlist == n_prev and t == t_prev+1 and all(np.linalg.norm(tn_to_x[(t,n)] - tn_to_x[(t_prev,n)]) < max_dx for n in nlist):
            current_set.append((t,nlist))
        else:
            # Break the series
            if len(current_set) >= 4:
                datasets.append( np.array([[ tn_to_x[(t,n)] for n in nlist ] for (t,nlist) in current_set ]) )
                tsets.append( np.array([ t * dt for (t,nlist) in current_set ]) )
            current_set = []
        (t_prev,n_prev) = (t,nlist)
    return StochasticTrajectoryData( X=datasets, t=tsets, V=None, trajectory_type="multiple")
    
    
