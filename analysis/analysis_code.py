import numpy as np
from collections import Counter
from scipy.spatial import Delaunay
from scipy.spatial.qhull import QhullError

def compute_correlation_function(N,Realizations,Timesteps,bins,All_Positions,Vector_field,dr_corr,length):
    
    Correlations = np.zeros((N,Realizations,Timesteps,len(bins)))
    
    for cell_type in range(N):
                
        for cluster in range(Realizations):
                           
            for num in np.arange(0, int(Timesteps), 1):
                
                if num < Timesteps - 1:
        
                    Positions = All_Positions[cell_type,cluster,:,num,:]%length
                    Velocity = Vector_field[cell_type,cluster,:,num,:]
                    
                    index1 = np.where(np.isnan(Positions[:,0]) == False)[0]
                    index2 = np.where(np.isnan(Velocity[:,0]) == False)[0]
                    index = np.intersect1d(index1, index2)

                    Positions = Positions[index]
                    Velocities = Velocity[index]/np.linalg.norm(Velocity[index], axis = 1)[:,None]
                                        
                    if len(Positions)!=0:
        
                        z = np.repeat(np.arange(0,len(Positions)), len(Positions))
                        c = np.array([np.arange(0,len(Positions)) for n in range(len(Positions))]).flatten()
                        Distance_vectors = (Positions[z] - Positions[c])
                        products = np.sum(np.multiply(Velocities[z],Velocities[c]), axis = 1)
                        
                        Distances = np.linalg.norm(Distance_vectors[z!=c], axis = 1)
                        products = products[z!=c]
                                                
                        for m,r in enumerate(bins):
                               
                            binning = np.where(np.abs(Distances - r) < dr_corr/2)[0]
                            all_products_in_r = products[binning]
                            all_products_in_r = all_products_in_r[all_products_in_r != 0]   
                            Correlations[cell_type,cluster,num,m]=np.sum(all_products_in_r)/len(all_products_in_r)
    
    Correlations[Correlations == 0] = np.nan 
    
    return Correlations


def compute_autocorrelation(N,Realizations,Timesteps,Positions,Velocities):
    
    autocorrelation = np.zeros((N,Realizations,Timesteps))
    
    for cell_type in range(N):
                
        for cluster in range(Realizations):
                        
            for tau in np.arange(0, int(Timesteps), 1):
                
                products = []
                
                for num in np.arange(0, int(Timesteps-tau), 1):
                    
                    products.append(np.sum(np.multiply(Velocities[cell_type,cluster,:,num],Velocities[cell_type,cluster,:,num+tau]), axis = 1))
                                
                autocorrelation[cell_type,cluster,tau] = np.nanmean(np.array(products))
                
    autocorrelation[autocorrelation == 0] = np.nan 
    
    return autocorrelation
             

def compute_MSD(N,Realizations,Timesteps,Positions):
    
    MSD = np.zeros((N,Realizations,Timesteps))
    
    for cell_type in range(N):
                
        for cluster in range(Realizations):
                        
            for tau in np.arange(0, int(Timesteps), 1):
                
                distances_to_average = []
                
                for num in np.arange(0, int(Timesteps-tau), 1):
                    
                    distances_to_average.append(np.linalg.norm(Positions[cell_type,cluster,:,num]-Positions[cell_type,cluster,:,num+tau], axis = 1)**2)
                                
                MSD[cell_type,cluster,tau] = np.nanmean(np.array(distances_to_average))
                
    MSD[MSD == 0] = np.nan 
    
    return MSD


def compute_straightness(N,Realizations,max_number,Timesteps,Positions,T):
    
    Straightness = np.zeros((N,Realizations,max_number,Timesteps))
    
    for cell_type in range(N):
                
        #for cluster in range(Realizations):
        for cluster in [0]:
            
            for i in range(max_number):
                
                for t in range(Timesteps-(T+1)):
                    
                    distance = 0
                    final_distance = np.linalg.norm(Positions[cell_type,cluster,i,t-T] - Positions[cell_type,cluster,i,t+T+1])
                    
                    for n,delta in enumerate(np.arange(-T,T+1,1)):
                        
                        distance += np.linalg.norm(Positions[cell_type,cluster,i,t+delta] - Positions[cell_type,cluster,i,t+delta+1])
            
                    Straightness[cell_type,cluster,i,t] = final_distance/distance
                    
    return Straightness
            
            
                    
def structure_factor(N,Realizations,Timesteps,binsq,binstheta,All_Positions,length):
    
    structure_factor = np.zeros((N,Realizations,Timesteps,len(binsq),len(binstheta)))
    
    for cell_type in range(N):
        
        for cluster in range(Realizations):
                           
            for num in np.arange(0, int(Timesteps), 1):
                
                if num < Timesteps - 1:
        
                    Positions = All_Positions[cell_type,cluster,:,num,:]%length
                    
                    index = np.where(np.isnan(Positions[:,0]) == False)[0]
                    Positions = Positions[index]
                    
                    if len(Positions)!=0:
        
                        z = np.repeat(np.arange(0,len(Positions)), len(Positions))
                        c = np.array([np.arange(0,len(Positions)) for n in range(len(Positions))]).flatten()
                        Distance_vectors = (Positions[z] - Positions[c])
                        Distance_vectors_pairs = Distance_vectors[z!=c]
                        n_pairs=len(Distance_vectors_pairs)
                        
                        for n,q in enumerate(binsq):
                            
                            for m,theta in enumerate(binstheta):
                            
                                qvector = q*np.array([np.cos(theta),np.sin(theta)])
                                repeated_qvector = np.repeat(qvector.reshape(1,-1), axis = 0, repeats = n_pairs)
                                products = np.sum(np.multiply(repeated_qvector,Distance_vectors_pairs), axis = 1)
                                structure_factor[cell_type,cluster,num,n,m] = 1+(1/n_pairs)*np.sum(np.exp(-1j*products)) 
                            
    structure_factor[structure_factor == 0] = np.nan 
    
    return structure_factor        
    

def scattering_function(Realizations,Timesteps,binsq,binstheta,All_Positions,length):
    
    structure_factor = np.zeros((2,Realizations,Timesteps,len(binsq),len(binstheta)))
    
    for cell_type in [0,1]:
        
        for cluster in range(Realizations):
            
            Initial_Positions = np.zeros((All_Positions.shape[2],2))
            for i in range(All_Positions.shape[2]):
                Trajectory = All_Positions[cell_type,cluster,i,:,:]
                if len(np.where(np.isnan(Trajectory[:,0])==False)[0]) > 0:
                    Initial_Positions[i] = Trajectory[np.where(np.isnan(Trajectory[:,0])==False)[0][0]]
                            
            for num in np.arange(0, int(Timesteps), 1):
                
                if num < Timesteps - 1:
        
                    Positions = All_Positions[cell_type,cluster,:,num,:]%length
                    
                    index = np.where(np.isnan(Positions[:,0]) == False)[0]
                    Positions = Positions[index]
                    
                    if len(Positions)!=0:
        
                        z = np.repeat(np.arange(0,len(Positions)), len(Positions))
                        c = np.array([np.arange(0,len(Positions)) for n in range(len(Positions))]).flatten()
                        Distance_vectors = (Positions[z] - Initial_Positions[c])
                        Distance_vectors_pairs = Distance_vectors[z!=c]
                        n_pairs=len(Distance_vectors_pairs)
                        
                        for n,q in enumerate(binsq):
                            
                            for m,theta in enumerate(binstheta):
                            
                                qvector = q*np.array([np.cos(theta),np.sin(theta)])
                                repeated_qvector = np.repeat(qvector.reshape(1,-1), axis = 0, repeats = n_pairs)
                                products = np.sum(np.multiply(repeated_qvector,Distance_vectors_pairs), axis = 1)
                                structure_factor[cell_type,cluster,num,n,m] = 1+(1/n_pairs)*np.sum(np.exp(-1j*products)) 
                            
    structure_factor[structure_factor == 0] = np.nan 
    
    return structure_factor/(length**2)     


def neighbor_interchange(Realizations,Timesteps,number_of_particles,All_Positions,length,nearest_neighbor_distance):
        
    all_neighbor_history = []
    
    for cell_type in [0,1]:
        
        cluster_neighbor_history = []
        
        for cluster in range(Realizations):
            
            neighbor_history = [[] for i in range(number_of_particles)]
            
            for num in np.arange(0, int(Timesteps), 1):
                
                Positions = All_Positions[cell_type,cluster,:,num,:]%length
                index = np.where(np.isnan(Positions[:,0]) == False)[0]
                n_of_particles = len(index)
                Positions = Positions[index]
                
                if len(Positions)!=0:
    
                    z = np.repeat(np.arange(0,len(Positions)), len(Positions))
                    c = np.array([np.arange(0,len(Positions)) for n in range(len(Positions))]).flatten()
                    Distance_vectors = (Positions[z] - Positions[c]).reshape(n_of_particles,n_of_particles,2)
                    Distances = np.linalg.norm(Distance_vectors, axis = 2)
                    neighbors_pairs = np.where(Distances < nearest_neighbor_distance)
                                        
                    for i,cell1 in enumerate(neighbors_pairs[0]):
                        cell2 = neighbors_pairs[1][i]
                        if cell2 not in neighbor_history[cell1]:
                            neighbor_history[cell1].append(cell2)
                            
            cluster_neighbor_history.append(neighbor_history)    
            
        all_neighbor_history.append(cluster_neighbor_history)
                        
    return all_neighbor_history


def configurational_fingerprint(Realizations,Timesteps,All_Positions,length):
        
    All_phi_vol = np.zeros((2,Realizations,Timesteps))
    All_phi_shear = np.zeros((2,Realizations,Timesteps))
    
    for cell_type in [0,1]:
                
        for cluster in range(Realizations):
            
            for num in np.arange(0, int(Timesteps), 1):
                
                Positions = All_Positions[cell_type,cluster,:,num,:]%length
                index1 = np.where(np.isnan(Positions[:,0]) == False)[0]
                index2 = np.where(np.isnan(Positions[:,1]) == False)[0]
                index = np.intersect1d(index1, index2)
                n_of_particles = len(index)
                Positions = Positions[index]
                
                if len(Positions)>4:
                    
                    try:
                        tri = Delaunay(Positions)
                    except:
                        print(Positions)
                    
                    all_areas = []
                    for i,simplex in enumerate(tri.simplices):
                        A = 0.5*(Positions[simplex[0],0]*(Positions[simplex[1],1] - Positions[simplex[2],1]) + Positions[simplex[1],0]*(Positions[simplex[2],1] - Positions[simplex[0],1]) + Positions[simplex[2],0]*(Positions[simplex[0],1] - Positions[simplex[1],1]))
                        all_areas.append(A)
                        
                    Area = np.nanmean(np.array(all_areas))*4/np.sqrt(3)
                    Tr = np.array([[1,1/2],[0,np.sqrt(3)/2]])*np.sqrt(Area)
                    
                    Phi_vol = 0
                    Phi_shear = 0
                    n = 0
                    
                    for i,simplex in enumerate(tri.simplices):
                        Tn11 = Positions[simplex[1],0]-Positions[simplex[0],0]
                        Tn12 = Positions[simplex[2],0]-Positions[simplex[0],0]
                        Tn21 = Positions[simplex[1],1]-Positions[simplex[0],1]
                        Tn22 = Positions[simplex[2],1]-Positions[simplex[0],1]
                        Tn = np.array([[Tn11,Tn12],[Tn21,Tn22]])
                        Fn = np.dot(Tn,np.linalg.pinv(Tr))
                        voln = np.linalg.det(Fn)
                        shearn = np.trace(np.dot(Fn.T,Fn))/voln - 2
                        
                        Phi_vol += np.log(voln)**2
                        Phi_shear += np.log(shearn)
                        n += 1
                        
                    All_phi_vol[cell_type,cluster,num] = Phi_vol/n
                    All_phi_shear[cell_type,cluster,num] = Phi_shear/n
                    
    return All_phi_vol,All_phi_shear




