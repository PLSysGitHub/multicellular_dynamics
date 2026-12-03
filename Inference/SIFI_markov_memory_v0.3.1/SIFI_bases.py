    
""" A library of projection bases for Stochastic Inertial Force Inference. """



import numpy as np


def basis_selector(basis,data):
    is_interacting = False
    if basis['type'] == 'polynomial':
        funcs = polynomial_basis(data.d,basis['order'])
    elif basis['type'] == "velocity_polynomial_basis":
        funcs = velocity_polynomial_basis(data.d,basis['order'])
    elif basis['type'] == 'Fourier':
        funcs = Fourier_basis(data.d,basis['width_x'],basis['width_v'],basis['center'],basis['order'])
    elif basis['type'] == 'fourierX_polyV':
        funcs = fourierX_polyV_basis(data.d,basis['center_x'],basis['width_x'],basis['order_x'],basis['order_v'])
    elif basis['type'] == 'lanes':
        funcs = one_dim_lanes(data.d, basis['functions_single'], basis['boundary'])

    else: # Interacting particles basis
        is_interacting = True
        if basis['type'] == 'particles_pair_interaction': 
            funcs = particles_pair_interaction(data.d,basis['kernels'])
        if basis['type'] == 'particles_pair_alignment_interaction': 
            funcs = particles_pair_alignment_interaction(basis['kernels'])
        elif basis['type'] == 'self_propelled_particles': 
            funcs = self_propelled_particles_basis(basis['order'],basis['kernels'])
        elif basis['type'] == 'aligning_self_propelled_particles': 
            funcs = aligning_self_propelled_particles_basis(basis['order'],basis['kernels'])
        elif basis['type'] == 'aligning_flock': 
            funcs = aligning_flock_basis(basis['order'],basis['kernels'],data.d,basis['translation_invariant'])  
        elif basis['type'] == 'twocell_alignment_cohesion': 
            funcs = twocell_alignment_cohesion_basis(basis['functions_single'],basis['kernels_cohesion'],basis['kernels_alignment'],data.d)
        elif basis['type'] == 'twocell_cohesion_boundary':
            funcs = twocell_cohesion_boundary_basis(basis['functions_single'],basis['boundary'], basis['kernels_cohesion'],data.d)
        elif basis['type'] == 'twocell_cohesion_allignment_boundary':
            funcs = twocell_cohesion_allignment_boundary_basis(basis['functions_single'],basis['boundary'], basis['kernels_cohesion'], basis['kernels_alignment'], data.d)
        elif basis['type'] == 'twocell_cohesion_allignment':
            funcs = twocell_cohesion_allignment_basis(basis['functions_single'], basis['kernels_cohesion'], basis['kernels_alignment'], data.d)
        elif basis['type'] == 'twocell_cohesion_allignment2':
            funcs = twocell_cohesion_allignment_basis2(basis['functions_single'], basis['kernels_cohesion'], basis['kernels_alignment'], data.d)
        elif basis['type'] == 'twocell_cohesion_allignment3':
            funcs = twocell_cohesion_allignment_basis3(basis['functions_single'], basis['kernels_cohesion'], basis['kernels_alignment'], data.d)
        elif basis['type'] == "twocell_cohesion_allignment_boundary_basis_cubic_root":
            funcs = twocell_cohesion_allignment_boundary_basis_cubic_root(basis['functions_single'], basis['boundary'], basis['kernels_cohesion'], basis['kernels_alignment'], data.d)
         
        elif basis['type'] == "twocell_general_basis_dx_vi_vj":
            funcs = twocell_general_basis_dx_vi_vj(basis['functions_single'], basis['boundary'], basis['kernels_alignment'], data.d, basis['cutoff'], basis['decay'])
            
        elif basis['type'] == "twocell_general_basis_vi_vj":
            funcs = twocell_general_basis_dx_vi_vj(basis['functions_single'], basis['boundary'], basis['kernels_alignment'], data.d, basis['cutoff'], basis['decay'])
            
        elif basis['type'] == "twocell_general_basis_dx_dv_vj":
            funcs = twocell_general_basis_dx_dv_vj(basis['functions_single'], basis['boundary'], basis['kernels_alignment'], data.d, basis['cutoff'], basis['decay'])

        elif basis['type'] == "twocell_general_basis_dx_dv_vi":
            funcs = twocell_general_basis_dx_dv_vi(basis['functions_single'], basis['boundary'], basis['kernels_alignment'], data.d, basis['cutoff'], basis['decay'])
        
        elif basis['type'] == "twocell_general_basis_dv_vj":
            funcs = twocell_general_basis_dx_dv_vj(basis['functions_single'], basis['boundary'], basis['kernels_alignment'], data.d, basis['cutoff'], basis['decay'])

        elif basis['type'] == "twocell_general_basis_dv_vi":
            funcs = twocell_general_basis_dx_dv_vi(basis['functions_single'], basis['boundary'], basis['kernels_alignment'], data.d, basis['cutoff'], basis['decay'])

        elif basis['type'] == "twocell_general_basis_dx_vj":
            funcs = twocell_general_basis_dx_vj(basis['functions_single'], basis['boundary'], basis['kernels_alignment'], data.d, basis['cutoff'], basis['decay'])
        
        elif basis['type'] == "twocell_general_basis_dx_vi":
            funcs = twocell_general_basis_dx_vi(basis['functions_single'], basis['boundary'], basis['kernels_alignment'], data.d, basis['cutoff'], basis['decay'])
        
        elif basis['type'] == "twocell_general_basis_dx_dv":
            funcs = twocell_general_basis_dx_dv(basis['functions_single'], basis['boundary'], basis['kernels_alignment'], data.d, basis['cutoff'], basis['decay'])
        
        elif basis['type'] == "twocell_general_basis_dv":
            funcs = twocell_general_basis_dx_dv(basis['functions_single'], basis['boundary'], basis['kernels_alignment'], data.d, basis['cutoff'], basis['decay'])
                
        elif basis['type'] == "twocell_general_basis_vi":
            funcs = twocell_general_basis_dx_vi(basis['functions_single'], basis['boundary'], basis['kernels_alignment'], data.d, basis['cutoff'], basis['decay'])
        
        elif basis['type'] == "twocell_general_basis_vj":
            funcs = twocell_general_basis_dx_vj(basis['functions_single'], basis['boundary'], basis['kernels_alignment'], data.d, basis['cutoff'], basis['decay'])
            
        elif basis['type'] == "twocell_general_basis_dx":
            funcs = twocell_general_basis_dx(basis['functions_single'], basis['boundary'], basis['kernels_alignment'], data.d)
            

        elif basis['type'] == "constant_noise_dx":
            funcs = twocell_general_basis_dx_noise(basis['kernels'], data.d)
            
            
            
            
        elif basis['type'] == "mda_killer":
            funcs = twocell_cohesion_allignment_basis_vij_extended_prod(basis['functions_single'], basis['boundary'], basis['kernels_cohesion'], basis['kernels_alignment'], data.d)
        elif basis['type'] == "mda_killer2":
            funcs = twocell_cohesion_allignment_basis_vij_extended_prod2(basis['functions_single'], basis['boundary'], basis['kernels_cohesion'], basis['kernels_alignment'], data.d)
        elif basis['type'] == "mda_killer3":
            funcs = twocell_cohesion_allignment_basis_vij_extended_prod3(basis['functions_single'], basis['boundary'], basis['kernels_cohesion'], basis['kernels_alignment'], data.d)
        elif basis['type'] == "mda_killer_tom":
            funcs = twocell_cohesion_allignment_basis_vij_extended_tom(basis['functions_single'], basis['boundary'], basis['kernels_cohesion'], basis['kernels_alignment'], data.d)
        elif basis['type'] == "twocell_cohesion_allignment_basis_vij_extended":
            funcs = twocell_cohesion_allignment_basis_vij_extended(basis['functions_single'], basis['boundary'], basis['kernels_cohesion'], basis['kernels_alignment'], data.d)
        elif basis['type'] == "twocell_cohesion_allignment_basis_vij_extended_no":
            funcs = twocell_cohesion_allignment_basis_vij_extended_no(basis['functions_single'],  basis['kernels_cohesion'], basis['kernels_alignment'], data.d)
        elif basis['type'] == "twocell_cohesion_allignment_basis_vij_vj_extended":
            funcs = twocell_cohesion_allignment_basis_vij_vj_extended(basis['functions_single'], basis['boundary'], basis['kernels_cohesion'], basis['kernels_alignment'], basis['kernels_viseck'],data.d)
        elif basis["type"] == "twocell_cohesion_allignment_boundary_basis_extended":
            funcs = twocell_cohesion_allignment_boundary_basis_extended(basis['functions_single'], basis['boundary'], basis['kernels_cohesion'], basis['kernels_alignment'], data.d)
        elif basis["type"] == "twocell_cohesion_allignment_boundary_basis_extended_cubic":
            funcs = twocell_cohesion_allignment_boundary_basis_extended_cubic(basis['functions_single'], basis['boundary'], basis['kernels_cohesion'], basis['kernels_alignment'], data.d)
        elif basis['type'] == 'twocell_alignment_cohesion_diffuncs': 
            funcs = twocell_alignment_cohesion_diffuncs_basis(basis['functions_single'],basis['kernels_cohesion'],basis['kernels_alignment'],data.d)
        elif basis['type'] == 'twocell_alignment': 
            funcs = twocell_alignment_basis(basis['functions_single'],basis['kernels_alignment'],data.d)
        elif basis['type'] == 'twocell_cohesion': 
            funcs = twocell_cohesion_basis(basis['functions_single'],basis['kernels_cohesion'],data.d)
        elif basis['type'] == 'twocell_cohesion_periodic': 
            funcs = twocell_cohesion_periodic_basis(basis['functions_single'],basis['kernels_cohesion'],basis['boxsize'],data.d)

        elif basis['type'] == 'twocell_noint': 
            funcs = twocell_noint_basis(basis['functions_single'])
        elif basis['type'] == 'interaction': 
            funcs = interaction_basis(basis['order_single'],basis['order_int'],data.d)
        else:
            raise KeyError("Unknown basis type.") 
    return funcs,is_interacting


def polynomial_basis(dim,order):
    # A simple polynomial basis, X -> X_mu X_nu ... up to polynomial
    # degree 'order'.
    
    # We first generate the coefficients, ie the indices mu,nu.. of
    # the polynomials, in a non-redundant way. We start with the
    # constant polynomial (empty list of coefficients) and iteratively
    # add new indices.
    coeffs = [ np.array([[]],dtype=int) ]
    for n in range(order):
            # Generate the next coefficients:
            new_coeffs = []
            for c in coeffs[-1]:
                # We generate loosely ordered lists of coefficients
                # (c1 >= c2 >= c3 ...)  (avoids redundancies):
                for i in range( (c[-1]+1) if c.shape[0]>0 else 2*dim ):
                    new_coeffs.append(list(c)+[i])
            coeffs.append(np.array(new_coeffs,dtype=int)) 
    # Group all coefficients together
    coeffs = [ c for degree in coeffs for c in degree ]
    def Polynomial(X,V):
        return np.array([[ np.prod(np.array(list(X[i,:])+list(V[i,:]))[c]) for c in coeffs ] for i in range(X.shape[0])])
    return Polynomial

def velocity_polynomial_basis(dim,order):
    # A polynomial in the velocity only.
    coeffs = [ np.array([[]],dtype=int) ]
    for n in range(order):
            # Generate the next coefficients:
            new_coeffs = []
            for c in coeffs[-1]:
                # We generate loosely ordered lists of coefficients
                # (c1 >= c2 >= c3 ...)  (avoids redundancies):
                for i in range( (c[-1]+1) if c.shape[0]>0 else dim ):
                    new_coeffs.append(list(c)+[i])
            coeffs.append(np.array(new_coeffs,dtype=int)) 
    # Group all coefficients together
    coeffs = [ c for degree in coeffs for c in degree ]
    return lambda X,V : np.array([[ np.prod(x[c]) for c in coeffs ] for x in V]) 


# def velocity_polynomial_boundary_basis(dim, order, order_boundary, center):
#     # A polynomial in the velocity only with boundary conditions
#     poly = velocity_polynomial_basis(dim, order)
#     boundary = boundary_basis(dim, order_boundary, center)

#     return lambda X,V : np.array([ v for v in poly(X,V)]+[ x for x in boundary(X,V) ], dtype = object)


def boundary_basis(dim, order_boundary, center):
    # Group all coefficients together
    return lambda X,V : np.array([[((x[c]-center)/center)**order_boundary for c in range(dim) ] for x in X])

def velocity_symmetric_2D_first_order():
    # Group all coefficients together
    return lambda X,V : np.array([[v[0] , v[1]] for v in V])


def velocity_symmetric_1D_gen_order(order):
    if order % 2 == 0 or order < 1:
        raise ValueError("Order must be an odd positive integer")
    
    # Generate the lambda function dynamically
    return lambda X, V: np.array([[v[0]**i for i in range(1, order+1, 2)] for v in V])


def velocity_symmetric_1D_first_order():
    # Group all coefficients together
    return lambda X,V : np.array([[v[0]] for v in V])

def constant_noise_dx():
    # Group all coefficients together
    return lambda X,V : np.array([[1] for v in V])


def velocity_symmetric_1D_first_order_noise():
    # Group all coefficients together
    return lambda X,V : np.array([[1, np.abs(v[0])] for v in V])


def velocity_symmetric_1D_second_order_noise():
    # Group all coefficients together
    return lambda X,V : np.array([[1, np.abs(v[0]), v[0]**2] for v in V])


def velocity_symmetric_1D_zeroth_order():
    # Group all coefficients together
    return lambda X,V : np.array([[v[0]/np.abs(v[0])] for v in V])

def velocity_symmetric_1D_onethird_order():
    # Group all coefficients together
    return lambda X,V : np.array([[np.cbrt(v[0])] for v in V])

def velocity_symmetric_1D_onethird2_order():
    # Group all coefficients together
    return lambda X,V : np.array([[np.cbrt(v[0]), v[0]] for v in V])

def velocity_symmetric_1D_onethird21_order():
    # Group all coefficients together
    return lambda X,V : np.array([[np.cbrt(v[0]), v[0], v[0]**3] for v in V])


def velocity_symmetric_1D_onethird3_order():
    # Group all coefficients together
    return lambda X,V : np.array([[np.sign(v[0]) * np.abs(v[0])**(1/5),np.cbrt(v[0])] for v in V])

def velocity_symmetric_1D_third_order():
    # Group all coefficients together
    return lambda X,V : np.array([[v[0], v[0]**3] for v in V])

def velocity_symmetric_1D_fifth_order():
    # Group all coefficients together
    return lambda X,V : np.array([[v[0], v[0]**3, v[0]**5] for v in V])

def noise_velocity():
    # Group all coefficients together
    return lambda X,V : np.array([[1, np.abs(v[0]) , np.abs(v[1])] for v in V])


def velocity_symmetric_2D_third_order():
    # Group all coefficients together
    return lambda X,V : np.array([[v[0] , v[1] , v[0]*v[0]*v[1] , v[1]*v[1]*v[0] , v[0]*v[0]*v[0] , v[1]*v[1]*v[1]] for v in V])

def velocity_symmetric_2D_fifth_order():
    # Group all coefficients together
    return lambda X,V : np.array([[v[0] , v[1] , v[0]*v[0]*v[1] , v[1]*v[1]*v[0] , v[0]*v[0]*v[0] , v[1]*v[1]*v[1], v[0]*v[0]*v[0]*v[0]*v[1], v[0]*v[1]*v[1]*v[1]*v[1], v[1]*v[1]*v[1]*v[1]*v[1], v[0]*v[0]*v[0]*v[0]*v[0]] for v in V])

def velocity_symmetric_2D_the_one():
    # Group all coefficients together
    return lambda X,V : np.array([[v[0] , v[1], v[0] / np.sqrt((v[0]**2 + v[1]**2 + 0.00000001)), v[1] / np.sqrt((v[0]**2 + v[1]**2 + 0.00000001))] for v in V])

def velocity_symmetric_2D_gaus(kernels_velocity):
    return lambda X, V: np.array([[[f(v[0]) * v[0], f(v[1]) * v[1]] for f in kernels_velocity] for v in V]).reshape(len(V), -1)

def velocity_symmetric_1D_gaus(kernels_velocity):
    return lambda X, V: np.array([[[f(v[0]) * v[0]] for f in kernels_velocity] for v in V]).reshape(len(V), -1)

def polynomial_basis_labels(dim,order):
    # A helper function: get the human-readable labels of the
    # functions in the polynomial basis.
    coeffs = [ np.array([[]],dtype=int) ]
    for n in range(order):
            # Generate the next coefficients:
            new_coeffs = []
            for c in coeffs[-1]:
                # We generate loosely ordered lists of coefficients
                # (c1 >= c2 >= c3 ...)  (avoids redundancies):
                for i in range( (c[-1]+1) if c.shape[0]>0 else 2*dim ):
                    new_coeffs.append(list(c)+[i])
            coeffs.append(np.array(new_coeffs,dtype=int)) 
    # Group all coefficients together
    coeffs = [ c for degree in coeffs for c in degree ]
    coeffs_lowdim = np.array([ [ list(c).count(i) for i in range(2*dim) ] for c in coeffs ])
    labels = []
    counter = 0
    for c in coeffs_lowdim:
        label = "n = " + str(counter) + ", b_n = "
        counter += 1
        for i,n in enumerate(c[:dim]):
            if n > 0:
                label += "x"+str(i)
                if n > 1:
                    label += "^"+str(n)
                label +="."
        for i,n in enumerate(c[dim:]):
            if n > 0:
                label += "v"+str(i)
                if n > 1:
                    label += "^"+str(n)
                label +="."
        if len(label)==0:
            label = "1"
        labels.append(label)
    return labels

def polynomial_basis_labels_latex(dim,order):
    # A helper function: get the human-readable labels of the
    # functions in the polynomial basis.
    coeffs = [ np.array([[]],dtype=int) ]
    for n in range(order):
            # Generate the next coefficients:
            new_coeffs = []
            for c in coeffs[-1]:
                # We generate loosely ordered lists of coefficients
                # (c1 >= c2 >= c3 ...)  (avoids redundancies):
                for i in range( (c[-1]+1) if c.shape[0]>0 else 2*dim ):
                    new_coeffs.append(list(c)+[i])
            coeffs.append(np.array(new_coeffs,dtype=int)) 
    # Group all coefficients together
    coeffs = [ c for degree in coeffs for c in degree ]
    coeffs_lowdim = np.array([ [ list(c).count(i) for i in range(2*dim) ] for c in coeffs ])
    labels = []
    counter = 0
    for c in coeffs_lowdim:
        label = "$"
        counter += 1
        for i,n in enumerate(c[:dim]):
            if n > 0:
                label += "x_"+str(i+1)
                if n > 1:
                    label += "^"+str(n)
                label +=""
        for i,n in enumerate(c[dim:]):
            if n > 0:
                label += "v_"+str(i+1)
                if n > 1:
                    label += "^"+str(n)
                label +=""
        if len(label)==0:
            label = "1"
        label += "$"
        labels.append(label)
    return labels


def Fourier_basis(dim,width_x,width_v,center,order):
    coeffs = [ np.array([[]],dtype=int) ]
    for n in range(order):
            # Generate the next coefficients:
            new_coeffs = []
            for c in coeffs[-1]:
                # We generate loosely ordered lists of coefficients
                # (c1 >= c2 >= c3 ...)  (avoids redundancies):
                for i in range( (c[-1]+1) if c.shape[0]>0 else 2*dim ):
                    new_coeffs.append(list(c)+[i])
            coeffs.append(np.array(new_coeffs,dtype=int))
        
    coeffs = [ c for degree in coeffs[1:] for c in degree ]
    coeffs_lowdim = np.array([ [ list(c).count(i) for i in range(2*dim) ] for c in coeffs ])
    
    def Fourier(X,V):
        Xc = 2 * np.pi* (X - center) / width_x
        Vs = 2 * np.pi* V / width_v
        vals = np.ones((len(Xc),2*len(coeffs_lowdim)+1))
        for j,x in enumerate(Xc):
            xv = np.array(list(x)+list(V[j])) 
            for i,c in enumerate(coeffs_lowdim):
                vals[j,2*i+1] = np.cos( xv.dot(c))
                vals[j,2*i+2] = np.sin( xv.dot(c))
        return vals 
    return Fourier 


def fourierX_polyV_basis(dim,center_x,width_x,order_x,order_v):
    
    def polyV_basis(dim,order):
        coeffs = [ np.array([[]],dtype=int) ]
        for n in range(order):
                # Generate the next coefficients:
                new_coeffs = []
                for c in coeffs[-1]: 
                    # We generate loosely ordered lists of coefficients
                    # (c1 >= c2 >= c3 ...)  (avoids redundancies):
                    for i in range( (c[-1]+1) if c.shape[0]>0 else dim ):
                        new_coeffs.append(list(c)+[i])
                coeffs.append(np.array(new_coeffs,dtype=int)) 
        # Group all coefficients together
        coeffs = [ c for degree in coeffs for c in degree ] 
        return lambda V : np.array([[ np.prod(v[c]) for c in coeffs ] for v in V]) 

    def fourierX_basis(dim,order,center,width):
        coeffs = [ np.array([[]],dtype=int) ]
        for n in range(order):
                # Generate the next coefficients:
                new_coeffs = []
                for c in coeffs[-1]:
                    # We generate loosely ordered lists of coefficients
                    # (c1 >= c2 >= c3 ...)  (avoids redundancies):
                    for i in range( (c[-1]+1) if c.shape[0]>0 else dim ):
                        new_coeffs.append(list(c)+[i])
                coeffs.append(np.array(new_coeffs,dtype=int))
            
        coeffs = [ c for degree in coeffs[1:] for c in degree ]
    
        coeffs_lowdim = np.array([ [ list(c).count(i) for i in range(dim) ] for c in coeffs ])
        def Fourier(X):
            Xc = 2 * np.pi* (X - center) / width
            vals = np.ones((len(Xc),2*len(coeffs_lowdim)+1))
            for j,x in enumerate(Xc):
                for i,c in enumerate(coeffs_lowdim):
                    vals[j,2*i+1] = np.cos( x.dot(c))
                    vals[j,2*i+2] = np.sin( x.dot(c))
            return vals
        return Fourier 
    
    fourierX = fourierX_basis(dim,order_x,center_x,width_x)
    polyV = polyV_basis(dim,order_v)
    
    def fourierX_polyV(X,V):
        fX = fourierX(X)
        pV = polyV(V)
        return np.reshape(np.einsum('ia,ib->iab',fX,pV),(fX.shape[0],fX.shape[1]*pV.shape[1]))
        
    return fourierX_polyV 


### INTERACTING PARTICLES ###
def particles_pair_interaction(dim,kernels):
    # Radially symmetric vector-like pair interactions as a sum of
    # kernels.  Two-particle functions are chosen to be of the form
    # f(R_ij) * (Xj - Xi)/Rij for a given set of functions f
    # (kernels).
    def pair_function_spherical(X):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = np.array([[ Xj - Xi for j,Xj in enumerate(X) ] for i,Xi in enumerate(X) ])
        Rij = np.linalg.norm(Xij,axis=2)
        f_Rij = np.nan_to_num(np.array([ f(Rij)/Rij for f in kernels ]))
        # Combine the kernel index f and the spatial index m into a
        # single function index a:
        return np.einsum('fij,ijm->ifm',f_Rij,Xij).reshape((Nparticles,dim * len(kernels)))
    return pair_function_spherical
    

def self_propelled_particles_basis(order_single,kernels):
    # A basis adapted to 2D self-propelled particles without alignment
    self_propulsion =  lambda X,V : np.array([ np.cos(X[:,2]), np.sin(X[:,2]),-V[:,2] ]).T 
    poly = polynomial_basis(2,order_single)
    pair = particles_pair_interaction(2,kernels)
    return lambda X,V :  np.array([ v for v in poly(X[:,:2],V[:,:2]).T ]+[ V[:,2] ]+[ v for v in self_propulsion(X,V).T ]+[ v for v in pair(X[:,:2]).T ]).T


def particles_pair_alignment_interaction(kernels):
    # Radially symmetric vector-like pair interactions as a sum of
    # kernels.  Two-particle functions are chosen to be of the form
    # f(R_ij) * (Xj - Xi)/Rij for a given set of functions f
    # (kernels).
    def pair_function_alignment(X):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = np.array([[ Xj - Xi for j,Xj in enumerate(X) ] for i,Xi in enumerate(X) ])
        Xij[:,:,2] = np.sin(Xij[:,:,2])
        Rij = np.linalg.norm(Xij[:,:,:2],axis=2)
        f_Rij = np.nan_to_num(np.array([ f(Rij)/Rij for f in kernels ]))
        # Combine the kernel index f and the spatial index m into a
        # single function index a:
        return np.einsum('fij,ijm->ifm',f_Rij,Xij).reshape((Nparticles, 3 * len(kernels)))
    return pair_function_alignment

def aligning_self_propelled_particles_basis(order_single,kernels):
    # A basis adapted to 2D self-propelled particles without alignment
    self_propulsion =  lambda X,V : np.array([ np.cos(X[:,2]), np.sin(X[:,2]),-V[:,2] ]).T 
    poly = polynomial_basis(2,order_single)
    pair_align = particles_pair_alignment_interaction(kernels)
    return lambda X,V :  np.array([ v for v in poly(X[:,:2],V[:,:2]).T ]+[ v for v in self_propulsion(X,V).T ]+[ v for v in pair_align(X).T ] ).T

def aligning_flock_basis(order_single,kernels,dim,translation_invariant):
    # A basis adapted to 2D self-propelled particles without alignment
    if translation_invariant:
        poly = velocity_polynomial_basis(dim,order_single)
    else:
        poly = polynomial_basis(dim,order_single)
    def pair_align(X,V):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = np.array([[ Xj - Xi for j,Xj in enumerate(X) ] for i,Xi in enumerate(X) ])
        Vij = np.array([[ Vj - Vi for j,Vj in enumerate(V) ] for i,Vi in enumerate(V) ])
        Rij = np.linalg.norm(Xij,axis=2)
        f_Rij = np.nan_to_num(np.array([ f(Rij) for f in kernels ]))
        # Combine the kernel index f and the spatial index m into a
        # single function index a:
        fX_i = np.einsum('fij,ijm->fim',f_Rij,Xij)
        fV_i = np.einsum('fij,ijm->fim',f_Rij,Vij)
        return np.einsum('fim->ifm', np.array([ x for x in fX_i]+[ v for v in fV_i])).reshape((Nparticles, (2*dim) * len(kernels)))
    
    return lambda X,V :  np.array([ v for v in poly(X,V).T ]+[ v for v in pair_align(X,V).T ] ).T


################################################
# bases for 2-cell system

def twocell_alignment_cohesion_basis(functions_single,kernels_cohesion,kernels_alignment,dim):
    # A basis adapted to 2D self-propelled particles without alignment

    def pair_align(X,V):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = np.array([[ Xi - Xj for j,Xj in enumerate(X) ] for i,Xi in enumerate(X) ])
        Vij = np.array([[ Vi - Vj for j,Vj in enumerate(V) ] for i,Vi in enumerate(V) ])
        Rij = np.linalg.norm(Xij,axis=2)
        f_Rij_cohesion = np.nan_to_num(np.array([ f(Rij) for f in kernels_cohesion ]))
        f_Rij_alignment = np.nan_to_num(np.array([ f(Rij) for f in kernels_alignment ]))
        # Combine the kernel index f and the spatial index m into a
        # single function index a:
        fX_i = np.einsum('fij,ijm->fim',f_Rij_cohesion,Xij)
        fV_i = np.einsum('fij,ijm->fim',f_Rij_alignment,Vij)
        return np.einsum('fim->ifm', np.array([ x for x in fX_i]+[ v for v in fV_i])).reshape((Nparticles, (2*dim) * len(kernels_cohesion)))
    
    return lambda X,V :  np.array([ v for v in functions_single(X,V).T ]+[ v for v in pair_align(X,V).T ] ).T

def twocell_alignment_cohesion_diffuncs_basis(functions_single,kernels_cohesion,kernels_alignment,dim):
    # A basis adapted to 2D self-propelled particles without alignment

    def pair_align(X,V):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = np.array([[ Xi - Xj for j,Xj in enumerate(X) ] for i,Xi in enumerate(X) ])
        Vij = np.array([[ Vi - Vj for j,Vj in enumerate(V) ] for i,Vi in enumerate(V) ])
        Rij = np.linalg.norm(Xij,axis=2)
        f_Rij_cohesion = np.nan_to_num(np.array([ f(Rij) for f in kernels_cohesion ]))
        f_Rij_alignment = np.nan_to_num(np.array([ f(Rij) for f in kernels_alignment ]))
        # Combine the kernel index f and the spatial index m into a
        # single function index a:
        fX_i = np.einsum('fij,ijm->fim',f_Rij_cohesion,Xij)
        fV_i = np.einsum('fij,ijm->fim',f_Rij_alignment,Vij)
        return np.einsum('fim->ifm', np.array([ x for x in fX_i]+[ v for v in fV_i])).reshape((Nparticles, dim * (len(kernels_cohesion) + len(kernels_alignment))))
    
    return lambda X,V :  np.array([ v for v in functions_single(X,V).T ]+[ v for v in pair_align(X,V).T ] ).T

def twocell_alignment_basis(functions_single,kernels,dim):
    # A basis adapted to 2D self-propelled particles without alignment
    
    def pair_align(X,V):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = np.array([[ Xi - Xj for j,Xj in enumerate(X) ] for i,Xi in enumerate(X) ])
        Vij = np.array([[ Vi - Vj for j,Vj in enumerate(V) ] for i,Vi in enumerate(V) ])
        Rij = np.linalg.norm(Xij,axis=2)
        f_Rij = np.nan_to_num(np.array([ f(Rij) for f in kernels ]))
        # Combine the kernel index f and the spatial index m into a
        # single function index a:
        fV_i = np.einsum('fij,ijm->fim',f_Rij,Vij)
        return np.einsum('fim->ifm', np.array([ v for v in fV_i])).reshape((Nparticles, dim * len(kernels)))
    
    return lambda X,V :  np.array([ v for v in functions_single(X,V).T ]+[ v for v in pair_align(X,V).T ] ).T

def twocell_cohesion_basis(functions_single,kernels,dim):
    # A basis adapted to 2D self-propelled particles without alignment
    
    def pair(X):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = -X + X[:,None]
        Rij = np.linalg.norm(Xij,axis=2)
        f_Rij_cohesion = np.array([ f(Rij) for f in kernels ]) 
        # Combine the kernel index f and the spatial index m into a
        # single function index a:
        fX_i = np.einsum('fij,ijm->fim',f_Rij_cohesion,Xij)
        return np.einsum('fim->ifm', np.array([ x for x in fX_i])).reshape((Nparticles, dim * len(kernels)))
    
    return lambda X,V :  np.array([ v for v in functions_single(X,V).T ]+[ v for v in pair(X).T ] ).T

def twocell_cohesion_allignment_boundary_basis(functions_single, boundary, kernels_cohesion, kernels_alignment, dim):
    # A basis adapted to 2D self-propelled particles with alignment
    
    def pair(X, V):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = -X + X[:,None]
        Vij = -V + V[:,None]
        Rij = np.linalg.norm(Xij,axis=2)
        f_Rij_cohesion = np.array([ f(Rij) for f in kernels_cohesion ]) 
        f_Rij_alignment = np.array([ f(Rij) for f in kernels_alignment ]) 
        fX_i = np.einsum('fij,ijm->fim',f_Rij_cohesion,Xij)
        fV_i = np.einsum('fij,ijm->fim',f_Rij_alignment,Vij)

        return np.einsum('fim->ifm', np.array([ x for x in fX_i]+[ v for v in fV_i])).reshape((Nparticles, dim * (len(kernels_cohesion) + len(kernels_alignment))))
    
    return lambda X,V :  np.array([ v for v in functions_single(X,V).T ]+[ v for v in boundary(X,V).T ]+[ v for v in pair(X, V).T ] ).T

def one_dim_lanes(dim, functions_single, boundary):
    return lambda X,V :  np.array([ v for v in functions_single(X,V).T ]+[ v for v in boundary(X,V).T ]).T

def twocell_cohesion_allignment_basis(functions_single, kernels_cohesion, kernels_alignment, dim):
    # A basis adapted to 2D self-propelled particles with alignment
    
    def pair(X, V):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = -X + X[:,None]
        Vij = -V + V[:,None]
        Rij = np.linalg.norm(Xij,axis=2)
        f_Rij_cohesion = np.array([ f(Rij) for f in kernels_cohesion ]) 
        f_Rij_alignment = np.array([ f(Rij) for f in kernels_alignment ]) 
        fX_i = np.einsum('fij,ijm->fim',f_Rij_cohesion,Xij)
        fV_i = np.einsum('fij,ijm->fim',f_Rij_alignment,Vij)

        return np.einsum('fim->ifm', np.array([ x for x in fX_i]+[ v for v in fV_i])).reshape((Nparticles, dim * (len(kernels_cohesion) + len(kernels_alignment))))
    
    return lambda X,V :  np.array([ v for v in functions_single(X,V).T ]+[ v for v in pair(X, V).T ] ).T


def twocell_cohesion_allignment_basis2(functions_single, kernels_cohesion, kernels_alignment, dim):
    # A basis adapted to 2D self-propelled particles with alignment
    
    def pair(X, V):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = -X + X[:,None]
        Vj = np.array([V for _ in V])
        Rij = np.linalg.norm(Xij,axis=2)
        f_Rij_cohesion = np.array([ f(Rij) for f in kernels_cohesion ]) 
        f_Rij_alignment = np.array([ f(Rij) for f in kernels_alignment ]) 
        fX_i = np.einsum('fij,ijm->fim',f_Rij_cohesion,Xij)
        fV_i = np.einsum('fij,ijm->fim',f_Rij_alignment,Vj)

        return np.einsum('fim->ifm', np.array([ x for x in fX_i]+[ v for v in fV_i])).reshape((Nparticles, dim * (len(kernels_cohesion) + len(kernels_alignment))))
    
    return lambda X,V :  np.array([ v for v in functions_single(X,V).T ]+[ v for v in pair(X, V).T ] ).T

def twocell_general_basis_dx(functions_single,boundary,kernels,dim):
    # A basis adapted to 2D self-propelled particles without alignment

    def interaction(X):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = -X + X[:,None]
        np.einsum('iij->ij',Xij)[...] = 10000

        g_Rij = np.array([ f(Xij) for f in kernels ])
        # Combine the kernel index f and the spatial index m into a
        # single function index a:
        f = np.einsum('fijm->fim',g_Rij)
        return np.einsum('fim->ifm', f).reshape((Nparticles, dim*len(kernels)))
    
    funcs = lambda X,V :  np.array([ v for v in functions_single(X,V).T ]+[ v for v in boundary(X,V).T ]+[ v for v in interaction(X).T ] ).T

    return funcs

def twocell_general_basis_dx_dv(functions_single,boundary,kernels,dim,v0,decay):
    # A basis adapted to 2D self-propelled particles without alignment

    def interaction(X,V):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = -X + X[:,None]
        Vi = V[:, None]
        Vj = np.swapaxes(V[:, None],0,1)
        Vij = -V + V[:,None]
        np.einsum('iij->ij',Xij)[...] = 10000
        np.einsum('iij->ij',Vij)[...] = 10000
        dome = ((-1/(1+np.exp(-(np.abs(Vi)-v0)/decay)))+1)*((-1/(1+np.exp(-(np.abs(Vj)-v0)/decay)))+1)
        #dome = 1
        
        g_Rij_Vij = np.array([ dome*f(Xij, Vij) for f in kernels ])
        # Combine the kernel index f and the spatial index m into a
        # single function index a:
        f = np.einsum('fijm->fim',g_Rij_Vij)
        return np.einsum('fim->ifm', f).reshape((Nparticles, dim*len(kernels)))
    
    funcs = lambda X,V :  np.array([ v for v in functions_single(X,V).T ]+[ v for v in boundary(X,V).T ]+[ v for v in interaction(X,V).T ] ).T

    return funcs

def twocell_general_basis_dx_vi(functions_single,boundary,kernels,dim,v0,decay):
    # A basis adapted to 2D self-propelled particles without alignment

    def interaction(X,V):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = -X + X[:,None]
        Vi = V[:, None]
        Vj = np.swapaxes(V[:, None],0,1)
        np.einsum('iij->ij',Xij)[...] = 10000

        dome = ((-1/(1+np.exp(-(np.abs(Vi)-v0)/decay)))+1)*((-1/(1+np.exp(-(np.abs(Vj)-v0)/decay)))+1)
        
        g_Rij_Vi = np.array([ dome*f(Xij, Vi) for f in kernels ])
        # Combine the kernel index f and the spatial index m into a
        # single function index a:
        f = np.einsum('fijm->fim',g_Rij_Vi)
        return np.einsum('fim->ifm', f).reshape((Nparticles, dim*len(kernels)))
    
    funcs = lambda X,V :  np.array([ v for v in functions_single(X,V).T ]+[ v for v in boundary(X,V).T ]+[ v for v in interaction(X,V).T ] ).T

    return funcs

def twocell_general_basis_dx_vj(functions_single,boundary,kernels,dim,v0,decay):
    # A basis adapted to 2D self-propelled particles without alignment

    def interaction(X,V):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = -X + X[:,None]
        Vi = V[:, None]
        Vj = np.swapaxes(V[:, None],0,1)
        np.einsum('iij->ij',Xij)[...] = 10000

        dome = ((-1/(1+np.exp(-(np.abs(Vi)-v0)/decay)))+1)*((-1/(1+np.exp(-(np.abs(Vj)-v0)/decay)))+1)
        
        g_Rij_Vj = np.array([ dome*f(Xij, Vj) for f in kernels ])
        # Combine the kernel index f and the spatial index m into a
        # single function index a:
        f = np.einsum('fijm->fim',g_Rij_Vj)
        return np.einsum('fim->ifm', f).reshape((Nparticles, dim*len(kernels)))
    
    funcs = lambda X,V :  np.array([ v for v in functions_single(X,V).T ]+[ v for v in boundary(X,V).T ]+[ v for v in interaction(X,V).T ] ).T

    return funcs


def twocell_general_basis_dx_dv_vi(functions_single, boundary, kernels, dim,v0,decay):
    # A basis adapted to 2D self-propelled particles without alignment

    def interaction(X, V):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = -X + X[:, None]
        Vi = V[:, None]  # Expand V to Nparticles x 1 x dim
        Vj = np.swapaxes(V[:, None],0,1)
        Vij = -V + V[:,None]
        np.einsum('iij->ij', Xij)[...] = 10000
        np.einsum('iij->ij',Vij)[...] = 10000
        dome = ((-1/(1+np.exp(-(np.abs(Vi)-v0)/decay)))+1)*((-1/(1+np.exp(-(np.abs(Vj)-v0)/decay)))+1)
        
        # Apply each kernel function to Xij, Vi, and Vj
        g_Rij_Vi_Vj = np.array([dome*f(Xij, Vij, Vi) for f in kernels])

        # Combine the kernel index f and the spatial index m into a single function index a:
        f = np.einsum('fijm->fim', g_Rij_Vi_Vj)
        return np.einsum('fim->ifm', f).reshape((Nparticles, dim * len(kernels)))

    funcs = lambda X, V: np.array(
        [v for v in functions_single(X, V).T] +
        [v for v in boundary(X, V).T] +
        [v for v in interaction(X, V).T]
    ).T

    return funcs


def twocell_general_basis_dx_dv_vj(functions_single, boundary, kernels, dim,v0,decay):
    # A basis adapted to 2D self-propelled particles without alignment

    def interaction(X, V):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = -X + X[:, None]
        Vi = V[:, None]
        Vj = np.swapaxes(V[:, None],0,1)
        Vij = -V + V[:,None]
        np.einsum('iij->ij', Xij)[...] = 10000
        np.einsum('iij->ij',Vij)[...] = 10000
        dome = ((-1/(1+np.exp(-(np.abs(Vi)-v0)/decay)))+1)*((-1/(1+np.exp(-(np.abs(Vj)-v0)/decay)))+1)
        
        # Apply each kernel function to Xij, Vi, and Vj
        g_Rij_Vi_Vj = np.array([dome*f(Xij, Vij, Vj) for f in kernels])

        # Combine the kernel index f and the spatial index m into a single function index a:
        f = np.einsum('fijm->fim', g_Rij_Vi_Vj)
        return np.einsum('fim->ifm', f).reshape((Nparticles, dim * len(kernels)))

    funcs = lambda X, V: np.array(
        [v for v in functions_single(X, V).T] +
        [v for v in boundary(X, V).T] +
        [v for v in interaction(X, V).T]
    ).T

    return funcs


def twocell_general_basis_dx_vi_vj(functions_single, boundary, kernels, dim,v0,decay):
    # A basis adapted to 2D self-propelled particles without alignment

    def interaction(X, V):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = -X + X[:, None]
        Vi = V[:, None]
        Vj = np.swapaxes(V[:, None],0,1)
        Vij = -V + V[:,None]
        np.einsum('iij->ij', Xij)[...] = 10000
        np.einsum('iij->ij',Vij)[...] = 10000
        dome = ((-1/(1+np.exp(-(np.abs(Vi)-v0)/decay)))+1)*((-1/(1+np.exp(-(np.abs(Vj)-v0)/decay)))+1)
        
        # Apply each kernel function to Xij, Vi, and Vj
        g_Rij_Vi_Vj = np.array([dome*f(Xij, Vi, Vj) for f in kernels])

        # Combine the kernel index f and the spatial index m into a single function index a:
        f = np.einsum('fijm->fim', g_Rij_Vi_Vj)
        return np.einsum('fim->ifm', f).reshape((Nparticles, dim * len(kernels)))

    funcs = lambda X, V: np.array(
        [v for v in functions_single(X, V).T] +
        [v for v in boundary(X, V).T] +
        [v for v in interaction(X, V).T]
    ).T

    return funcs



def twocell_general_basis_v3(functions_single, boundary, kernels, dim):
    # A basis adapted to 2D self-propelled particles without alignment

    def pair_align(X, V):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = -X + X[:, None]
        Vi = V[:, None]  # Expand V to Nparticles x 1 x dim
        Vj = V[None, :] 

        np.einsum('iij->ij', Xij)[...] = np.inf

        # Apply each kernel function to Xij, Vi, and Vj
        g_Rij_Vi_Vj = np.array([f(Xij, Vj, Vi) for f in kernels])
        
        # Combine the kernel index f and the spatial index m into a single function index a:
        f = np.einsum('fijm->fim', g_Rij_Vi_Vj)
        return np.einsum('fim->ifm', f).reshape((Nparticles, dim * len(kernels)))

    funcs = lambda X, V: np.array(
        [v for v in functions_single(X, V).T] +
        [v for v in boundary(X, V).T] +
        [v for v in pair_align(X, V).T]
    ).T

    return funcs



def twocell_general_basis_dv_plus(functions_single, boundary, kernels_vij, kernels_plus, dim):
    # A basis adapted to 2D self-propelled particles without alignment

    def pair_align(X, V):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = -X + X[:, None]
        Vij = -V + V[:,None]
        Vi = V[:, None]  # Expand V to Nparticles x 1 x dim

        np.einsum('iij->ij', Xij)[...] = np.inf
        np.einsum('iij->ij', Vij)[...] = np.inf

        # Apply each kernel function to Xij, Vi, and Vj
        g_Rij_Vij = np.array([f(Xij, Vij) for f in kernels_vij])
        g_Rij_V_plus = np.array([f(Xij, Vi) for f in kernels_plus])

        
        # Combine the kernel index f and the spatial index m into a single function index a:
        f = np.einsum('fijm->fim', g_Rij_Vij)
        g = np.einsum('fijm->fim', g_Rij_V_plus)

        

        return np.einsum('fim->ifm', np.array([ x for x in f]+[ v for v in g])).reshape((Nparticles, dim * (len(kernels_vij) + len(kernels_plus))))

    funcs = lambda X, V: np.array(
        [v for v in functions_single(X, V).T] +
        [v for v in boundary(X, V).T] +
        [v for v in pair_align(X, V).T]
    ).T

    return funcs




def twocell_cohesion_allignment_basis_vij_extended_tom(functions_single, boundary, kernels_cohesion, kernels_alignment, dim):
     # A basis adapted to 2D self-propelled particles with alignment
    
    def pair(X, V):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = -X + X[:,None]
        Vij = -V + V[:,None]
        ViVj = V*V.T
        Rij = np.linalg.norm(Xij,axis=2)
        f_Rij_cohesion = np.array([ f(Rij) for f in kernels_cohesion ]) 
        f_Rij_alignment = np.array([ f(Rij, ViVj) for f in kernels_alignment ]) 
        for matrix in f_Rij_alignment:
            np.fill_diagonal(matrix, 0)

        fX_i = np.einsum('fij,ijm->fim',f_Rij_cohesion,Xij)
        fV_i = np.einsum('fij,ijm->fim',f_Rij_alignment,Vij)


        return np.einsum('fim->ifm', np.array([ x for x in fX_i]+[ v for v in fV_i])).reshape((Nparticles, dim * (len(kernels_cohesion) + len(kernels_alignment))))
    
    return lambda X,V :  np.array([ v for v in functions_single(X,V).T ]+[ v for v in boundary(X,V).T ]+[ v for v in pair(X, V).T ] ).T


def twocell_cohesion_allignment_basis_vij_extended(functions_single, boundary, kernels_cohesion, kernels_alignment, dim):
    # A basis adapted to 2D self-propelled particles with alignment
    
    def pair(X, V):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = -X + X[:,None]
        Vij = -V + V[:,None]
        Vij_abs = np.linalg.norm(Vij,axis=2)
        Rij = np.linalg.norm(Xij,axis=2)
        f_Rij_cohesion = np.array([ f(Rij) for f in kernels_cohesion ]) 
        f_Rij_alignment = np.array([ f(Rij, Vij_abs) for f in kernels_alignment ]) # changed this from the absolute
        fX_i = np.einsum('fij,ijm->fim',f_Rij_cohesion,Xij)
        fV_i = np.einsum('fij,ijm->fim',f_Rij_alignment,Vij)

        return np.einsum('fim->ifm', np.array([ x for x in fX_i]+[ v for v in fV_i])).reshape((Nparticles, dim * (len(kernels_cohesion) + len(kernels_alignment))))
    
    return lambda X,V :  np.array([ v for v in functions_single(X,V).T ]+[ v for v in boundary(X,V).T ]+[ v for v in pair(X, V).T ] ).T


def twocell_cohesion_allignment_basis_vij_extended_prod(functions_single, boundary, kernels_cohesion, kernels_alignment, dim):
    # A basis adapted to 2D self-propelled particles with alignment
    
    def pair(X, V):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = -X + X[:,None]
        Vi_extended = np.tile(V[:, np.newaxis, :], (1, Nparticles, 1))
        Vj_extended = np.tile(V[np.newaxis, :, :], (Nparticles, 1, 1))
        Rij = np.linalg.norm(Xij,axis=2)
        f_Rij_cohesion = np.array([ f(Rij) for f in kernels_cohesion ]) 
        f_Rij_alignment = np.array([f(Xij.squeeze(-1), Vi_extended.squeeze(-1), Vj_extended.squeeze(-1)) for f in kernels_alignment])
        #print(f_Rij_cohesion.shape)
        #print(f_Rij_alignment.shape)
        fX_i = np.einsum('fij,ijm->fim',f_Rij_cohesion,Xij)
        fV_i = np.einsum('fij,ijm->fim',f_Rij_alignment,np.ones_like(Xij))

        return np.einsum('fim->ifm', np.array([ x for x in fX_i]+[ v for v in fV_i])).reshape((Nparticles, dim * (len(kernels_cohesion) + len(kernels_alignment))))
    
    return lambda X,V :  np.array([ v for v in functions_single(X,V).T ]+[ v for v in boundary(X,V).T ]+[ v for v in pair(X, V).T ] ).T



def twocell_cohesion_allignment_basis_vij_extended_prod2(functions_single, boundary, kernels_cohesion, kernels_alignment, dim):
    # A basis adapted to 2D self-propelled particles with alignment
    
    def pair(X, V):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = -X + X[:,None]
        Vi_extended = np.tile(V[:, np.newaxis, :], (1, Nparticles, 1))
        Vij = -V + V[:,None]
        Rij = np.linalg.norm(Xij,axis=2)
        f_Rij_cohesion = np.array([ f(Rij) for f in kernels_cohesion ]) 
        f_Rij_alignment = np.array([f(Xij.squeeze(-1), Vi_extended.squeeze(-1)) for f in kernels_alignment])
        #print(f_Rij_cohesion.shape)
        #print(f_Rij_alignment.shape)
        fX_i = np.einsum('fij,ijm->fim',f_Rij_cohesion,Xij)
        fV_i = np.einsum('fij,ijm->fim',f_Rij_alignment,Vij)

        return np.einsum('fim->ifm', np.array([ x for x in fX_i]+[ v for v in fV_i])).reshape((Nparticles, dim * (len(kernels_cohesion) + len(kernels_alignment))))
    
    return lambda X,V :  np.array([ v for v in functions_single(X,V).T ]+[ v for v in boundary(X,V).T ]+[ v for v in pair(X, V).T ] ).T

def twocell_cohesion_allignment_basis_vij_extended_prod3(functions_single, boundary, kernels_cohesion, kernels_alignment, dim):
    # A basis adapted to 2D self-propelled particles with alignment
    
    def pair(X, V):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = -X + X[:,None]
        Vi_extended = np.tile(V[:, np.newaxis, :], (1, Nparticles, 1))
        Vj_extended = np.tile(V[np.newaxis, :, :], (Nparticles, 1, 1))
        Vij = -V + V[:,None]
        Rij = np.linalg.norm(Xij,axis=2)
        f_Rij_cohesion = np.array([ f(Rij) for f in kernels_cohesion ]) 
        f_Rij_alignment = np.array([f(Rij,Vi_extended.squeeze(-1)*np.sign(Xij.squeeze(-1)), Vj_extended.squeeze(-1)*np.sign(Xij.squeeze(-1))) for f in kernels_alignment])
        #print(f_Rij_cohesion.shape)
        #print(f_Rij_alignment.shape)
        fX_i = np.einsum('fij,ijm->fim',f_Rij_cohesion,Xij)
        fV_i = np.einsum('fij,ijm->fim',f_Rij_alignment,Xij)

        return np.einsum('fim->ifm', np.array([ x for x in fX_i]+[ v for v in fV_i])).reshape((Nparticles, dim * (len(kernels_cohesion) + len(kernels_alignment))))
    
    return lambda X,V :  np.array([ v for v in functions_single(X,V).T ]+[ v for v in boundary(X,V).T ]+[ v for v in pair(X, V).T ] ).T


def twocell_cohesion_allignment_basis_vij_extended_no(functions_single, kernels_cohesion, kernels_alignment, dim):
    # A basis adapted to 2D self-propelled particles with alignment
    
    def pair(X, V):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = -X + X[:,None]
        Vij = -V + V[:,None]
        Rij = np.linalg.norm(Xij,axis=2)
        Vij_abs = np.linalg.norm(Vij,axis=2)
        f_Rij_cohesion = np.array([ f(Rij) for f in kernels_cohesion ]) 
        f_Rij_alignment = np.array([ f(Rij, Vij_abs) for f in kernels_alignment ]) 
        fX_i = np.einsum('fij,ijm->fim',f_Rij_cohesion,Xij)
        fV_i = np.einsum('fij,ijm->fim',f_Rij_alignment,Vij)

        return np.einsum('fim->ifm', np.array([ x for x in fX_i]+[ v for v in fV_i])).reshape((Nparticles, dim * (len(kernels_cohesion) + len(kernels_alignment))))
    
    return lambda X,V :  np.array([ v for v in functions_single(X,V).T ]+[ v for v in pair(X, V).T ] ).T



def twocell_cohesion_allignment_basis_vij_vj_extended(functions_single, boundary, kernels_cohesion, kernels_alignment, kernels_viseck, dim):
    # A basis adapted to 2D self-propelled particles with alignment
    
    def pair(X, V):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = -X + X[:,None]
        Vij = -V + V[:,None]

        Vj = np.array([V for _ in V])
        Vj_abs = np.sqrt(np.sum(V**2,axis = 1))
        Vj_abs_arr = np.array([Vj_abs for _ in Vj_abs])

        Rij = np.linalg.norm(Xij,axis=2)
        Vij_abs = np.linalg.norm(Vij,axis=2)

        f_Rij_cohesion = np.array([ f(Rij) for f in kernels_cohesion ]) 
        f_Rij_alignment = np.array([ f(Rij, Vij_abs) for f in kernels_alignment ]) 
        f_Rij_viseck = np.array([ f(Rij, Vj_abs_arr) for f in kernels_viseck ]) 


        fX_i = np.einsum('fij,ijm->fim',f_Rij_cohesion,Xij)
        fV_i = np.einsum('fij,ijm->fim',f_Rij_alignment,Vij)
        fV2_i = np.einsum('fij,ijm->fim',f_Rij_viseck,Vj)

        return np.einsum('fim->ifm', np.array([ x for x in fX_i]+[ v for v in fV_i]+[ v for v in fV2_i])).reshape((Nparticles, dim * (len(kernels_cohesion) + len(kernels_alignment)+ len(kernels_viseck))))
    
    return lambda X,V :  np.array([ v for v in functions_single(X,V).T ]+[ v for v in boundary(X,V).T ]+[ v for v in pair(X, V).T ] ).T



def twocell_cohesion_allignment_basis_vij_vj_extended(functions_single, boundary, kernels_cohesion, kernels_alignment, dim):
    # A basis adapted to 2D self-propelled particles with alignment

    def pair(X, V):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = -X + X[:,None]
        Vij = -V + V[:,None]
        Rij = np.linalg.norm(Xij,axis=2)

        f_Rij_cohesion = np.array([ f(Rij) for f in kernels_cohesion ]) 
        f_Rij_alignment = np.array([ f(Rij) for f in kernels_alignment ]) 
        

        fX_i = np.einsum('fij,ijm->fim',f_Rij_cohesion,Xij)
        fV_i = np.einsum('fij,ijm->fim',f_Rij_alignment,Vij)

        return np.einsum('fim->ifm', np.array([ x for x in fX_i]+[ v for v in fV_i])).reshape((Nparticles, dim * (len(kernels_cohesion) + len(kernels_alignment))))
    
    return lambda X,V :  np.array([ v for v in functions_single(X,V).T ]+[ v for v in boundary(X,V).T ]+[ v for v in pair(X, V).T ] ).T


def twocell_cohesion_allignment_basis3(functions_single, kernels_cohesion, kernels_alignment, dim):
    # A basis adapted to 2D self-propelled particles with alignment
    
    def pair(X, V):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = -X + X[:,None]
        Vj = np.array([np.cbrt(V) for _ in V])
        Rij = np.linalg.norm(Xij,axis=2)
        f_Rij_cohesion = np.array([ f(Rij) for f in kernels_cohesion ]) 
        f_Rij_alignment = np.array([ f(Rij) for f in kernels_alignment ]) 
        fX_i = np.einsum('fij,ijm->fim',f_Rij_cohesion,Xij)
        fV_i = np.einsum('fij,ijm->fim',f_Rij_alignment,Vj)

        return np.einsum('fim->ifm', np.array([ x for x in fX_i]+[ v for v in fV_i])).reshape((Nparticles, dim * (len(kernels_cohesion) + len(kernels_alignment))))
    
    return lambda X,V :  np.array([ v for v in functions_single(X,V).T ]+[ v for v in pair(X, V).T ] ).T


def twocell_cohesion_boundary_basis(functions_single, boundary, kernels,dim):
    # A basis adapted to 2D self-propelled particles without alignment
    
    def pair(X):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = -X + X[:,None]
        Rij = np.linalg.norm(Xij,axis=2)
        f_Rij_cohesion = np.array([ f(Rij) for f in kernels ]) # IF IT ERROR HERE< USE THE LINE ABOVE
        fX_i = np.einsum('fij,ijm->fim',f_Rij_cohesion, Xij)
        return np.einsum('fim->ifm', np.array([ x for x in fX_i])).reshape((Nparticles, dim * len(kernels)))
    
    return lambda X,V :  np.array([ v for v in functions_single(X,V).T ]+[ v for v in boundary(X,V).T ]+[ v for v in pair(X).T ] ).T


def twocell_cohesion_allignment_boundary_basis_cubic_root(functions_single, boundary, kernels_cohesion, kernels_alignment, dim):
    # A basis adapted to 2D self-propelled particles with alignment
    
    def pair(X, V):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = -X + X[:,None]
        Vj = np.array([np.cbrt(V) for _ in V])
        Rij = np.linalg.norm(Xij,axis=2)
        Rij[Rij == 0] = np.inf
        f_Rij_cohesion = np.array([ f(Rij) for f in kernels_cohesion ]) 
        f_Rij_alignment = np.array([ f(Rij) for f in kernels_alignment ]) 
        fX_i = np.einsum('fij,ijm->fim',f_Rij_cohesion,Xij)
        fV_i = np.einsum('fij,ijm->fim',f_Rij_alignment,Vj)

        return np.einsum('fim->ifm', np.array([ x for x in fX_i]+[ v for v in fV_i])).reshape((Nparticles, dim * (len(kernels_cohesion) + len(kernels_alignment))))
    
    return lambda X,V :  np.array([ v for v in functions_single(X,V).T ]+[ v for v in boundary(X,V).T ]+[ v for v in pair(X, V).T ] ).T


def twocell_cohesion_allignment_boundary_basis_extended(functions_single, boundary, kernels_cohesion, kernels_alignment, dim):
    # A basis adapted to 2D self-propelled particles with alignment
    
    def pair(X, V):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = -X + X[:,None]
        Vj = np.array([V for _ in V])
        Vj_abs = np.sqrt(np.sum(V**2,axis = 1))
        Vj_abs_arr = np.array([Vj_abs for _ in Vj_abs])
        Rij = np.linalg.norm(Xij,axis=2)
        Rij[Rij == 0] = np.inf
        f_Rij_cohesion = np.array([ f(Rij) for f in kernels_cohesion ]) 
        f_Rij_alignment = np.array([ g(Rij, Vj_abs_arr) for g in kernels_alignment ]) 

        fX_i = np.einsum('fij,ijm->fim',f_Rij_cohesion,Xij)
        fV_i = np.einsum('fij,ijm->fim',f_Rij_alignment,Vj)

        return np.einsum('fim->ifm', np.array([ x for x in fX_i]+[ v for v in fV_i])).reshape((Nparticles, dim * (len(kernels_cohesion) + len(kernels_alignment))))
    
    return lambda X,V :  np.array([ v for v in functions_single(X,V).T ]+[ v for v in boundary(X,V).T ]+[ v for v in pair(X, V).T ] ).T

def twocell_cohesion_allignment_boundary_basis_extended_cubic(functions_single, boundary, kernels_cohesion, kernels_alignment, dim):
    # A basis adapted to 2D self-propelled particles with alignment
    
    def pair(X, V):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = -X + X[:,None]
        Vj_cubic = np.array([np.cbrt(V) for _ in V])
        Vj_abs = np.sqrt(np.sum(V**2,axis = 1))
        Vj_abs_arr = np.array([Vj_abs for _ in Vj_abs])
        Rij = np.linalg.norm(Xij,axis=2)
        Rij[Rij == 0] = np.inf
        f_Rij_cohesion = np.array([ f(Rij) for f in kernels_cohesion ]) 
        f_Rij_alignment = np.array([ g(Rij, Vj_abs_arr) for g in kernels_alignment ]) 
        fX_i = np.einsum('fij,ijm->fim',f_Rij_cohesion,Xij)
        fV_i = np.einsum('fij,ijm->fim',f_Rij_alignment,Vj_cubic)

        return np.einsum('fim->ifm', np.array([ x for x in fX_i]+[ v for v in fV_i])).reshape((Nparticles, dim * (len(kernels_cohesion) + len(kernels_alignment))))
    
    return lambda X,V :  np.array([ v for v in functions_single(X,V).T ]+[ v for v in boundary(X,V).T ]+[ v for v in pair(X, V).T ] ).T

def twocell_cohesion_periodic_basis(functions_single,kernels, boxsize, dim):
    # A basis adapted to 2D self-propelled particles without alignment
    
    def pair(X):
        # X is a Nparticles x dim - shaped array.
        X_proj = X%boxsize
        Nparticles = X_proj.shape[0]
        Xij = (X_proj.T[..., np.newaxis] - X_proj.T[:, np.newaxis]).T
        Xij2 = Xij
        Xij2[Xij > 0.5*boxsize] -= boxsize
        Xij2[Xij <= -0.5*boxsize] += boxsize
        Rij = np.linalg.norm(Xij2,axis=2)
        f_Rij_cohesion = np.nan_to_num(np.array([ f(Rij) for f in kernels ]))
        # Combine the kernel index f and the spatial index m into a
        # single function index a:
        fX_i = np.einsum('fij,ijm->fim',f_Rij_cohesion,Xij2)
        return np.einsum('fim->ifm', np.array([ x for x in fX_i])).reshape((Nparticles, dim * len(kernels)))
    
    return lambda X,V :  np.array([ v for v in functions_single(X,V).T ]+[ v for v in pair(X).T ] ).T


def twocell_noint_basis(functions_single):
    # A basis adapted to 2D self-propelled particles without alignment

    return lambda X,V :  np.array([ v for v in functions_single(X,V).T ]).T


def interaction_basis(order_single,order_int,dim):
    # A basis adapted to inferring F(x,v)+G(Delta_x,Delta_v)

    poly_single = polynomial_basis(dim,order_single)
    poly_int = polynomial_basis(dim,order_int)

    def pair_int(X,V):
        
        Xij = np.array([[ Xi - Xj for j,Xj in enumerate(X) ] for i,Xi in enumerate(X) ])
        Vij = np.array([[ Vi - Vj for j,Vj in enumerate(V) ] for i,Vi in enumerate(V) ])
        
        return poly_int(Xij,Vij)
    
    return lambda X,V :  np.array([ v for v in poly_single(X,V).T ]+[ v for v in pair_int(X,V).T ] ).T 




def twocell_general_basis_dx_noise(kernels,dim):
    # A basis adapted to 2D self-propelled particles without alignment

    def interaction(X):
        # X is a Nparticles x dim - shaped array.
        Nparticles = X.shape[0]
        Xij = -X + X[:,None]
        np.einsum('iij->ij',Xij)[...] = 10000

        g_Rij = np.array([ f(Xij) for f in kernels ])
        # Combine the kernel index f and the spatial index m into a
        # single function index a:
        f = np.einsum('fijm->fim',g_Rij)
        return np.einsum('fim->ifm', f).reshape((Nparticles, dim*len(kernels)))
    
    def constant_noise(X):
        Nparticles = X.shape[0]
        return np.ones((Nparticles, dim))
        
    
    
    funcs = lambda X,V :  np.array([v for v in constant_noise(X).T]+[ v for v in interaction(X).T ] ).T

    return funcs


 
