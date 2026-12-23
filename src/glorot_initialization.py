import numpy as np

def init_with_vectorization(layer_shapes,rng):    
    #2nd solution 
    weights = []
    for k in range(len(layer_shapes)):
        std_dev  = np.sqrt(2/(layer_shapes[k,0]+layer_shapes[k,1]))
        u1 = rng.uniform(0,1,size=(layer_shapes[k,0],layer_shapes[k,1]))
        u2 = rng.uniform(0,1,size=(layer_shapes[k,0],layer_shapes[k,1]))
        weights.append( np.sqrt(-2 * np.log(1.0-u2)) * np.cos(2*np.pi*u1) * std_dev) #I used 1.0-u2 because ln(0)=-inf, we don't want that
    return weights

def init_with_for_loop(layer_shapes,weights,rng):
    #1st solution 
    for k in range(len(layer_shapes)):
        
        n_in  = layer_shapes[k,0]
        n_out = layer_shapes[k,1]
        std_dev = np.sqrt(2/(n_in + n_out))
        
        for i in range(0,n_in):
            for j in range(0,n_out):
                u1 = rng.uniform(0,1)
                u2 = rng.uniform(0,1)
                flag=True
                while(flag):
                    if(u2 == 0):           
                        u2 = rng.uniform(0,1)                
                    else:
                        z = np.sqrt(-2*np.log(u2)) * np.cos(2*(np.pi)*u1)
                        weights[k][i,j] = z * std_dev
                        flag = False