
#Usage: 
#- import giml_dataset_mod as giml


import numpy as np
import os
from alma import build_model, love_numbers
from mpmath import mp, besselj, bessely
from concurrent.futures import ProcessPoolExecutor
import matplotlib.pyplot as plt
import seaborn as sns
from tabulate import tabulate
from scipy.io import savemat
from scipy.stats import gaussian_kde
import pandas as pd


import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.initializers import HeUniform
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler



# Function to compute the complex Love numbers h2 and k2 using PyALMA3
def compute_love_numbers_pyalma3(R_shell, rho_shell, R_ocean, rho_ocean, 
                                R_hpi, rho_hpi, R_mantle, rho_mantle, 
                                R_core, rho_core, eta_s, eta_hpi):
    """
    Compute the complex Love numbers h2 and k2 using PyALMA3 based on user input.
    
    Arguments:
    - R_shell, rho_shell: Radius and density of the icy shell.
    - R_ocean, rho_ocean: Radius and density of the ocean layer.
    - R_hpi, rho_hpi: Radius and density of the high-pressure ice layer.
    - R_mantle, rho_mantle: Radius and density of the silicate mantle.
    - R_core, rho_core: Radius and density of the fluid iron core.
    - eta_s, eta_hpi: Viscosities of the shell and high-pressure ice layers.

    Returns:
    - h2_real, k2_real, h2_imag, k2_imag
    """

    # ALMA parameters based on the input configuration
    alma_params = {
        'rheology_structure': ['newton', 'andrade', 'andrade', 'newton', 'andrade'],  # 5 layers as per input
        'layer_radius': False,
        'layer_radius_index': False,
        'num_digits': 128,  # Number of digits
        'gorder': 8,  # Gaver sequence order
        'tau': 0,  # No specific tau given
        'mode': 'tidal',  # Tidal Love numbers
        'dmin': 2,  # Minimum degree
        'dmax': 2,  # Maximum degree
        'dstep': 1,  # Step of 1 for harmonic degree
        'time': 'log',  # Logarithmic time scale
        'tpoints': 1,  # Only one time point
        'timestart': 1.95e-5,  # Logarithmic range start
        'timeend': 1.95e-5,  # Logarithmic range end
        'function': 'step',  # Load function (step function)
        'function_length': 1.95e-5,  # Ramp length (in kyrs)
        'verbose': False,
        'type': 'complex',  # Complex Love numbers
        'parallel': None
    }

    # Time range for the time history (adjusted for your example: 1.95e-5 to 1.95e-5)
    time_range = [1.95e-5, 1.95e-5]  # Time range in kyrs

    # Define planetary model parameters based on input
    layer_radii = np.array([R_core, R_mantle, R_hpi, R_ocean, R_shell ])  # m (5 layers)
    layer_densities = np.array([rho_core, rho_mantle, rho_hpi, rho_ocean, rho_shell])  # kg/m^3 (5 layers)
    
    # Rigidities adn viscosities of the layers
    rigidities = np.array([0.0, 50.0e9, 6.6e9, 0.0, 3.3e9])  # Pa (for mantle and shell, with others fixed)
    viscosities = np.array([1.0e4, 1.0e20, eta_hpi, 1.0e4, eta_s])  # Pa s (for shell and HP-ice, with others fixed)
    
    rheology = ['newton', 'andrade', 'andrade', 'newton', 'andrade']

    # Set the Andrade alpha values for the layers
    alpha = 1/3
    params = np.zeros( (len(layer_radii),2) )
    params[1,:] = [alpha, 0]
    params[2,:] = [alpha, 0]
    params[4,:] = [alpha, 0]


    # Build model parameters
    model_params = build_model(
        layer_radii,  # Radii
        layer_densities,  # Densities
        rigidities,           # Shear modulus
        viscosities,          # Viscosity
        rheology,              # Rheology
        params,                   # Andrade alpha
        ndigits=alma_params['num_digits'],
        verbose=alma_params['verbose']
    )

    # Define harmonic degree
    n = np.array([alma_params['dmin']])  # Single-degree Love number computation

    # Time points (logarithmic range as per config file)
    t = np.logspace(np.log10(time_range[0]), np.log10(time_range[1]), alma_params['tpoints'])

    h, l, k = love_numbers(n, t,
                        alma_params['mode'],
                        alma_params['function'],
                        alma_params['tau'],
                        model_params,
                        alma_params['type'],
                        alma_params['gorder'],
                        verbose= alma_params['verbose'],
                        parallel=alma_params['parallel'])

    # Extract real and imaginary parts of h2 and k2 and print as scalar values
    h2_real, h2_imag = np.real(h[0][0]), np.imag(h[0][0])  # Access scalar part
    k2_real, k2_imag = np.real(k[0][0]), np.imag(k[0][0])  # Access scalar part

    return h2_real, k2_real, h2_imag, k2_imag





# Compute the inductive response of the ocean layer as in Vance et al. (2021)
def compute_inductive_response(R_shell, d_shell, d_ocean, sigma, period):
    # Set precision for mpmath
    mp.dps = 80  # Desired number of decimal places for high precision

    # Function to compute spherical Bessel functions using mpmath
    def spherical_bessel_mpmath(n, x):
        """
        Compute spherical Bessel functions of the first and second kind
        using mpmath for arbitrary precision.
        """
        x = mp.mpc(x)  # Convert to mpmath complex type
        factor = mp.sqrt(mp.pi / (2 * x))  # Scaling factor for spherical Bessel functions
        jn = factor * besselj(n + 0.5, x)
        yn = factor * bessely(n + 0.5, x)
        return jn, yn

    mu_0 = 4 * np.pi * 1e-7  # Permeability of free space
    omega = (2 * np.pi) / period  # Angular frequency

    # Extract parameters
    a = R_shell - d_shell  # Radius of the ocean outer boundary
    s = a - d_ocean        # Radius of the ocean inner boundary
    k = np.sqrt(1j * omega * mu_0 * sigma)  # Complex wavenumber

    # Order of the spherical harmonic
    n = 1

    # Compute spherical Bessel functions using mpmath
    jn_ka, yn_ka = spherical_bessel_mpmath(n - 1, k * a)
    jn1_ka, yn1_ka = spherical_bessel_mpmath(n + 1, k * a)
    jn1_ks, yn1_ks = spherical_bessel_mpmath(n + 1, k * s)

    # Compute the complex response A^e_n
    numerator = (jn1_ka * yn1_ks - jn1_ks * yn1_ka)
    denominator = (jn1_ks * yn_ka - jn_ka * yn1_ks)

    # Handle zero denominator
    Ae_n = numerator / denominator if denominator != 0 else mp.nan

    # Store magnitude and phase
    A = np.abs(complex(Ae_n))  # Convert mpmath result to standard Python complex type
    phi = -np.angle(complex(Ae_n))  # Phase in radians
    phi = np.degrees(phi)  # Convert to degrees

    return A, phi


# Compute layer mass
def compute_layer_mass(rho, R_top, R_bottom):
    
    mass_layer = 4/3 * np.pi * rho * (R_top**3 - R_bottom**3)

    return mass_layer

def compute_layer_volume(R_top, R_bottom):

    volume_layer = ((4 / 3) * np.pi * (R_top**3 - R_bottom**3))

    return volume_layer

# Compute layer MoI
def compute_layer_moi(rho, R_top, R_bottom, alpha_top=0, alpha_bottom=0):
    """
    Compute the moment of inertia (MoI) for a planetary layer.

    Parameters:
    - rho: density of the layer
    - R_top: outer radius of the layer
    - R_bottom: inner radius of the layer
    - alpha_top: polar flattening factor for the top (optional, default is 0)
    - alpha_bottom: polar flattening factor for the bottom (optional, default is 0)

    Returns:
    - moi_layer: computed moment of inertia of the layer
    """
    
    # Moment of inertia with polar flattening (it behaves as the original expression when alpha_top=0, alpha_bottom=0)
    moi_layer = (8 * np.pi * rho / 15) * (R_top**5    * (1 + (2/3) * alpha_top) - 
                                          R_bottom**5 * (1 + (2/3) * alpha_bottom))
    
    return moi_layer



# Sample interior parameters
def sample_interior_parameters(R_tot, M_tot):
        
        while True:

            sigma = np.random.uniform(0.1, 5.0) # Electrical conductivity of the ocean in S/m

            # Ice viscosity - 10^13 is the melting point for ice (Hussman et al. 2016)
            log_eta_s = np.random.uniform(13, 16) # 10^13 to 10^15 Pa.s, viscosity of the shell
            log_eta_hpi = 13 # 10^13 Pa.s, viscosity of the ice

            min_frac_shell = 1e3/R_tot # Minimum thickness of the shell 1 km
            d_frac_shell = np.random.uniform(min_frac_shell, 0.1) 
            d_frac_ocean = np.random.uniform(0, 0.1) 
            d_frac_hpi   = np.random.uniform(0, 0.3)
            d_frac_core  = np.random.uniform(0.1, 0.5) #0.17 - 0.46 to match Balan & Van Hoolst 2010
            d_frac_mantle = 1.0 - d_frac_core - d_frac_shell - d_frac_ocean - d_frac_hpi # Density sampling of the layers

            d_shell = d_frac_shell * R_tot
            d_ocean = d_frac_ocean * R_tot
            d_hpi = d_frac_hpi * R_tot
            d_mantle = d_frac_mantle * R_tot
            d_core = d_frac_core * R_tot

            R_shell  = R_tot
            R_ocean  = R_shell - d_shell
            R_hpi    = R_ocean - d_ocean
            R_mantle = R_hpi - d_hpi
            R_core = d_core

            R_frac_shell  = 1.0
            R_frac_ocean  = R_frac_shell - d_frac_shell
            R_frac_hpi    = R_frac_ocean - d_frac_ocean
            R_frac_mantle = R_frac_hpi - d_frac_hpi
            R_frac_core = d_frac_core

            # Sample the densities of the layers except the core - boundaries are similar to those of Baland & Van Hoolst (2010)
            # apply the constrain that rho_shell < rho_ocean < rho_hpi < rho_mantle < rho_core, 
            rho_shell =  np.random.uniform(800,1200)
            rho_ocean =  np.random.uniform(rho_shell,1200) 
            rho_hpi   =  np.random.uniform(rho_ocean,1400)
            rho_core =   np.random.uniform(5000,8000)

            m_frac_shell = compute_layer_mass(rho_shell, R_frac_shell, R_frac_ocean)
            m_frac_ocean = compute_layer_mass(rho_ocean, R_frac_ocean, R_frac_hpi)
            m_frac_hpi   = compute_layer_mass(rho_hpi,   R_frac_hpi,   R_frac_mantle)
            m_frac_core  = compute_layer_mass(rho_core,  R_frac_core, 0)

            curr_frac_mass = (m_frac_core + m_frac_shell + m_frac_ocean + m_frac_hpi ) 
            m_frac_mantle = (M_tot/R_tot**3) - curr_frac_mass

            # compute the mantle density to satisfy witht the core mass and radius 
            volum_mantle = compute_layer_volume(R_frac_mantle, R_frac_core)
            rho_mantle = m_frac_mantle / volum_mantle
            
            min_rho_mantle = 2500
            if d_frac_mantle >= 0 and rho_mantle >= rho_hpi and rho_mantle <= rho_core and rho_mantle >=min_rho_mantle:
                break

        Y = np.column_stack((
             d_frac_shell, d_frac_ocean, d_frac_hpi, d_frac_mantle, d_frac_core,
             rho_shell, rho_ocean, rho_hpi, rho_mantle, rho_core,
             sigma, log_eta_s, log_eta_hpi
             ))

        return Y



# Define a function to generate synthetic planet data
def generate_planet_data(input_data): #(num_samples, Y = None):

    # Check if the input is an integer or an array
    if isinstance(input_data, int):
        num_samples = input_data
        resample = True
        Y = np.zeros((num_samples, 13))
    else:
        Y = np.asarray(input_data)
        num_samples = Y.shape[0]
        resample = False


    # if Y is None:
    #     resample = True
    #     Y = np.zeros((num_samples, 13))
    # else:
    #     resample = False
    
    h2s, k2s, C_shells, C_tots, phi_h2s, phi_k2s = [], [], [], [], [], []
    As, phi_As, Rgs_shell = [], [], []

    for i in range(num_samples):
        # Update the progress bar every 10 samples
        if i % 10 == 0 or i == num_samples - 1:
            progress = int((i + 1) / num_samples * 50)  # Scale progress to a 50-character bar
            bar = f"[{'#' * progress}{'.' * (50 - progress)}] {i + 1}/{num_samples} samples"
            print(bar, end="\r")  # Print progress on the same line

        # Define the constants
        #G = 6.67430e-11 #m^3 * kg^-1 *s^-2
        R_tot = 2631.2e3   # Ganymede' radius in meters
        M_tot = 1.482e23   # Ganymede' mass in kg
        ecc = 0.0013 # Ganymede's eccentricity
        #period_ganymede = 7.155 * 3600 * 24  # Orbital period of Ganymede in seconds
        period_jupiter = 9.9258 * 3600        # Jupiter's synodic rotation period in seconds

        # Sample the interior parameters if not provided in input
        if resample == True:
            Y_i = sample_interior_parameters(R_tot, M_tot)

            d_frac_shell  = Y_i[0,0]
            d_frac_ocean  = Y_i[0,1]
            d_frac_hpi    = Y_i[0,2]
            d_frac_mantle = Y_i[0,3]
            d_frac_core   = Y_i[0,4]
            rho_shell     = Y_i[0,5]
            rho_ocean     = Y_i[0,6]
            rho_hpi       = Y_i[0,7]
            rho_mantle    = Y_i[0,8]
            rho_core      = Y_i[0,9]
            sigma         = Y_i[0,10]
            log_eta_s     = Y_i[0,11]
            log_eta_hpi   = Y_i[0,12]

            Y[i,:] = Y_i  

        else:
            d_frac_shell  = Y[i,0]
            d_frac_ocean  = Y[i,1]
            d_frac_hpi    = Y[i,2]
            d_frac_mantle = Y[i,3]
            d_frac_core   = Y[i,4]
            rho_shell     = Y[i,5]
            rho_ocean     = Y[i,6]
            rho_hpi       = Y[i,7]
            rho_mantle    = Y[i,8]
            rho_core      = Y[i,9]
            sigma         = Y[i,10]
            log_eta_s     = Y[i,11]
            log_eta_hpi   = Y[i,12]
   

        d_shell = d_frac_shell * R_tot
        d_ocean = d_frac_ocean * R_tot
        d_hpi = d_frac_hpi * R_tot
        d_mantle = d_frac_mantle * R_tot
        d_core = d_frac_core * R_tot

        R_shell  = R_tot
        R_ocean  = R_shell - d_shell
        R_hpi    = R_ocean - d_ocean
        R_mantle = R_hpi - d_hpi
        R_core = d_core

        R_frac_shell  = 1.0
        R_frac_ocean  = R_frac_shell - d_frac_shell
        R_frac_hpi    = R_frac_ocean - d_frac_ocean
        R_frac_mantle = R_frac_hpi - d_frac_hpi
        R_frac_core = d_frac_core

        I_frac_shell  = compute_layer_moi(rho_shell,  R_frac_shell,  R_frac_ocean)
        I_frac_ocean  = compute_layer_moi(rho_ocean,  R_frac_ocean,  R_frac_hpi)
        I_frac_hpi    = compute_layer_moi(rho_hpi,    R_frac_hpi,    R_frac_mantle)
        I_frac_mantle = compute_layer_moi(rho_mantle, R_frac_mantle, R_frac_core)
        I_frac_core   = compute_layer_moi(rho_core,   R_frac_core,   0.0)
      
        C_tot_nd = (I_frac_core + I_frac_mantle + I_frac_hpi + I_frac_ocean + I_frac_shell) * R_tot**3 / M_tot
        C_tots.append(C_tot_nd)

        # Convert viscosity from log_10 Pa.s to Pa.s
        eta_s = 10 ** log_eta_s
        eta_hpi = 10 ** log_eta_hpi

        # Compute the complex Love numbers h2 and k2 using PyALMA3
        h2, k2, Im_h2, Im_k2 = compute_love_numbers_pyalma3(
            R_shell, rho_shell, R_ocean, rho_ocean, R_hpi, rho_hpi,
            R_mantle, rho_mantle, R_core, rho_core, eta_s, eta_hpi)

  
        h2s.append(h2)
        k2s.append(k2)

        # See Melini 2022 for the computation of the phase
        phi_h2 = np.degrees( -np.arctan(Im_h2 / h2) )
        phi_k2 = np.degrees( -np.arctan(Im_k2 / k2) )

        phi_h2s.append(phi_h2)
        phi_k2s.append(phi_k2)

        # Add inductive response for the ocean 
        A, phi_A = compute_inductive_response(R_shell, d_shell, d_ocean, sigma, period_jupiter) 
        As.append(A)
        phi_As.append(phi_A)

        
        # a > b > c are the semi-axes of Ganymede (meters) - values from Busa 1997
        a =  2635057 
        b =  2633699 
        c =  2633245  

        # flattening as in Baland & Van Hoolst 2010 
        alpha_shell = ( (a+b)/2 - c) / ((a+b)/2) 
        beta_shell = (a-b)/a # with formula from Baland & Van Hoolst 2010 but values from Bursa 1997
         
        #C_22 = 38.26e-6 #same as Baland & Van Hoolst # see Gomez-Casajus 2022 https://zenodo.org/records/6949645
        #mean_motion = 2 * np.pi / period
        #beta_shell = 6.0 * C_22 + 3/2 * mean_motion**2 * R_tot**3 / (G * M_tot) # with analytical formula from Baland & Van Hoolst 2010
        
        alpha_ocean = alpha_shell
        beta_ocean = beta_shell 

        # Libration amplitude at the equator as in Baland & Van Hoolst (2010):
        # see eqs. 74 to 82 we use eq. 77 and replace numerator with expression from eq. 80
        C_shell = compute_layer_moi(rho_shell, R_shell, R_ocean, alpha_shell, alpha_ocean)
        
        num_gs = - 6.0 * ecc * ( 8.0*np.pi /15.0 * (rho_shell * beta_shell * R_shell**5 + (rho_ocean - rho_shell) * beta_ocean * R_ocean**5) )
        den_gs =  C_shell
        g_shell = num_gs / den_gs
        Rg_shell =  np.abs(R_tot * g_shell) 
        Rgs_shell.append(Rg_shell)

    # Convert lists to arrays and return
    h2s, k2s = np.array(h2s), np.array(k2s)
    phi_h2s, phi_k2s = np.array(phi_h2s), np.array(phi_k2s)
    C_shells, C_tots = np.array(C_shells), np.array(C_tots)
    As, phi_As = np.array(As), np.array(phi_As)
    Rgs_shell = np.array(Rgs_shell)

    X = np.column_stack((C_tots, h2s, k2s, phi_h2s, phi_k2s, As, phi_As, Rgs_shell))
    

    return X, Y


def generate_planet_data_parallel(input_data, num_workers=4):
    from concurrent.futures import ProcessPoolExecutor
    import numpy as np

    # If input is an integer, generate that many samples
    if isinstance(input_data, int):
        num_samples = input_data
        chunk_size = num_samples // num_workers
        chunk_sizes = [chunk_size] * num_workers
        for i in range(num_samples % num_workers):
            chunk_sizes[i] += 1
        inputs = chunk_sizes  # each worker will receive a chunk size (int)

    else:
        input_data = np.asarray(input_data)
        num_samples = input_data.shape[0]
        chunk_size = num_samples // num_workers
        chunk_sizes = [chunk_size] * num_workers
        for i in range(num_samples % num_workers):
            chunk_sizes[i] += 1

        start = 0
        inputs = []
        for size in chunk_sizes:
            inputs.append(input_data[start:start+size])
            start += size

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        results = list(executor.map(generate_planet_data, inputs))

    X_combined = np.vstack([res[0] for res in results])
    Y_combined = np.vstack([res[1] for res in results])

    return X_combined, Y_combined


# # Generate synthetic planet data in parallel
# def generate_planet_data_parallel(num_samples, num_workers=4):
#     chunk_size = num_samples // num_workers
#     chunk_sizes = [chunk_size] * num_workers
#     for i in range(num_samples % num_workers):
#         chunk_sizes[i] += 1

#     with ProcessPoolExecutor(max_workers=num_workers) as executor:
#         results = list(executor.map(generate_planet_data, chunk_sizes))

#     X_combined = np.vstack([res[0] for res in results])
#     Y_combined = np.vstack([res[1] for res in results])

#     return X_combined, Y_combined





# Filter dataset
#def filter_data(X, Y, h2_min=1.0, h2_max=1.7, k2_min=0.2, k2_max=0.6, Rgs_max=4.6e3):
def filter_data(X, Y, h2_min=1.0, h2_max=1e3, k2_min=0.2, k2_max=1e3, Rgs_max=4.6e3):


    # n_input_features = X.shape[1]
    # n_out_features = Y.shape[1]

    
    # # Filter based on the conditions
    # mask = (np.abs(X[:, 7]) < Rgs_max) & \
    #        (Y[:, 8] > 2500) & (Y[:, 8] < 5000) & \
    #        (X[:, 1] >= h2_min) & (X[:, 1] <= h2_max) & \
    #        (X[:, 2] >= k2_min) & (X[:, 2] <= k2_max)
    

    mask = (np.abs(X[:, 7]) < Rgs_max) & \
           (X[:, 1] >= h2_min) & (X[:, 1] <= h2_max) & \
           (X[:, 2] >= k2_min) & (X[:, 2] <= k2_max) & \
           (Y[:, 0] >= 0) & (Y[:, 0] <= 0.1) & \
           (Y[:, 1] >= 0) & (Y[:, 1] <= 0.1) & \
           (Y[:, 2] >= 0) & (Y[:, 2] <= 0.3) & \
           (Y[:, 4] >= 0.1) & (Y[:, 4] <= 0.5) & \
           (Y[:, 5] >= 800) & (Y[:, 5] <= 1200) & \
           (Y[:, 6] >= Y[:, 5]) & (Y[:, 6] <= 1200) & \
           (Y[:, 7] >= Y[:, 6]) & (Y[:, 7] <= 1400) & \
           (Y[:, 8] > 2500) & (Y[:, 8] <= 5000) & \
           (Y[:, 9] >= 5000) & (Y[:, 9] <= 8000) & \
           (Y[:, 10] >= 0.1) & (Y[:, 10] <= 5.0) & \
           (Y[:, 11] >= 13) & (Y[:, 11] <= 16)

    
    # Apply the mask to filter rows in X and Y
    X_filtered = X[mask]
    Y_filtered = Y[mask]

    print(f"Filtered data shape: X={X_filtered.shape}, Y={Y_filtered.shape}")
    
    # Add missing columns if Y has 11 features
    if Y_filtered.shape[1] == 11:
        Y_filtered = np.column_stack((Y_filtered, np.zeros(Y_filtered.shape[0])))  # add viscosity column
        Y_filtered = np.column_stack((Y_filtered, np.zeros(Y_filtered.shape[0])))  # add viscosity column
        Y_filtered[:, 11] = 1e14  # set the viscosity of the shell
        Y_filtered[:, 12] = 5e13  # set the viscosity of the HP-ice
    
    # Transform to log10 for eta columns if needed
    if Y_filtered[1, 11] > 1e10:
        Y_filtered[:, 11] = np.log10(Y_filtered[:, 11])
        Y_filtered[:, 12] = np.log10(Y_filtered[:, 12])
    
    # Inverse mask for checking the data removed by the filter
    inverse_mask_low_ln = ~((X[:, 1] >= h2_min)  & (X[:, 2] >= k2_min) )
    inverse_mask_high_ln = ~( (X[:, 1] <= h2_max) & (X[:, 2] <= k2_max))
    inverse_mask_Rgs_max = ~((np.abs(X[:, 7]) < Rgs_max))
    
    # Function to compute and print stats for a given mask
    def print_ocean_thickness_stats(X, Y, mask, label):
        R_tot_km = 2631.2   # Ganymede' radius in meters
        X_filtered = X[mask]
        Y_filtered = Y[mask]
        if Y_filtered.shape[0] > 0:
            avg_thickness_s = np.mean(Y_filtered[:, 0])
            max_thickness_s = np.max(Y_filtered[:, 0])
            avg_thickness_o = np.mean(Y_filtered[:, 1])
            max_thickness_o = np.max(Y_filtered[:, 1])
            print(f"{label}:")
            print(f"  Average shell thickness (km): {avg_thickness_s*R_tot_km}")
            print(f"  Max shell thickness (km): {max_thickness_s*R_tot_km}")
            print(f"  Average ocean thickness (km): {avg_thickness_o*R_tot_km}")
            print(f"  Max ocean thickness (km): {max_thickness_o*R_tot_km}")
        else:
            print(f"{label}: No models satisfy the mask conditions.")

    # Apply the function to each inverse mask
    print_ocean_thickness_stats(X, Y, inverse_mask_low_ln, "Inverse mask (low ln)")
    print_ocean_thickness_stats(X, Y, inverse_mask_high_ln, "Inverse mask (high ln)")
    print_ocean_thickness_stats(X, Y, inverse_mask_Rgs_max, "Inverse mask (Rgs_max)")
    
    
    return X_filtered, Y_filtered, mask



# Plotter functions
def plot_feature_distributions(X, Y):

    layer_labels = ['Shell', 'Ocean', 'HPI', 'Mantle', 'Core']
    # Define the specific feature labels for input features
    input_feature_labels = [r'$C/MR^2$', r'$h_2$', r'$k_2$', r'$\phi_{h_2}$ (deg)', r'$\phi_{k_2}$ (deg)', r'$A$ (nT)', r'$\phi_A$ (deg)', r'$Rg_\mathrm{shell}$ (m)'] 


    n_input_features = len(input_feature_labels)
    n_layers = len(layer_labels)

    # Plot input features distribution (split into two rows)
    fig_features, axes_features = plt.subplots(2, n_input_features // 2, figsize=(20, 8))  # 2 rows for inputs
    fig_features.suptitle('Input Feature Distributions', fontsize=14)

    for i in range(n_input_features):
        row, col = divmod(i, n_input_features // 2)  # Determine row and column index
        sns.histplot(X[:, i], bins=50, kde=True, color='blue', ax=axes_features[row, col])
        axes_features[row, col].set_xlabel(input_feature_labels[i], fontsize=10)
        axes_features[row, col].set_ylabel('Abs. frequency', fontsize=10)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

    # Plot output features distributions (thickness, density, and conductivity in separate rows)
    fig_output, axes_output = plt.subplots(3, n_layers, figsize=(20, 12))  # 3 rows: thickness, density, conductivity
    fig_output.suptitle('Output Feature Distributions', fontsize=14)

    # Top row: Relative thickness distributions for each layer
    for i, label in enumerate(layer_labels):
        sns.histplot(Y[:, i], bins=50, kde=True, color='green', ax=axes_output[0, i])
        axes_output[0, i].set_xlabel(f'Actual {label} rel. thickness', fontsize=10)
        axes_output[0, i].set_ylabel('Abs. frequency', fontsize=10)
        axes_output[0, i].set_title(f'{label} Relative Thickness', fontsize=12)

    # Middle row: Density distributions for each layer
    for i, label in enumerate(layer_labels):
        sns.histplot(Y[:, i + n_layers], bins=50, kde=True, color='red', ax=axes_output[1, i])
        axes_output[1, i].set_xlabel(f'Actual {label} density', fontsize=10)
        axes_output[1, i].set_ylabel('Abs. frequency', fontsize=10)
        axes_output[1, i].set_title(f'{label} Density', fontsize=12)

    # Bottom row: Conductivity or viscosity for layers
    for i in range(n_layers):  # Loop over columns
        if i == 0:  # Place the conductivity plot in the first column of the bottom row
            sns.histplot(Y[:, 11], bins=50, kde=True, color='purple', ax=axes_output[2, i])
            axes_output[2, i].set_xlabel('Viscosity shell (log_10 Pa·s)', fontsize=10)
            axes_output[2, i].set_ylabel('Abs. frequency', fontsize=10)
            axes_output[2, i].set_title('Viscosity shell', fontsize=12)
        elif i == 1:  # Place the conductivity plot in the first column of the bottom row
            sns.histplot(Y[:, 10], bins=50, kde=True, color='purple', ax=axes_output[2, i])
            axes_output[2, i].set_xlabel('Conductivity (S/m)', fontsize=10)
            axes_output[2, i].set_ylabel('Abs. frequency', fontsize=10)
            axes_output[2, i].set_title('Conductivity', fontsize=12)
        elif i == 2:  # Place the conductivity plot in the first column of the bottom row
            sns.histplot(Y[:, 12], bins=50, kde=True, color='purple', ax=axes_output[2, i])
            axes_output[2, i].set_xlabel('Viscosity HP-ice (log_10 Pa·s)', fontsize=10)
            axes_output[2, i].set_ylabel('Abs. frequency', fontsize=10)
            axes_output[2, i].set_title('Viscosity HP-ice', fontsize=12)
        else:  # Hide unused subplots in the bottom row
            fig_output.delaxes(axes_output[2, i])

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()





# Plot predictions vs actual values
def Y_plot_predictions_vs_actual(Y_test_rescaled, Y_pred_rescaled):

    layer_labels = ['Shell', 'Ocean', 'HPI', 'Mantle', 'Core']
    n_layers = len(layer_labels)

    # Enable LaTeX rendering for text
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "font.size": 10
    })

    # Define the number of rows and columns (adding an extra row for the last plot)
    fig, axes = plt.subplots(3, n_layers, figsize=(20, 9))  # Adjust height for 3 rows

    # Top row: Plot predictions vs actual thicknesses for each layer
    for i, label in enumerate(layer_labels):
        sns.histplot(
            x=Y_test_rescaled[:, i], y=Y_pred_rescaled[:, i],
            bins=100, pmax=0.9, ax=axes[0, i], cmap="inferno", cbar=True
        )
        axes[0, i].set_xlabel(f'Actual {label} rel. thickness', fontsize=10)
        axes[0, i].set_ylabel(f'Predicted {label} rel. thickness', fontsize=10)
        axes[0, i].set_title(f'Actual vs Predicted {label} rel. thickness', fontsize=12)
        axes[0, i].set_facecolor('black')

        # Add y = x line for reference
        min_val = min(min(Y_test_rescaled[:, i]), min(Y_pred_rescaled[:, i]))
        max_val = max(max(Y_test_rescaled[:, i]), max(Y_pred_rescaled[:, i]))
        axes[0, i].plot([min_val, max_val], [min_val, max_val], 'g--', linewidth=1, label=r'$y = x$')
        axes[0, i].legend()

    # Middle row: Plot predictions vs actual densities for each layer
    for i, label in enumerate(layer_labels):
        sns.histplot(
            x=Y_test_rescaled[:, i + n_layers], y=Y_pred_rescaled[:, i + n_layers],
            bins=100, pmax=0.9, ax=axes[1, i], cmap="inferno", cbar=True
        )
        axes[1, i].set_xlabel(f'Actual {label} Density (kg/m³)', fontsize=10)
        axes[1, i].set_ylabel(f'Predicted {label} Density (kg/m³)', fontsize=10)
        axes[1, i].set_title(f'Actual vs Predicted {label} Density', fontsize=12)
        axes[1, i].set_facecolor('black')

        # Add y = x line for reference
        min_val = min(min(Y_test_rescaled[:, i + n_layers]), min(Y_pred_rescaled[:, i + n_layers]))
        max_val = max(max(Y_test_rescaled[:, i + n_layers]), max(Y_pred_rescaled[:, i + n_layers]))
        axes[1, i].plot([min_val, max_val], [min_val, max_val], 'g--', linewidth=1, label=r'$y = x$')
        axes[1, i].legend()

    # Bottom row: Add the last plot (Viscosity and Conductivity)
    for i in range(n_layers):  # Loop over columns
        if i == 0:  # Plot (Viscosity of Shell Ice)
            sns.histplot(
                x=Y_test_rescaled[:, 11], y=Y_pred_rescaled[:, 11],  # Assuming viscosity is second-to-last
                bins=100, pmax=0.9, ax=axes[2, i], cmap="inferno", cbar=True
            )
            axes[2, i].set_title('Actual vs Predicted Viscosity (Shell Ice)', fontsize=12)
            axes[2, i].set_xlabel('Actual Viscosity (log_10 Pa·s)', fontsize=10)
            axes[2, i].set_ylabel('Predicted Viscosity (log_10 Pa·s)', fontsize=10)
            axes[2, i].set_facecolor('black')

            # Add y = x line for reference
            min_val = min(min((Y_test_rescaled[:, 11])), min((Y_pred_rescaled[:, 11])))
            max_val = max(max((Y_test_rescaled[:, 11])), max((Y_pred_rescaled[:, 11])))
            axes[2, i].plot([min_val, max_val], [min_val, max_val], 'g--', linewidth=1, label=r'$y = x$')
            axes[2, i].legend()
        elif i == 2:  # Plot (Viscosity of HPI Ice)
            sns.histplot(
                x=Y_test_rescaled[:, 12], y=Y_pred_rescaled[:, 12],  # Assuming viscosity is second-to-last
                bins=100, pmax=0.9, ax=axes[2, i], cmap="inferno", cbar=True
            )
            axes[2, i].set_title('Actual vs Predicted Viscosity (HPI Ice)', fontsize=12)
            axes[2, i].set_xlabel('Actual Viscosity (log_10 Pa·s)', fontsize=10)
            axes[2, i].set_ylabel('Predicted Viscosity (log_10 Pa·s)', fontsize=10)
            axes[2, i].set_facecolor('black')

            # Add y = x line for reference
            min_val = min(min((Y_test_rescaled[:, 12])), min((Y_pred_rescaled[:, 12])))
            max_val = max(max((Y_test_rescaled[:, 12])), max((Y_pred_rescaled[:, 12])))
            axes[2, i].plot([min_val, max_val], [min_val, max_val], 'g--', linewidth=1, label=r'$y = x$')
            axes[2, i].legend()
        elif i == 1:  # Plot (Conductivity)
            sns.histplot(
                x=Y_test_rescaled[:, 10], y=Y_pred_rescaled[:, 10],
                bins=100, pmax=0.9, ax=axes[2, i], cmap="inferno", cbar=True
            )
            axes[2, i].set_title('Actual vs Predicted Conductivity', fontsize=12)
            axes[2, i].set_xlabel('Actual Conductivity (S/m)', fontsize=10)
            axes[2, i].set_ylabel('Predicted Conductivity (S/m)', fontsize=10)
            axes[2, i].set_facecolor('black')

            # Add y = x line for reference
            min_val = min(min(Y_test_rescaled[:, 10]), min(Y_pred_rescaled[:, 10]))
            max_val = max(max(Y_test_rescaled[:, 10]), max(Y_pred_rescaled[:, 10]))
            axes[2, i].plot([min_val, max_val], [min_val, max_val], 'g--', linewidth=1, label=r'$y = x$')
            axes[2, i].legend()
        else:  # Hide unused subplots in the bottom row
            fig.delaxes(axes[2, i])

    plt.tight_layout()
    plt.show()



import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from sklearn.neighbors import NearestNeighbors
import matplotlib.colors as mcolors

def X_plot_predictions_vs_actual(X_test_rescaled, X_pred_rescaled):
    """
    Plot observables recomputed from predictions with density-colored scatter
    using approximate KDE from a random subset with NN interpolation.

    Input:
    - X_test_rescaled: Rescaled test input data
    - X_pred_rescaled: Rescaled predicted values

    Output:
    - mae_X and rms_X: mean absolute error and root mean square error of the predictions
    """
    n_check = X_test_rescaled.shape[0]

    X_pred_rescaled_mask = X_pred_rescaled[:n_check, :]
    X_test_rescaled_mask = X_test_rescaled[:n_check, :]

    param_labels = ['C', 'h2', 'k2', 'phi_h2', 'phi_k2', 'A', 'phi_A', 'Rgs']
    fig, axes = plt.subplots(2, 4, figsize=(20, 6))
    fig.suptitle("Comparison of X Parameters")

    max_kde_points = 100000

    for i, label in enumerate(param_labels):
        row, col = divmod(i, 4)

        actual = X_test_rescaled_mask[:, i]
        predicted = X_pred_rescaled_mask[:, i]

  
        # Full 2D points
        xy_full = np.vstack([actual, predicted])

        # KDE on a subset + interpolate to full using NN
        if actual.shape[0] > max_kde_points:
            idxs = np.random.choice(actual.shape[0], size=max_kde_points, replace=False)
            xy_sample = xy_full[:, idxs]
            kde_sample = gaussian_kde(xy_sample)(xy_sample)

            # Nearest neighbor interpolation
            nbrs = NearestNeighbors(n_neighbors=1).fit(xy_sample.T)
            _, indices = nbrs.kneighbors(xy_full.T)
            z = kde_sample[indices.flatten()]
        else:
            z = gaussian_kde(xy_full)(xy_full)


        scatter = axes[row, col].scatter(
            actual, predicted, c=z,
            cmap='inferno', s=5, alpha=0.8, edgecolor='none'
        )

        manual_axis_limits = {
            'C': (0.26, 0.36),
            'h2': (1.1, 1.7),
            'k2': (0.2, 0.7),
            'phi_h2': (0, 7),
            'phi_k2': (0, 7),
            'A': (0.9, 1.0),
            'phi_A': (0, 7),
            'Rgs': (0, 300)
        }
        # Plot limits (use manual if available)
        plot_low, plot_high = manual_axis_limits[label]
        print(f"Using manual limits for {label}: {plot_low}, {plot_high}")

        axes[row, col].set_xlim(plot_low, plot_high)
        axes[row, col].set_ylim(plot_low, plot_high)
        axes[row, col].plot([plot_low, plot_high], [plot_low, plot_high], 'g--', linewidth=1)

        # axes[row, col].set_xlim(low, high)
        # axes[row, col].set_ylim(low, high)
        # axes[row, col].plot([low, high], [low, high], 'g--', linewidth=1)

        axes[row, col].set_xlabel(f'Actual {label}', fontsize=9)
        axes[row, col].set_ylabel(f'Predicted {label}', fontsize=9)
        axes[row, col].set_title(f'{label}', fontsize=11)
        axes[row, col].set_facecolor('black')

        # Optional colorbar
        fig.colorbar(scatter, ax=axes[row, col], fraction=0.046, pad=0.04)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

    # Compute error metrics
    mae_X = np.mean(np.abs(X_test_rescaled_mask - X_pred_rescaled_mask), axis=0)
    rms_X = np.sqrt(np.mean((X_test_rescaled_mask - X_pred_rescaled_mask) ** 2, axis=0))

    return mae_X, rms_X

# ####
# import numpy as np
# import matplotlib.pyplot as plt
# from matplotlib import colors

# def X_plot_predictions_vs_actual(X_test_rescaled, X_pred_rescaled):
#     """
#     Plot observables recomputed from predictions with density-colored scatter
#     using approximate density from 2D histogram binning.

#     Input:
#     - X_test_rescaled: Rescaled test input data
#     - X_pred_rescaled: Rescaled predicted values

#     Output:
#     - mae_X and rms_X: mean absolute error and root mean square error of the predictions
#     """
#     n_check = X_test_rescaled.shape[0]

#     X_pred_rescaled_mask = X_pred_rescaled[:n_check, :]
#     X_test_rescaled_mask = X_test_rescaled[:n_check, :]

#     param_labels = ['C', 'h2', 'k2', 'phi_h2', 'phi_k2', 'A', 'phi_A', 'Rgs']
#     fig, axes = plt.subplots(2, 4, figsize=(20, 6))
#     fig.suptitle("Comparison of X Parameters")

#     for i, label in enumerate(param_labels):
#         row, col = divmod(i, 4)

#         actual = X_test_rescaled_mask[:, i]
#         predicted = X_pred_rescaled_mask[:, i]

#         # Combine and trim percentiles
#         combined_vals = np.concatenate((actual, predicted))
#         if i == 5:
#             low, high = np.percentile(combined_vals, [1, 100])
#         else:
#             low, high = np.percentile(combined_vals, [0, 99])

#         # Create 2D histogram for density approximation
#         bins = 100
#         hist, xedges, yedges = np.histogram2d(actual, predicted, bins=bins)

#         # Get bin index for each point
#         x_bin = np.searchsorted(xedges, actual) - 1
#         y_bin = np.searchsorted(yedges, predicted) - 1

#         # Clip indices to avoid out-of-bounds
#         x_bin = np.clip(x_bin, 0, hist.shape[0] - 1)
#         y_bin = np.clip(y_bin, 0, hist.shape[1] - 1)

#         # Use histogram bin count as density color
#         z = hist[x_bin, y_bin]

#         scatter = axes[row, col].scatter(
#             actual, predicted, c=z,
#             cmap='inferno', norm=colors.LogNorm(vmin=1),
#             s=5, alpha=0.8, edgecolor='none'
#         )

#         axes[row, col].set_xlim(low, high)
#         axes[row, col].set_ylim(low, high)
#         axes[row, col].set_xlabel(f'Actual {label}', fontsize=9)
#         axes[row, col].set_ylabel(f'Predicted {label}', fontsize=9)
#         axes[row, col].set_title(f'{label}', fontsize=11)
#         axes[row, col].set_facecolor('black')
#         axes[row, col].plot([low, high], [low, high], 'g--', linewidth=1)

#         # Optional colorbar (enable if desired)
#         # fig.colorbar(scatter, ax=axes[row, col], fraction=0.046, pad=0.04)

#     plt.tight_layout(rect=[0, 0.03, 1, 0.95])
#     plt.show()

#     # Compute error metrics
#     mae_X = np.mean(np.abs(X_test_rescaled_mask - X_pred_rescaled_mask), axis=0)
#     rms_X = np.sqrt(np.mean((X_test_rescaled_mask - X_pred_rescaled_mask) ** 2, axis=0))

#     return mae_X, rms_X
###

# def X_plot_predictions_vs_actual(X_test_rescaled, X_pred_rescaled):
#     """
#     Plot observables recomputed from predictions with density-colored scatter

#     Input:
#     - X_test_rescaled: Rescaled test input data
#     - X_pred_rescaled: Rescaled predicted values

#     Output:
#     - mae_X and rms_X: mean absolute error and root mean square error of the predictions
#     """
#     n_check = X_test_rescaled.shape[0]

#     X_pred_rescaled_mask = X_pred_rescaled[:n_check, :]
#     X_test_rescaled_mask = X_test_rescaled[:n_check, :]

#     param_labels = ['C', 'h2', 'k2', 'phi_h2', 'phi_k2', 'A', 'phi_A', 'Rgs']
#     fig, axes = plt.subplots(2, 4, figsize=(20, 6))
#     fig.suptitle("Comparison of X Parameters")

#     target_pixel_size = 0.001
#     min_bins = 100
#     max_bins = 1000

#     for i, label in enumerate(param_labels):
#         row, col = divmod(i, 4)

#         actual = X_test_rescaled_mask[:, i]
#         predicted = X_pred_rescaled_mask[:, i]

#         # Combine and trim percentiles
#         combined_vals = np.concatenate((actual, predicted))
#         if i == 5:
#             low, high = np.percentile(combined_vals, [1, 100])
#         else:
#             low, high = np.percentile(combined_vals, [0, 99])

#         trimmed_range = high - low
#         bins = min(max(int(trimmed_range / target_pixel_size), min_bins), max_bins)

#         # Density color based on 2D kernel density estimate
#         xy = np.vstack([actual, predicted])
#         z = gaussian_kde(xy)(xy)

#         idx = z.argsort()
#         x_sorted, y_sorted, z_sorted = actual[idx], predicted[idx], z[idx]

#         scatter = axes[row, col].scatter(
#             x_sorted, y_sorted, c=z_sorted,
#             cmap='inferno', s=5, alpha=0.8, edgecolor='none'
#         )

#         axes[row, col].set_xlim(low, high)
#         axes[row, col].set_ylim(low, high)
#         axes[row, col].set_xlabel(f'Actual {label}', fontsize=9)
#         axes[row, col].set_ylabel(f'Predicted {label}', fontsize=9)
#         axes[row, col].set_title(f'{label}', fontsize=11)
#         axes[row, col].set_facecolor('black')
#         axes[row, col].plot([low, high], [low, high], 'g--', linewidth=1)

#         # Optional colorbar (comment out if too cluttered)
#         # fig.colorbar(scatter, ax=axes[row, col], fraction=0.046, pad=0.04)

#     plt.tight_layout(rect=[0, 0.03, 1, 0.95])
#     plt.show()

#     # Compute error metrics
#     mae_X = np.mean(np.abs(X_test_rescaled_mask - X_pred_rescaled_mask), axis=0)
#     rms_X = np.sqrt(np.mean((X_test_rescaled_mask - X_pred_rescaled_mask) ** 2, axis=0))

#     return mae_X, rms_X




from tqdm import tqdm  # Add this at the top if not already imported
# Monte Carlo dropout function with added white noise
def posterior_mcd_noise_aux(model, X_input, n_samples, noise_variances):
    """
    Perform Monte Carlo predictions with both dropout and additive white noise.
    
    Parameters:
    - model: Trained neural network model.
    - X_input: Standardized input parameters.
    - n_samples: Number of Monte Carlo samples.
    - noise_variances: Array of variances for the additive white noise for each input parameter.
    
    Returns:
    - predictions: Monte Carlo predictions with noise and dropout applied.
    """

    # Generate predictions with dropout and noise
    X_mc_noise = []
    Y_mc_noise = []

    for _ in tqdm(range(n_samples), desc="Generate predictions from x^* with added noise and MC dropout"):
    #for _ in range(n_samples):
        # Add white noise with specified variances
        noise = np.random.normal(0, np.sqrt(noise_variances), size=X_input.shape)
        noisy_input = X_input + noise
        # Make prediction with dropout
        X_mc_noise.append(noisy_input)
        Y_mc_noise.append(model(noisy_input, training=True))

    # Convert lists to arrays
    X_mc_noise = np.array(X_mc_noise)  # Convert list of noisy inputs to a NumPy array
    Y_mc_noise = np.array([pred.numpy() for pred in Y_mc_noise])  # Convert predictions to a NumPy array



    return X_mc_noise, Y_mc_noise




def X_err2std(X, err_pc = 0.01):
    """
    Computes noise variances for a given true input vector X_true, scaled using scaler_X,
    assuming relative error percentages for each parameter.

    Parameters:
    -----------
    X_true : np.ndarray
        The true input parameters (1D or 2D array of shape (n_features,) or (1, n_features))
    scaler_X : sklearn.preprocessing.StandardScaler or similar
        Scaler used to normalize X_true
    error_specifications : dict, optional
        Dictionary specifying relative errors (as fractions, e.g., 0.01 for 1%)
        Keys should include: "C_error", "h2_error", "k2_error", "A_error", "phi_error", "libration_error"

    Returns:
    --------
    X_true_std : np.ndarray
        Normalized X_true (same shape as input)
    noise_variances : np.ndarray
        Array of variances for each normalized feature
    """

    error_specifications = {
        "C_error": err_pc,
        "h2_error": err_pc,
        "k2_error": err_pc,
        "A_error": err_pc,
        "phi_error": err_pc,
        "libration_error": err_pc
    }

    noise_percentages = np.array([
        error_specifications["C_error"],
        error_specifications["h2_error"],
        error_specifications["k2_error"],
        error_specifications["phi_error"],
        error_specifications["phi_error"],
        error_specifications["A_error"],
        error_specifications["phi_error"],
        error_specifications["libration_error"]
    ])

    sigma_X = X * noise_percentages

    return sigma_X



def posterior_mcd_noise(model, X_true, Y_true, scaler_X, scaler_Y, n_samples=10000):
    """
    Filters the dataset based on provided constraints, performs Monte Carlo predictions with noise, and plots posterior distributions.

    Parameters:
    - X_true, Y_true: Input features and labels
    - constraints: Dictionary containing constraints as lambda functions
    - model: Trained model for Monte Carlo predictions
    - scaler_X, scaler_Y: Scalers for input and output data
    - n_samples: Number of Monte Carlo samples to generate (default 10,000)

    Returns:
    - X_mc_noise_rescaled, Y_mc_noise_rescaled
    """

    # Define noise specifications (1% error for all parameters)
    error_specifications = {
        "C_error": 0.01,
        "h2_error": 0.01,
        "k2_error": 0.01,
        "A_error": 0.01,
        "phi_error": 0.01,
        "libration_error": 0.01
    }
    noise_percentages = np.array([
        error_specifications["C_error"],
        error_specifications["h2_error"],
        error_specifications["k2_error"],
        error_specifications["phi_error"],
        error_specifications["phi_error"],
        error_specifications["A_error"],
        error_specifications["phi_error"],
        error_specifications["libration_error"]
    ])

    # Normalize and calculate noise variances
    X_true_std = scaler_X.transform(X_true)
    noise_variances = (X_true_std * noise_percentages) ** 2

    # Perform Monte Carlo predictions with noise
    X_mc_noise, Y_mc_noise = posterior_mcd_noise_aux(model, X_true_std, n_samples, noise_variances)

    # Calculate mean and standard deviation of Monte Carlo predictions
    # Y_mc_mean = np.mean(Y_mc_noise, axis=0)
    # Y_mc_std = np.std(Y_mc_noise, axis=0)

    # Rescale Monte Carlo predictions to original units
    Y_mc_noise_rescaled = scaler_Y.inverse_transform(Y_mc_noise.reshape(n_samples, -1))
    X_mc_noise_rescaled = scaler_X.inverse_transform(X_mc_noise.reshape(n_samples, -1))

    # Plotting posterior distributions for each layer
    layer_labels = ['Shell', 'Ocean', 'HPI', 'Mantle', 'Core']
    fig, axes = plt.subplots(3, len(layer_labels), figsize=(20, 9))
    fig.suptitle("Posterior Distributions with Monte Carlo Dropout and Additive Noise")

    # Top row: Thickness distributions
    for i, label in enumerate(layer_labels):
        sns.histplot(
            Y_mc_noise_rescaled[:, i], bins=30, ax=axes[0, i], color='skyblue', edgecolor='black'
        )
        mean_value = np.mean(Y_mc_noise_rescaled[:, i])
        axes[0, i].axvline(mean_value, color='blue', linestyle='--', linewidth=1.5, label=f'Mean: {mean_value:.2f}')
        axes[0, i].axvline(Y_true[0, i], color='black', linestyle='--', linewidth=3, label=f'True: {Y_true[0, i]:.2f}')
        axes[0, i].legend()
        axes[0, i].set_xlabel(f'{label} Rel. Thickness')
        axes[0, i].set_title(f'Posterior of {label} Thickness')

    # Middle row: Density distributions
    for i, label in enumerate(layer_labels):
        sns.histplot(
            Y_mc_noise_rescaled[:, i + len(layer_labels)], bins=30, ax=axes[1, i], color='lightcoral', edgecolor='black'
        )
        mean_value = np.mean(Y_mc_noise_rescaled[:, i + len(layer_labels)])
        axes[1, i].axvline(mean_value, color='red', linestyle='--', linewidth=1.5, label=f'Mean: {mean_value:.2f}')
        axes[1, i].axvline(Y_true[0, i + len(layer_labels)], color='black', linestyle='--', linewidth=3, label=f'True: {Y_true[0, i + len(layer_labels)]:.2f}')
        axes[1, i].legend()
        axes[1, i].set_xlabel(f'{label} Density (kg/m³)')
        axes[1, i].set_title(f'Posterior of {label} Density')

    # Bottom row: Viscosity and conductivity distributions
    for i, j in enumerate([11, 10, 12]):
        sns.histplot(
            Y_mc_noise_rescaled[:, j], bins=30, ax=axes[2, i], color='yellow', edgecolor='black'
        )
        mean_value = np.mean(Y_mc_noise_rescaled[:, j])
        axes[2, i].axvline(mean_value, color='purple', linestyle='--', linewidth=1.5, label=f'Mean: {mean_value:.2f}')
        axes[2, i].axvline(Y_true[0, j], color='black', linestyle='--', linewidth=3, label=f'True: {Y_true[0, j]:.2f}')
        axes[2, i].legend()
        axes[2, i].set_xlabel(f'{["Viscosity", "Conductivity", "Viscosity"][i]}')
        axes[2, i].set_title(f'Posterior of {["Viscosity", "Conductivity", "Viscosity"][i]}')

    # Remove unused axes if layer labels exceed one
    for i in range(3, len(layer_labels)):
        fig.delaxes(axes[2, i])

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

    
    #X_mean, Y_mc_noise_rescaled = generate_planet_data(1, Y_mc_noise_rescaled)

    return X_mc_noise_rescaled, Y_mc_noise_rescaled



def compute_mass_radius_err(Y_pred_rescaled):

    # Constants
    R_tot = 2631.2e3   # Planet radius in meters
    M_tot = 1.482e23   # Total mass in 10^23 kg

    # Enable LaTeX rendering for text
    plt.rcParams['text.usetex'] = True
    plt.rcParams['font.size'] = 10


    # Number of layers and labels
    n_layers = 5

    # Functions
    def calculate_mass(thicknesses, densities, R_planet):
        thickR = np.array(thicknesses) * R_planet
        radii_outer = np.zeros(len(thicknesses) + 1)
        radii_outer[0] = R_planet

        for i in range(1, len(thicknesses) + 1):
            radii_outer[i] = radii_outer[i - 1] - thickR[i - 1]

        masses = [
            densities[i] * (4 / 3) * np.pi * (radii_outer[i]**3 - radii_outer[i + 1]**3) * 1e-23
            for i in range(len(thicknesses))
        ]
        return np.sum(masses)

    def calculate_rnd(thicknesses):
        return np.sum(thicknesses)

    # Mock Data (Replace with your actual data)
    predicted_masses = [
        calculate_mass(Y_pred_rescaled[i, :n_layers], Y_pred_rescaled[i, n_layers:], R_tot)
        for i in range(len(Y_pred_rescaled))
    ]
    predicted_rnd = [calculate_rnd(Y_pred_rescaled[i, :n_layers]) for i in range(len(Y_pred_rescaled))]

    actual_masses = [M_tot * 1e-23] * len(Y_pred_rescaled)
    actual_rnd = [1 for _ in range(len(Y_pred_rescaled))]

    # Relative (absolute) Errors
    relative_error_mass = [
        abs((predicted_masses[i] - actual_masses[i]) / actual_masses[i])
        for i in range(len(actual_masses))
    ]
    relative_error_rnd = [
        abs((predicted_rnd[i] - actual_rnd[i]) / actual_rnd[i])
        for i in range(len(actual_rnd))
    ]

    # Mean Absolute Errors (MAE)
    #mae_mass = np.mean([abs(predicted_masses[i] - actual_masses[i]) for i in range(len(actual_masses))])
    #mae_rnd = np.mean([abs(predicted_rnd[i] - actual_rnd[i]) for i in range(len(actual_rnd))])

    # Root Mean Square Errors (RMS)
    #rms_mass = np.sqrt(np.mean((np.array(predicted_masses) - np.array(actual_masses))**2))
    #rms_rnd = np.sqrt(np.mean((np.array(predicted_rnd) - np.array(actual_rnd))**2))


    # Return the relative error values for further use  # mae_mass, mae_rnd, rms_mass, rms_rnd
    return  relative_error_mass, relative_error_rnd




def print_error_tables(mae_test, rms_test, mae_X, rms_X, relative_error_mass, relative_error_rnd, X_true, unit_Y=None, unit_X=None):

    param_labels = ['$C$', '$h_2$', '$k_2$', '$\phi_{h_2}$', '$\phi_{k_2}$', '$A$', '$\phi_{A}$', '$L_{\mathrm{s}}$']

    # Feature labels
    features = [
        r"$d_\mathrm{s}$",     r"$d_\mathrm{o}$",    r"$d_\mathrm{i}$",    r"$d_\mathrm{m}$",    r"$d_\mathrm{c}$",    # Thickness
        r"$\rho_\mathrm{s}$",  r"$\rho_\mathrm{o}$", r"$\rho_\mathrm{i}$", r"$\rho_\mathrm{m}$", r"$\rho_\mathrm{c}$", # Density
        r"$\sigma_\mathrm{o}$",  # Conductivity
        r"$\eta_\mathrm{s}$", r"$\eta_\mathrm{i}$"  # Viscosity
    ]


    # Default units if not provided
    if unit_Y is None:
        unit_Y = ["km", "km", "km", "km", "km", "kg/m³", "kg/m³", "kg/m³", "kg/m³", "kg/m³", "S/m", "log_{10} Pa s", "log_{10} Pa s"]
    if unit_X is None:
        unit_X = ["-", "-", "-", "deg", "deg", "-", "deg", "m"]
    
    ########## Table: Y Vector - MAE and RMS Errors ##########
    data_Y = [[label, f"{mae:.4f}", f"{rms:.4f}", unit] for label, mae, rms, unit in zip(features, mae_test, rms_test, unit_Y)]
    
    print("Y Vector - Mean Absolute Errors (MAE) and Root Mean Square Errors (RMS):")
    print(tabulate(data_Y, headers=["Feature", "MAE", "RMS", "Unit"], tablefmt="grid"))
    
    print("\n" + "="*50 + "\n")

    ########## Table: X Vector - MAE and RMS Errors ##########
    data_X = [[label, f"{error_mae:.4f}", f"{error_rms:.4f}", unit] for label, error_mae, error_rms, unit in zip(param_labels, mae_X, rms_X, unit_X)]
    
    print("X Vector - Mean Absolute Errors (MAE) and Root Mean Square Errors (RMS):")
    print(tabulate(data_X, headers=["Parameter", "MAE", "RMS", "Unit"], tablefmt="grid"))
    
    print("\n" + "="*50 + "\n")

    ######## Table: Average and Maximum Relative Errors in mass and radius ########
    data_Z = [
        ["$M_{\mathrm{G}}$, total mass", f"{np.mean(relative_error_mass):.4e}", f"{np.max(relative_error_mass):.4e}", "-"],
        ["$R_{\mathrm{G}}$, radius (nd)", f"{np.mean(relative_error_rnd):.4e}", f"{np.max(relative_error_rnd):.4e}", "-"]
    ]
    
    print("Relative Errors in Total Mass and Radius:")
    print(tabulate(data_Z, headers=["Metric", "Mean Rel. Error", "Max Rel. Error", "Units"], tablefmt="grid"))
    
    print("\n" + "="*50 + "\n")

    ###### TABLE 3: x^* VALUES ######
    # Define the data
    data_true  = [[label, f"{x:.4e}", unit] for label, x, unit in zip(param_labels, X_true[0,:], unit_X)]

    print("X_true values (structured):")
    print(tabulate(data_true, headers=["Parameter", "Value", "Unit"], tablefmt="grid"))
    
    print("\n" + "="*50 + "\n")  # Adds a horizontal separator

    # Example of usage
    # print_error_tables(mae_test, rms_test, param_labels, mae_X, rms_X, relative_error_mass, relative_error_rnd, X_true)





# Save to MATLAB
# too many inputs?
def save_to_matlab(X, Y, Y_test_rescaled, Y_pred_rescaled, Y_mc_noise_rescaled, X_true, Y_true, X_mc_noise_rescaled, X_pred_rescaled, X_test_rescaled, matlab_subfolder, sample_tag, save_dataset_mat = True):
    n_input_features = X.shape[1]
    n_out_features = Y.shape[1]
    n_layers = 5
    layer_labels = ['Shell', 'Ocean', 'HPI', 'Mantle', 'Core']

    # Save feature data to .mat file for MATLAB, after filtering
    if save_dataset_mat:
        input_feature_data = {f'input_feature_{i+1}': X[:, i] for i in range(n_input_features)}
        input_feature_filename = f'input_feature_distributions_{sample_tag}.mat'
        savemat(os.path.join(matlab_subfolder, input_feature_filename), input_feature_data)
        #savemat(os.path.join(matlab_subfolder, 'input_feature_distributions_Andrade.mat'), input_feature_data)

        output_feature_data = {f'output_feature_{i+1}': Y[:, i] for i in range(n_out_features)}
        output_feature_filename = f'output_feature_distributions_{sample_tag}.mat'
        savemat(os.path.join(matlab_subfolder, output_feature_filename), output_feature_data)
        #savemat(os.path.join(matlab_subfolder, 'output_feature_distributions_Andrade.mat'), output_feature_data)

    # # Save training history if necessary
    # if train_again:
    #     training_loss = history.history['loss']
    #     validation_loss = history.history['val_loss']
        
    #     data_dict = {
    #         'Training_Loss': training_loss,
    #         'Validation_Loss': validation_loss
    #     }

    #     # Save training history to a MAT file
    #     savemat(os.path.join(matlab_subfolder, 'training_history_data_Andrade.mat'), data_dict)

    # Prepare data dictionary for layer data
    data_dict = {
        **{f'Actual_{label}_Thickness': Y_test_rescaled[:, i] for i, label in enumerate(layer_labels)},
        **{f'Predicted_{label}_Thickness': Y_pred_rescaled[:, i] for i, label in enumerate(layer_labels)},
        **{f'Actual_{label}_Density': Y_test_rescaled[:, i + n_layers] for i, label in enumerate(layer_labels)},
        **{f'Predicted_{label}_Density': Y_pred_rescaled[:, i + n_layers] for i, label in enumerate(layer_labels)},
        **{f'Predicted_Viscosity_hpi': Y_pred_rescaled[:, 2*n_layers+2]},
        **{f'Actual_Viscosity_hpi': Y_test_rescaled[:, 2*n_layers+2]},
        **{f'Predicted_Viscosity_shell': Y_pred_rescaled[:, 2*n_layers+1]},
        **{f'Actual_Viscosity_shell': Y_test_rescaled[:, 2*n_layers+1]},
        **{f'Predicted_Conductivity': Y_pred_rescaled[:, 2*n_layers]},
        **{f'Actual_Conductivity': Y_test_rescaled[:, 2*n_layers]},
        **{f'{label}_Thickness_Posterior': Y_mc_noise_rescaled[:, i] for i, label in enumerate(layer_labels)},
        **{f'{label}_Density_Posterior': Y_mc_noise_rescaled[:, i + n_layers] for i, label in enumerate(layer_labels)},
        **{f'Conductivity_Posterior': Y_mc_noise_rescaled[:, 2*n_layers]},
        **{f'Viscosity_shell_Posterior': Y_mc_noise_rescaled[:, 2*n_layers+1]},
        **{f'Viscosity_hpi_Posterior': Y_mc_noise_rescaled[:, 2*n_layers+2]},
        **{f'True_X': X_true[:, :]},
        **{f'True_Y': Y_true[:, :]},
        #**{f'Mean_X_inferred': X_mean[:, :]},
        **{f'True_X_noise': X_mc_noise_rescaled[:, :]},
        **{f'Pred_X': X_pred_rescaled[:, :]},
        **{f'Test_X': X_test_rescaled[:, :]},
    }

    # Save layer data to MAT file
    dict_file_name = f'layer_data_{sample_tag}.mat'
    savemat(os.path.join(matlab_subfolder, dict_file_name), data_dict)
    #savemat(os.path.join(matlab_subfolder, 'layer_data_Andrade.mat'), data_dict)



# Train or load the model (Neural Network)
def train_or_load_model(X, Y,
                        model_path,
                        train_again=True,
                        num_nodes=128,
                        dropout_rate=0.02,
                        lr=0.001,
                        lr_factor=0.1,
                        pes=10,
                        plr=5,
                        bs=256,
                        af_hidden='relu',
                        af_out='linear',
                        lf='mse',
                        wd=1e-4,
                        epochs=10):

    # Constants
    R_tot = 2631.2e3  # Planet radius in meters
    M_tot = 1.482e23  # Total mass in 10^23 kg

    # Standardize input features and target values
    scaler_X = StandardScaler()
    scaler_Y = StandardScaler()

    X_std = scaler_X.fit_transform(X)
    Y_std = scaler_Y.fit_transform(Y)

    X_train_std, X_test_std, Y_train_std, Y_test_std = train_test_split(X_std, Y_std, test_size=0.2, random_state=42)

    if train_again:
        ki_relu = HeUniform()

        model = Sequential([
            Input(shape=(X_train_std.shape[1],)),
            Dense(num_nodes, activation=af_hidden, kernel_initializer=ki_relu),
            Dropout(dropout_rate),
            Dense(num_nodes, activation=af_hidden, kernel_initializer=ki_relu),
            Dropout(dropout_rate),
            Dense(num_nodes, activation=af_hidden, kernel_initializer=ki_relu),
            Dropout(dropout_rate),
            Dense(num_nodes, activation=af_hidden, kernel_initializer=ki_relu),
            Dropout(dropout_rate),
            Dense(Y_train_std.shape[1], activation=af_out)
        ])

        # Output weights for custom loss (adjust if needed)
        output_weights = tf.constant([1.0]*Y.shape[1], dtype=tf.float32)

        def weighted_mse(y_true, y_pred):
            squared_error = tf.square(y_true - y_pred)
            weighted_error = squared_error * output_weights
            return tf.reduce_mean(weighted_error)

        loss_function = weighted_mse if lf == 'weighted_mse' else lf

        model.compile(optimizer=tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=wd),
                      loss=loss_function, metrics=['mae'])

        early_stopping = EarlyStopping(monitor='val_loss', patience=pes, min_delta=0.01, restore_best_weights=True)
        reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=lr_factor, patience=plr, min_lr=1e-6, verbose=1)

        history = model.fit(X_train_std, Y_train_std,
                            epochs=epochs,
                            validation_data=(X_test_std, Y_test_std),
                            batch_size=bs,
                            verbose=1,
                            callbacks=[early_stopping, reduce_lr])

        # Plot training history
        plt.style.use('default')
        plt.rcParams['text.usetex'] = True
        plt.rcParams['font.size'] = 10

        plt.figure(figsize=(6, 5))
        plt.plot(history.history['loss'], label='Training')
        plt.plot(history.history['val_loss'], label='Validation')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training History')
        plt.legend()
        plt.grid()
        plt.show()

        model.save(model_path)
        print(f"Model saved to {model_path}")
    else:
        model = load_model(model_path)
        print("Model loaded successfully.")

    # Predict and rescale
    Y_pred_std = model.predict(X_test_std)
    Y_pred_rescaled = scaler_Y.inverse_transform(Y_pred_std)
    Y_test_rescaled = scaler_Y.inverse_transform(Y_test_std)
    X_test_rescaled = scaler_X.inverse_transform(X_test_std)

    # Y_train_pred = model.predict(X_train_std)
    # Y_train_rescaled = scaler_Y.inverse_transform(Y_train_std)
    # X_train_rescaled = scaler_X.inverse_transform(X_train_std)

    # Compute mean and absolute errors in the predicted vs true values for the test (validation) dataset
    # This rescaling is needed to have the errors in km for the thicknesses instead of rel. radii
    rescale_factors = np.array([R_tot/1e3]*5 + [1]*8)

    def compute_feature_errors(y_true, y_pred):
        rms = np.sqrt(np.mean(((y_true - y_pred) * rescale_factors) ** 2, axis=0))
        mae = np.mean(np.abs((y_true - y_pred) * rescale_factors), axis=0)
        return rms, mae

    rms_test, mae_test = compute_feature_errors(Y_test_rescaled, Y_pred_rescaled)


    # return model, history, {
    #     "rms_test": rms_test,
    #     "mae_test": mae_test,
    #     "features": features,
    #     "X_test_rescaled": X_test_rescaled,
    #     "Y_test_rescaled": Y_test_rescaled,
    #     "Y_pred_rescaled": Y_pred_rescaled
    # }

    return model, X_test_rescaled, Y_test_rescaled, Y_pred_rescaled, scaler_X, scaler_Y, rms_test, mae_test



def plot_hyperparameter_search(results, show_heatmap=True):
    """
    Analyze and visualize model tuning results.

    Parameters:
    - results: list of dicts with keys 'num_nodes', 'dropout_rate', 'mae_std_scalar', 'rms_std_scalar'
    - show_heatmap: bool, whether to display the RMS heatmap

    Returns:
    - df_sorted: DataFrame of results sorted by RMS
    - best: dict, best configuration (with lowest RMS)

    Usage:
    - best_num_nodes, best_dropout_rate = plot_hyperparameter_search(results)

    """
    # Convert to DataFrame
    df_results = pd.DataFrame(results)

    # Sort by RMS
    df_sorted = df_results.sort_values(by='rms_std_scalar')
    best = df_sorted.iloc[0]

    best_num_nodes = int(best['num_nodes']) # care this dumb thing converts int into float
    best_dropout_rate  = best['dropout_rate']

    # 🖨️ Pretty print
    print("\nAll results (sorted by RMS):")
    print(df_sorted.to_string(index=False, formatters={
        'mae_std_scalar': '{:.5f}'.format,
        'rms_std_scalar': '{:.5f}'.format
    }))

    print("\n✅ Best config:")
    print(f"  - Nodes        : {best['num_nodes']}")
    print(f"  - Dropout rate : {best['dropout_rate']}")
    print(f"  - MAE          : {best['mae_std_scalar']:.5f}")
    print(f"  - RMS          : {best['rms_std_scalar']:.5f}")

    # 📊 Heatmap
    if show_heatmap:
        pivot = df_results.pivot(index='dropout_rate', columns='num_nodes', values='rms_std_scalar')
        plt.figure(figsize=(8, 5))
        sns.heatmap(pivot, annot=True, fmt=".4f", cmap="YlGnBu", cbar_kws={'label': 'RMS'})
        plt.title("RMS vs Num Nodes and Dropout Rate")
        plt.xlabel("Num Nodes")
        plt.ylabel("Dropout Rate")
        plt.tight_layout()
        plt.show()


    return best_num_nodes, best_dropout_rate


### Referee pt.1 stuff

def modify_core_mantle(Y):
    '''
    For each sample of the input internal structure the core and mantle densities and thicknesses
    are replaced with uniformly distributed ones subject to  total mass adn radius contrainst.
    Then the correspondinf obeservables are computed. (to answer referee point 1)
    '''
    num_samples = len(Y[:, 0])

    # Copy Y into Y_new
    Y_new = Y.copy()
    
    h2s, k2s, C_shells, C_tots, phi_h2s, phi_k2s = [], [], [], [], [], []
    As, phi_As, Rgs_shell = [], [], []

    R_tot = 2631.2e3   # meters
    M_tot = 1.482e23   # kg
    ecc = 0.0013
    period_jupiter = 9.9258 * 3600  # seconds

    #for i in range(num_samples):
    for i in tqdm(range(num_samples), desc="Resampling core and mantle distributions"):
        
        # Print progress
        # if i % 10 == 0 or i == num_samples - 1:
        #     progress = int((i + 1) / num_samples * 50)
        #     bar = f"[{'#' * progress}{'.' * (50 - progress)}] {i + 1}/{num_samples} samples"
        #     print(bar, end="\r")

        while True:

            # Unpack original parameters
            d_frac_shell  = Y_new[i, 0]
            d_frac_ocean  = Y_new[i, 1]
            d_frac_hpi    = Y_new[i, 2]
            rho_shell     = Y_new[i, 5]
            rho_ocean     = Y_new[i, 6]
            rho_hpi       = Y_new[i, 7]
            sigma         = Y_new[i,10]
            log_eta_s     = Y_new[i,11]
            log_eta_hpi   = Y_new[i,12]


            # Compute remaining thickness available for mantle + core
            d_frac_fixed = d_frac_shell + d_frac_ocean + d_frac_hpi
            remaining_thickness = 1.0 - d_frac_fixed

            # Sample new thickness fractions (mantle + core)
            d_frac_mantle = np.random.uniform(0, remaining_thickness) 
            d_frac_core = remaining_thickness - d_frac_mantle

            # Save new thicknesses values
            Y_new[i, 3] = d_frac_mantle
            Y_new[i, 4] = d_frac_core
            

            # Compute radii
            d_shell  = d_frac_shell * R_tot
            d_ocean  = d_frac_ocean * R_tot
            d_hpi    = d_frac_hpi * R_tot
            d_mantle = d_frac_mantle * R_tot
            d_core   = d_frac_core * R_tot

            R_shell  = R_tot
            R_ocean  = R_shell - d_shell
            R_hpi    = R_ocean - d_ocean
            R_mantle = R_hpi - d_hpi
            R_core   = d_core

            R_frac_shell  = 1.0
            R_frac_ocean  = R_frac_shell - d_frac_shell
            R_frac_hpi    = R_frac_ocean - d_frac_ocean
            R_frac_mantle = R_frac_hpi - d_frac_hpi
            R_frac_core   = d_frac_core


            # Sample the density of the core
            rho_core =   np.random.uniform(5000,8000)

            # Compute "frac" masses i.e., masses divided by R^3, since fractional radii are used
            m_frac_shell = compute_layer_mass(rho_shell, R_frac_shell, R_frac_ocean)
            m_frac_ocean = compute_layer_mass(rho_ocean, R_frac_ocean, R_frac_hpi)
            m_frac_hpi   = compute_layer_mass(rho_hpi,   R_frac_hpi,   R_frac_mantle)
            m_frac_core  = compute_layer_mass(rho_core,  R_frac_core, 0)


            curr_frac_mass = (m_frac_core + m_frac_shell + m_frac_ocean + m_frac_hpi ) 
            m_frac_mantle = (M_tot/R_tot**3) - curr_frac_mass

            # Compute the mantle density given its mass and volume
            volum_mantle = compute_layer_volume(R_frac_mantle, R_frac_core)
            rho_mantle = m_frac_mantle / volum_mantle
            
            
            min_rho_mantle = 2500
            #max_rho_mantle = 5000
            if d_frac_mantle >= 0 and rho_mantle >= rho_hpi and rho_mantle <= rho_core and rho_mantle >=min_rho_mantle:
                break

        # Save new density values 
        Y_new[i, 8] = rho_mantle
        Y_new[i, 9] = rho_core

        # Compute observables
        I_frac_shell  = compute_layer_moi(rho_shell,  R_frac_shell,  R_frac_ocean)
        I_frac_ocean  = compute_layer_moi(rho_ocean,  R_frac_ocean,  R_frac_hpi)
        I_frac_hpi    = compute_layer_moi(rho_hpi,    R_frac_hpi,    R_frac_mantle)
        I_frac_mantle = compute_layer_moi(rho_mantle, R_frac_mantle, R_frac_core)
        I_frac_core   = compute_layer_moi(rho_core,   R_frac_core,   0.0)

        C_tot_nd = (I_frac_core + I_frac_mantle + I_frac_hpi + I_frac_ocean + I_frac_shell) * R_tot**3 / M_tot
        C_tots.append(C_tot_nd)

        eta_s = 10 ** log_eta_s
        eta_hpi = 10 ** log_eta_hpi

        h2, k2, Im_h2, Im_k2 = compute_love_numbers_pyalma3(
            R_shell, rho_shell, R_ocean, rho_ocean, R_hpi, rho_hpi,
            R_mantle, rho_mantle, R_core, rho_core, eta_s, eta_hpi)

        h2s.append(h2)
        k2s.append(k2)
        phi_h2s.append(np.degrees(-np.arctan(Im_h2 / h2)))
        phi_k2s.append(np.degrees(-np.arctan(Im_k2 / k2)))

        A, phi_A = compute_inductive_response(R_shell, d_shell, d_ocean, sigma, period_jupiter) 
        As.append(A)
        phi_As.append(phi_A)

        a, b, c = 2635057, 2633699, 2633245
        alpha_shell = ((a + b) / 2 - c) / ((a + b) / 2)
        beta_shell = (a - b) / a
        alpha_ocean = alpha_shell
        beta_ocean = beta_shell

        C_shell = compute_layer_moi(rho_shell, R_shell, R_ocean, alpha_shell, alpha_ocean)
        num_gs = -6.0 * ecc * (8.0 * np.pi / 15.0 * (rho_shell * beta_shell * R_shell**5 + (rho_ocean - rho_shell) * beta_ocean * R_ocean**5))
        g_shell = num_gs / C_shell
        Rgs_shell.append(np.abs(R_tot * g_shell))

    X_new = np.column_stack((C_tots, h2s, k2s, phi_h2s, phi_k2s, As, phi_As, Rgs_shell))


    return X_new, Y_new



def modify_core_mantle_multi(Y, num_workers=1):
    '''
    Calls modify_core_mantle n times and concatenates the results to generate
    a longer distribution. The input Y is assumed to contain samples to process
    in each call. The same input is used for simplicity, but can be randomized.

    Parameters:
        Y : ndarray
            The input sample array (will be used as a base each iteration).
        n : int
            Number of times modify_core_mantle is called.

    Returns:
        X_combined : ndarray
            Combined output observables from all n calls.
        Y_combined : ndarray
            Combined internal structure arrays from all n calls.
    '''
    X_all = []
    Y_all = []

    #print(f"\nGenerate the 'referee' distribution by replacing the core and mantle with new samples.")


    for i in range(num_workers):
        #print(f"\nIteration {i+1}/{num_workers}")
        X_new, Y_new = modify_core_mantle(Y)
        X_all.append(X_new)
        Y_all.append(Y_new)

    X_combined = np.vstack(X_all)
    Y_combined = np.vstack(Y_all)

    return X_combined, Y_combined



def modify_core_mantle_parallel(Y, num_workers=10):
    # Just run the same function multiple times in parallel
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        results = list(executor.map(modify_core_mantle, [Y] * num_workers))

    # Combine the results
    X_combined = np.vstack([res[0] for res in results])
    Y_combined = np.vstack([res[1] for res in results])

    return X_combined, Y_combined


def filter_referee_matches(X_mc_referee_rescaled, Y_mc_referee_rescaled, X_true, sigma_level=3):
    """
    Filters Y_mc_referee_rescaled to retain only samples where each feature lies within the
    mean ± sigma_level * std bounds of the X_mc_noise_rescaled distribution.

    Parameters:
    -----------
    X_mc_referee_rescaled : np.ndarray
        Input features corresponding to Y_mc_referee_rescaled (N_referee, n_features)
    Y_mc_referee_rescaled : np.ndarray
        Referee distribution to filter (N_referee, n_features)
    X_mc_noise_rescaled : np.ndarray
        Distribution of the input observables = x^* + noise, used to define the bounds (N_noise, n_features)
    Y_mc_noise_rescaled : np.ndarray
        Output values corresponding to X_mc_noise_rescaled (unused here but kept for consistency)
    sigma_level : float
        Number of standard deviations for the filtering interval (default: 3)

    Returns:
    --------
    X_mc_referee_rescaled_match : np.ndarray
        Filtered input features corresponding to matched outputs
    Y_mc_referee_rescaled_match : np.ndarray
        Filtered referee outputs within bounds
    """
    
    # Compute mean and std dev for each feature
    sigma_X = X_err2std(X_true, err_pc = 0.01)
    
    # Define bounds using mean ± sigma_level * std
    lower_bounds = X_true - sigma_level * sigma_X
    upper_bounds = X_true + sigma_level * sigma_X

    # Limit filtering to a specific number of features (if needed)
    mask = np.all((X_mc_referee_rescaled >= lower_bounds) &
                  (X_mc_referee_rescaled <= upper_bounds), axis=1)
    
    X_mc_referee_rescaled_match = X_mc_referee_rescaled[mask]
    Y_mc_referee_rescaled_match = Y_mc_referee_rescaled[mask]

    return X_mc_referee_rescaled_match, Y_mc_referee_rescaled_match




def compare_distributions_referee(X_filtered, Y_filtered, X_reference, Y_reference, labels=None):
    """
    Compare distributions via overlaid histograms (Filtered vs Reference),
    and print the value ranges in tabular format.
    """
    R_tot = 2631.2e3  # Ganymede radius in meters
    n_features = Y_reference.shape[1]
    layer_labels = labels if labels else ['Shell', 'Ocean', 'HPI', 'Mantle', 'Core']

    def range_str(arr):
        return f"[{np.min(arr):.2f}, {np.max(arr):.2f}]"

    def range_str_km(arr):
        return f"[{np.min(arr)*R_tot/1e3:.2f}, {np.max(arr)*R_tot/1e3:.2f}]"

    # === Plotting Part ===
    fig, axes = plt.subplots(3, len(layer_labels), figsize=(20, 9))
    fig.suptitle("Referee pt.1: Compare Distributions via Overlaid Histograms")

    # Top row: Thickness distributions
    for i, label in enumerate(layer_labels):
        sns.histplot(
            Y_reference[:, i], bins=30, ax=axes[0, i], color='skyblue', edgecolor='black', alpha=0.5, label='x* + noise', stat='density'
        )
        sns.histplot(
            Y_filtered[:, i], bins=30, ax=axes[0, i], color='orange', edgecolor='black', alpha=0.5, label='Filtered Referee', stat='density'
        )
        axes[0, i].set_title(f'{label} Thickness')
        axes[0, i].legend()

    # Middle row: Density distributions
    for i, label in enumerate(layer_labels):
        idx = i + len(layer_labels)
        if idx >= n_features:
            axes[1, i].axis('off')
            continue
        sns.histplot(
            Y_reference[:, idx], bins=30, ax=axes[1, i], color='lightcoral', edgecolor='black', alpha=0.5, label='x* + noise', stat='density'
        )
        sns.histplot(
            Y_filtered[:, idx], bins=30, ax=axes[1, i], color='seagreen', edgecolor='black', alpha=0.5, label='Filtered Referee', stat='density'
        )
        axes[1, i].set_title(f'{label} Density')
        axes[1, i].legend()

    # Bottom row: Extra features
    feature_names = ['Viscosity', 'Conductivity', 'Viscosity']
    feature_indices = [11, 10, 12]
    for i, (j, name) in enumerate(zip(feature_indices, feature_names)):
        if j >= n_features:
            axes[2, i].axis('off')
            continue
        sns.histplot(
            Y_reference[:, j], bins=30, ax=axes[2, i], color='lightgrey', edgecolor='black', alpha=0.5, label='x* + noise', stat='density'
        )
        sns.histplot(
            Y_filtered[:, j], bins=30, ax=axes[2, i], color='mediumslateblue', edgecolor='black', alpha=0.5, label='Filtered Referee', stat='density'
        )
        axes[2, i].set_title(f'{name}')
        axes[2, i].legend()

    for i in range(len(layer_labels), axes.shape[1]):
        for row in axes:
            row[i].axis('off')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()



    # === X Input Distributions ===
    input_feature_labels = [r'$C/MR^2$', r'$h_2$', r'$k_2$', r'$\phi_{h_2}$ (deg)', r'$\phi_{k_2}$ (deg)', 
                            r'$A$ (nT)', r'$\phi_A$ (deg)', r'$Rg_\mathrm{shell}$ (m)']

    fig2, axes2 = plt.subplots(2, 5, figsize=(20, 6))
    fig2.suptitle("Comparison of Input Observables Distributions", fontsize=16)

    for i in range(8):
        row = 0 if i < 5 else 1
        col = i if i < 5 else i - 5
        ax = axes2[row, col]
        sns.histplot(X_reference[:, i], bins=30, ax=ax, color='darkgray', edgecolor='black', alpha=0.5, label='Noisy Input', stat='density')
        sns.histplot(X_filtered[:, i], bins=30, ax=ax, color='dodgerblue', edgecolor='black', alpha=0.5, label='Filtered Input', stat='density')
        ax.set_title(input_feature_labels[i])
        ax.legend()

    for j in range(3, 5):
        axes2[1, j].axis('off')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()



    # TABLES
    # === Y Output Feature Ranges ===
    y_labels = layer_labels + [f"{l} Density" for l in layer_labels] + feature_names
    y_indices = list(range(len(layer_labels))) + list(range(len(layer_labels), 2 * len(layer_labels))) + feature_indices

    y_ranges = pd.DataFrame({
        'Feature': y_labels,
        'Y_match': [range_str(Y_filtered[:, i]) for i in y_indices],
        'Y_predicted': [range_str(Y_reference[:, i]) for i in y_indices],
    })

    print("\n=== Y (Output) Feature Ranges ===")
    print(y_ranges.to_string(index=False))

    # === X Input Feature Ranges ===
    x_ranges = pd.DataFrame({
        'Feature': input_feature_labels,
        'Y_match': [range_str(X_filtered[:, i]) for i in range(8)],
        'Y_predicted': [range_str(X_reference[:, i]) for i in range(8)],
    })

    print("\n=== X (Input) Feature Ranges ===")
    print(x_ranges.to_string(index=False))

    # === Additional Table: Mantle & Core in km and Density in kg/m³ ===
    mantle_idx = 3
    core_idx = 4
    mantle_rho_idx = 8
    core_rho_idx = 9

    extra_table = pd.DataFrame({
        'Feature': ['Mantle Thickness [km]', 'Core Thickness [km]', 'Mantle Density [kg/m³]', 'Core Density [kg/m³]'],
        'Y_match': [
            range_str(Y_filtered[:, mantle_idx] *R_tot/ 1e3),
            range_str(Y_filtered[:, core_idx] *R_tot/ 1e3),
            range_str(Y_filtered[:, mantle_rho_idx]),
            range_str(Y_filtered[:, core_rho_idx]),
        ],
        'Y_pred': [
            range_str(Y_reference[:, mantle_idx] *R_tot/ 1e3),
            range_str(Y_reference[:, core_idx]*R_tot / 1e3),
            range_str(Y_reference[:, mantle_rho_idx]),
            range_str(Y_reference[:, core_rho_idx]),
        ]
    })

    print("\n=== Mantle and Core Thickness/Density Summary ===")
    print(extra_table.to_string(index=False))

    # === Sum of all internal layers ===
    thickness_indices = list(range(len(layer_labels)))  # [0, 1, 2, 3, 4]
    total_thickness_filtered = np.sum(Y_filtered[:, thickness_indices], axis=1)
    total_thickness_reference = np.sum(Y_reference[:, thickness_indices], axis=1)

    print("\n=== Total Thickness Sum of All Layers ===")
    print(f"Y_match Total Thickness Range: [{total_thickness_filtered.min()*R_tot/1e3:.2f}, {total_thickness_filtered.max()*R_tot/1e3:.2f}] km")
    print(f"Y_predicted Total Thickness Range: [{total_thickness_reference.min()*R_tot/1e3:.2f}, {total_thickness_reference.max()*R_tot/1e3:.2f}] km")




# def compare_distributions_referee(X_filtered, Y_filtered, X_reference, Y_reference, labels=None):
#     """
#     Compare distributions via overlaid histograms (Filtered vs Reference),
#     and print the value ranges in tabular format.
#     """
#     R_tot = 2631.2e3  # Ganymede radius in meters
#     n_features = Y_reference.shape[1]
#     layer_labels = labels if labels else ['Shell', 'Ocean', 'HPI', 'Mantle', 'Core']
    
#     # === Plotting Part ===
#     fig, axes = plt.subplots(3, len(layer_labels), figsize=(20, 9))
#     fig.suptitle("Referee pt.1: Compare Distributions via Overlaid Histograms")

#     # Top row: Thickness distributions
#     for i, label in enumerate(layer_labels):
#         sns.histplot(
#             Y_reference[:, i], bins=30, ax=axes[0, i], color='skyblue', edgecolor='black', alpha=0.5, label='x* + noise', stat='density'
#         )
#         sns.histplot(
#             Y_filtered[:, i], bins=30, ax=axes[0, i], color='orange', edgecolor='black', alpha=0.5, label='Filtered Referee', stat='density'
#         )
#         axes[0, i].set_title(f'{label} Thickness')
#         axes[0, i].legend()

#     # Middle row: Density distributions
#     for i, label in enumerate(layer_labels):
#         idx = i + len(layer_labels)
#         if idx >= n_features:
#             axes[1, i].axis('off')
#             continue
#         sns.histplot(
#             Y_reference[:, idx], bins=30, ax=axes[1, i], color='lightcoral', edgecolor='black', alpha=0.5, label='x* + noise', stat='density'
#         )
#         sns.histplot(
#             Y_filtered[:, idx], bins=30, ax=axes[1, i], color='seagreen', edgecolor='black', alpha=0.5, label='Filtered Referee', stat='density'
#         )
#         axes[1, i].set_title(f'{label} Density')
#         axes[1, i].legend()

#     # Bottom row: Extra features (e.g., viscosity, conductivity)
#     feature_names = ['Viscosity', 'Conductivity', 'Viscosity']
#     feature_indices = [11, 10, 12]  # Adjust as needed
#     for i, (j, name) in enumerate(zip(feature_indices, feature_names)):
#         if j >= n_features:
#             axes[2, i].axis('off')
#             continue
#         sns.histplot(
#             Y_reference[:, j], bins=30, ax=axes[2, i], color='lightgrey', edgecolor='black', alpha=0.5, label='x* + noise', stat='density'
#         )
#         sns.histplot(
#             Y_filtered[:, j], bins=30, ax=axes[2, i], color='mediumslateblue', edgecolor='black', alpha=0.5, label='Filtered Referee', stat='density'
#         )
#         axes[2, i].set_title(f'{name}')
#         axes[2, i].legend()

#     # Turn off unused subplots
#     for i in range(len(layer_labels), axes.shape[1]):
#         for row in axes:
#             row[i].axis('off')

#     plt.tight_layout(rect=[0, 0.03, 1, 0.95])
#     plt.show()

    

#     # === X (Input) Distributions ===
#     input_feature_labels = [r'$C/MR^2$', r'$h_2$', r'$k_2$', r'$\phi_{h_2}$ (deg)', r'$\phi_{k_2}$ (deg)', 
#                             r'$A$ (nT)', r'$\phi_A$ (deg)', r'$Rg_\mathrm{shell}$ (m)']

#     fig2, axes2 = plt.subplots(2, 5, figsize=(20, 6))
#     fig2.suptitle("Comparison of Input Observables Distributions", fontsize=16)

#     for i in range(8):
#         row = 0 if i < 5 else 1
#         col = i if i < 5 else i - 5
#         ax = axes2[row, col]
#         sns.histplot(X_reference[:, i], bins=30, ax=ax, color='darkgray', edgecolor='black', alpha=0.5, label='Noisy Input', stat='density')
#         sns.histplot(X_filtered[:, i], bins=30, ax=ax, color='dodgerblue', edgecolor='black', alpha=0.5, label='Filtered Input', stat='density')
#         ax.set_title(input_feature_labels[i])
#         ax.legend()

#     for j in range(3, 5):
#         axes2[1, j].axis('off')

#     plt.tight_layout(rect=[0, 0.03, 1, 0.95])
#     plt.show()

#     # TABLES
#     # === Y (Output) Feature Ranges ===
#     y_labels = layer_labels + [f"{l} Density" for l in layer_labels] + feature_names
#     y_indices = list(range(len(layer_labels))) + list(range(len(layer_labels), 2 * len(layer_labels))) + feature_indices

#     y_ranges = pd.DataFrame({
#         'Feature': y_labels,
#         'Y_match Min': [np.min(Y_filtered[:, i]) for i in y_indices],
#         'Y_match Max': [np.max(Y_filtered[:, i]) for i in y_indices],
#         'Y_pred Min': [np.min(Y_reference[:, i]) for i in y_indices],
#         'Y_pred Max': [np.max(Y_reference[:, i]) for i in y_indices],
#     })

#     print("\n=== Y (Output) Feature Ranges ===")
#     print(y_ranges.to_string(index=False))

#     # === X (Input) Feature Ranges ===
#     x_ranges = pd.DataFrame({
#         'Feature': input_feature_labels,
#         'Y_match Min': [np.min(X_filtered[:, i]) for i in range(8)],
#         'Y_match Max': [np.max(X_filtered[:, i]) for i in range(8)],
#         'Y_pred Min': [np.min(X_reference[:, i]) for i in range(8)],
#         'Y_pred Max': [np.max(X_reference[:, i]) for i in range(8)],
#     })

#     print("\n=== X (Input) Feature Ranges ===")
#     print(x_ranges.to_string(index=False))

#     # === Additional Table: Mantle & Core Thickness (in km) and Densities as Ranges ===
#     mantle_idx = 3
#     core_idx = 4
#     mantle_rho_idx = 8
#     core_rho_idx = 9

#     R_tot = 2631.2e3

#     def range_str(arr):
#         return f"[{np.min(arr):.2f}, {np.max(arr):.2f}]"

#     extra_table = pd.DataFrame({
#         'Feature': ['Mantle Thickness [km]', 'Core Thickness [km]', 'Mantle Density [kg/m³]', 'Core Density [kg/m³]'],
#         'Y_match': [
#             range_str(Y_filtered[:, mantle_idx] *R_tot/ 1e3),
#             range_str(Y_filtered[:, core_idx] *R_tot/ 1e3),
#             range_str(Y_filtered[:, mantle_rho_idx]),
#             range_str(Y_filtered[:, core_rho_idx]),
#         ],
#         'Y_pred': [
#             range_str(Y_reference[:, mantle_idx] *R_tot/ 1e3),
#             range_str(Y_reference[:, core_idx]*R_tot / 1e3),
#             range_str(Y_reference[:, mantle_rho_idx]),
#             range_str(Y_reference[:, core_rho_idx]),
#         ]
#     })

#     print("\n=== Mantle and Core Thickness/Density Summary ===")
#     print(extra_table.to_string(index=False))




### Old code

# Generate X parameters from mean predicted Y
#X_mean, Y_mc_noise_rescaled = generate_planet_data(1, Y_mc_noise_rescaled)

# fig, axes = plt.subplots(2, 4, figsize=(16, 8))
# fig.suptitle("Comparison of X Parameters")

# # Iterate through all parameters
# for i, label in enumerate(param_labels):
#     row, col = divmod(i, 4)  # Determine subplot row and column
#     # Plot histogram of X_mc_noise_rescaled
#     sns.histplot(
#         X_mc_noise_rescaled[:, i], bins=30, ax=axes[row, col], color='green', edgecolor='black'
#     )
#     # Add vertical lines for mean and true values
#     axes[row, col].axvline(
#         X_mean[0, i], color='blue', linestyle='--', linewidth=1.5, label=f'Mean inferred interior: {X_mean[0, i]:.4f}'
#     )
#     axes[row, col].axvline(
#         X_true[0, i], color='red', linestyle='-', linewidth=1.5, label=f'True: {X_true[0, i]:.4f}'
#     )
#     # Set title and legend
#     axes[row, col].set_title(label)
#     axes[row, col].legend()



# plt.tight_layout(rect=[0, 0.03, 1, 0.95])
# plt.show()


# # Print X_true in a structured and readable scientific notation format
# print("X_true values (structured):")
# print(f"  C_nd (Moment of Inertia): {C_true:.4e}")
# print(f"  h2 (Real part): {h2_true:.4e}")
# print(f"  k2 (Real part): {k2_true:.4e}")
# print(f"  φ_h2 (Phase angle, h2): {phi_h2_true:.4e} deg")
# print(f"  φ_k2 (Phase angle, k2): {phi_k2_true:.4e} deg")
# print(f"  A (Amplitude): {A_true:.4e}")
# print(f"  φ_A (Phase angle, A): {phi_A_true:.4e} deg")
# print(f"  R_gs (Libration amplitude): {Rgs_true:.4e} m")



# Visualization
# fig, axes = plt.subplots(1, 2, figsize=(6, 4))
# fig.suptitle("Predicted vs Actual Mass and Radius", fontsize=16)

# # Plot 1: Total Mass
# sns.histplot(ax=axes[0], x=actual_masses, y=predicted_masses, bins=100, pmax=0.9, cmap="inferno", cbar=True)
# axes[0].set_xlabel("Actual Total Mass (1e23 kg)")
# axes[0].set_ylabel("Predicted Total Mass (1e23 kg)")
# axes[0].set_title("Total Mass")
# axes[0].plot([min(actual_masses), max(actual_masses)], [min(actual_masses), max(actual_masses)], 'g--', label=r"$y = x$")
# axes[0].legend()

# # Plot 2: Rnd
# sns.histplot(ax=axes[1], x=actual_rnd, y=predicted_rnd, bins=100, pmax=0.9, cmap="inferno", cbar=True)
# axes[1].set_xlabel("Actual Relative Radius (Rnd)")
# axes[1].set_ylabel("Predicted Relative Radius (Rnd)")
# axes[1].set_title("Relative Radius (Rnd)")
# axes[1].plot([min(actual_rnd), max(actual_rnd)], [min(actual_rnd), max(actual_rnd)], 'g--', label=r"$y = x$")
# axes[1].legend()


# Adjust Layout
# plt.tight_layout(rect=[0, 0, 1, 0.95])
# plt.show()


# # Print the mean absolute errors and RMS errors
# print("X vector - Mean Absolute Errors (MAE) and Root Mean Square Errors (RMS):")
# for label, error_mae, error_rms in zip(param_labels, mae_X, rms_X):
#     print(f"{label}: MAE = {error_mae:.4f}, RMS = {error_rms:.4f}")

# # Plot MAE and RMS as bar charts
# x = np.arange(len(param_labels))  # Label positions
# width = 0.4  # Width of the bars

# plt.figure(figsize=(8, 4))
# plt.bar(x - width/2, mae_X, width=width, color='skyblue', edgecolor='black', label='MAE')
# plt.bar(x + width/2, rms_X, width=width, color='salmon', edgecolor='black', label='RMS')

# plt.xlabel('Parameters', fontsize=14)
# plt.ylabel('Error', fontsize=14)
# plt.title('Mean Absolute Error and Root Mean Square Error', fontsize=16)
# plt.xticks(x, param_labels, fontsize=12, rotation=20)
# plt.yticks(fontsize=12)
# plt.legend(fontsize=12)
# plt.grid(axis='y', linestyle='--', alpha=0.7)
# plt.show()



# old version
# def modify_core_mantle_parallel(Y, num_workers=10):
#     num_samples = len(Y)
#     chunk_size = num_samples // num_workers
#     chunk_sizes = [chunk_size] * num_workers
#     for i in range(num_samples % num_workers):
#         chunk_sizes[i] += 1

#     # Split the dataset into chunks
#     chunks = []
#     start = 0
#     for size in chunk_sizes:
#         end = start + size
#         chunks.append(Y[start:end])
#         start = end

#     # Process each chunk in parallel using ProcessPoolExecutor
#     with ProcessPoolExecutor(max_workers=num_workers) as executor:
#         results = list(executor.map(modify_core_mantle, chunks))

#     # Combine the results (assuming X and Y are numpy arrays)
#     X_combined = np.vstack([res[0] for res in results])
#     Y_combined = np.vstack([res[1] for res in results])

#     return X_combined, Y_combined


##
# def filter_referee_matches(X_mc_referee_rescaled, Y_mc_referee_rescaled, X_mc_noise_rescaled, Y_mc_noise_rescaled, bound_pc_flex=0):
#     """
#     Filters Y_mc_referee_rescaled to retain only samples where each feature lies within the
#     min/max bounds (or threshold-based bounds) of the Y_mc_noise_rescaled distribution.

#     Parameters:
#     -----------
#     X_mc_referee_rescaled : np.ndarray
#         Input features corresponding to Y_mc_referee_rescaled
#     Y_mc_referee_rescaled : np.ndarray
#         Referee distribution to filter (N_referee, n_features)
#     X_mc_noise_rescaled : np.ndarray
#         Distribution of the input observables = x^* + noise, used as the "acceptable" bounds (N_noise, n_features)
    
    
#     Returns:
#     --------
#     X_mc_referee_rescales_match : np.ndarray
#         Filtered input features corresponding to matched outputs
#     Y_mc_referee_rescales_match : np.ndarray
#         Filtered referee outputs within bounds
#     """

#     # Define strict min/max bounds for each feature, bound_pc_flex is a percentage 
#     lower_bounds =  np.min(X_mc_noise_rescaled, axis=0) * (1 - bound_pc_flex)
#     upper_bounds =  np.max(X_mc_noise_rescaled, axis=0) * (1 + bound_pc_flex)

#     # Filter mask
#     max_id = 7
#     mask = np.all((X_mc_referee_rescaled[:,:max_id] >= lower_bounds[:max_id]) &
#                    (X_mc_referee_rescaled[:,:max_id] <= upper_bounds[:max_id]), axis=1)
    

#     Y_mc_referee_rescaled_match = Y_mc_referee_rescaled[mask]
#     X_mc_referee_rescaled_match = X_mc_referee_rescaled[mask]

#     return X_mc_referee_rescaled_match, Y_mc_referee_rescaled_match