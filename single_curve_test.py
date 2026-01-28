import jax.numpy as jnp
from jax import random, jit
import matplotlib.pyplot as plt
import numpy as np
from jaxopt import GradientDescent
from functools import partial
from tqdm import tqdm

try:
    from subspace_recovery import recover_C_subspaces
    from moments import (compute_m1, compute_m2, compute_m3, 
                         compute_m1hat, compute_m2hat, compute_m3hat, 
                         compute_sym_part, compute_seg_lens)
    from data_generation import gen_curve_sphere_sampling, samples_from_cloud
    from projection import get_basis, project_to_subspace, deproject_from_subspace, project_moments
    from optim import estimate_C_from_subspaces, finetune_C_with_moments
except ImportError as e:
    print(f"Import Error: {e}")
    exit()



@partial(jit, static_argnums = (3, 4))
def gen_cloud_fixed(subkey, C, sigma2, N, n = 1e5):
    """
    FIXED version of gen_cloud from data_generation.py
    Replaces random.choice(arange(1e10)) with random.randint to avoid int32 overflow.
    """

    seeds = random.randint(subkey, shape=(N,), minval=0, maxval=2**30)
    
    d = C.shape[1]
    cov = sigma2 * jnp.eye(d)
    
    data = samples_from_cloud(seeds, C, cov, n)
    return data

def gen_cloud_moments_fixed(subkey, C, sigma2, N, num_chunks, N_mini = 10000, n = 1e6):
    """
    FIXED version of gen_cloud_moments from moments.py
    Uses gen_cloud_fixed instead of the broken one.
    """
    d = C.shape[1]
    m1 = jnp.zeros(shape = (d,))
    m2 = jnp.zeros(shape = (d, d))
    m3 = jnp.zeros(shape = (d, d, d))


    for _ in tqdm(range(num_chunks), desc = "Generating Cloud & Moments", leave = False):
        
        cloud_chunk = gen_cloud_fixed(subkey, C, sigma2, N // num_chunks, n = n)
        _, subkey = random.split(subkey)
        m1 += compute_m1hat(cloud_chunk)
        m2 += compute_m2hat(cloud_chunk)
        m3 += compute_m3hat(cloud_chunk)

    m1 = m1 / num_chunks
    m2 = m2 / num_chunks
    m3 = m3 / num_chunks

   
    cloud_mini = gen_cloud_fixed(subkey, C, sigma2, N_mini, n=n)

    return m1, m2, m3, cloud_mini



def run_reproduction():
    print("--- Running Paper Reproduction Pipeline ---")
    
    # SETUP (Section 6 Parameters)
    SEED = 88
    D = 12          # Ambient Dimension
    M = 8           # Segments
    SIGMA2 = 0.25   # Noise Variance
    N = 10_000_000  # High N for stability
    
    key = random.PRNGKey(SEED)
    
    # GENERATE CURVE & MOMENTS
    key, subkey = random.split(key)
    seg_lens = random.uniform(subkey, shape=(M,), minval=1, maxval=2)
    
    C_true = gen_curve_sphere_sampling(SEED, M, D, seg_lens)
    C_true = C_true - compute_m1(C_true) # Center Truth
    
   
    key, subkey = random.split(key)
    m1_raw, m2_raw, m3_raw, cloud_mini = gen_cloud_moments_fixed(
        subkey, C_true, SIGMA2, N, num_chunks=50, N_mini=2000
    )
    
    # DE-BIAS MOMENTS
    m1 = m1_raw
    m2 = m2_raw - SIGMA2 * jnp.eye(D) 
    
    # Subtract 3rd Moment Bias
    bias_term = 3 * SIGMA2 * compute_sym_part(jnp.einsum("i, jk -> ijk", m1, jnp.eye(D)))
    m3 = m3_raw - bias_term
    
    # PHASE 1: SUBSPACE ESTIMATION
    subspaces, status = recover_C_subspaces(m3, m2, M, seed=0)
    status_msg = ["Success", "Ambiguous", "Failed"]
    print(f"   Status: {status} ({status_msg[status]})")
    
    Lhat_init = jnp.ones(shape=(M+1,))
    Chat_subspaces = estimate_C_from_subspaces(subspaces, Lhat_init, m1, m2, m3, nit=100)
    
    # PROJECTION
    basis = get_basis(m2, M) 
    Chat_projected = project_to_subspace(Chat_subspaces.T, basis).T
    m1_p, m2_p, m3_p = project_moments(m1, m2, m3, M)
    
    # PHASE 2: FINE-TUNING
    phat = compute_seg_lens(Chat_projected)
    phat = phat / jnp.sum(phat)
    
    Chat_projected, phat = finetune_C_with_moments(Chat_projected, phat, m3_p, nit=2500)
    
    # DE-PROJECTION
    Chat_final = deproject_from_subspace(Chat_projected.T, basis).T
    
    # PLOTTING
    idx0, idx1 = 0, 1 
    
    plt.figure(figsize=(10, 10))
    plt.scatter(cloud_mini[:, idx0], cloud_mini[:, idx1], s=1, color="gray", alpha=0.3, label="Point Cloud (Mini)")
    plt.plot(C_true[:, idx0], C_true[:, idx1], linewidth=4, color="blue", alpha=0.6, label="Ground Truth")
    plt.plot(Chat_subspaces[:, idx0], Chat_subspaces[:, idx1], linewidth=2, linestyle="--", color="red", label="Phase 1 (Init)")
    plt.plot(Chat_final[:, idx0], Chat_final[:, idx1], linewidth=3, linestyle="-", color="#32CD32", label="Phase 2 (Final)")
    
    plt.legend()
    plt.title(f"Full Paper Reproduction\nSigma2={SIGMA2}, N={N}")
    plt.grid(True, alpha=0.3)
    plt.show()

if __name__ == "__main__":
    run_reproduction()