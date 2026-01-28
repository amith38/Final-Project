import jax.numpy as jnp
from jax import random, jit
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import SpectralClustering, KMeans
from sklearn.neighbors import KNeighborsClassifier
from subspace_recovery import recover_C_subspaces
from moments import (compute_m1, compute_m2, compute_m3, 
                        compute_m1hat, compute_m2hat, compute_m3hat, 
                        compute_sym_part, compute_seg_lens)
from data_generation import gen_curve_sphere_sampling
from projection import get_basis, project_to_subspace, deproject_from_subspace, project_moments
from optim import estimate_C_from_subspaces, finetune_C_with_moments
from loss_functions import m123_loss



SEED = 60
DIM = 12
SEGMENTS = 8
N_POINTS = 1000000
SIGMA = 0.35 



def generate_mixture_cloud(key, C1, C2, N, sigma):
    N1 = N // 2
    N2 = N - N1
    M = C1.shape[0] - 1
    key, k1, k2, k3, k4 = random.split(key, 5)
    
    seg_idx1 = random.randint(k1, shape=(N1,), minval=0, maxval=M)
    t1 = random.uniform(k2, shape=(N1,))
    starts1, ends1 = C1[seg_idx1], C1[seg_idx1+1]
    Y1 = starts1 + t1[:, None] * (ends1 - starts1)
    
    seg_idx2 = random.randint(k3, shape=(N2,), minval=0, maxval=M)
    t2 = random.uniform(k4, shape=(N2,))
    starts2, ends2 = C2[seg_idx2], C2[seg_idx2+1]
    Y2 = starts2 + t2[:, None] * (ends2 - starts2)
    
    Y_clean = jnp.concatenate([Y1, Y2], axis=0)
    key, k_noise = random.split(key)
    noise = sigma * random.normal(k_noise, shape=Y_clean.shape)
    return Y_clean + noise

def solve_for_cluster(cluster_data, sigma, M, cluster_name):

    print(f"[{cluster_name}] Processing {len(cluster_data)} points")
    
    # Center Data
    center = jnp.mean(cluster_data, axis=0)
    cluster_centered = cluster_data - center
    
    # Compute Moments
    m1 = compute_m1hat(cluster_centered)
    m2_raw = compute_m2hat(cluster_centered)
    m3_raw = compute_m3hat(cluster_centered)
    
 
    # Subtract Noise Variance from M2
    noise_cov = (sigma**2) * jnp.eye(DIM)
    m2_clean = m2_raw - noise_cov
    
    # Subtract Bias from M3 
    bias_term = 3 * (sigma**2) * compute_sym_part(jnp.einsum("i, jk -> ijk", m1, jnp.eye(DIM)))
    m3_clean = m3_raw - bias_term
    
    # Recover
    subspaces, status = recover_C_subspaces(m3_clean, m2_clean, M, seed=0)
    print(f"[{cluster_name}] Subspace Status: {status}")
    Lhat_init = jnp.ones(shape=(M+1,))
    Chat_init = estimate_C_from_subspaces(subspaces, Lhat_init, m1, m2_clean, m3_clean, nit=100)
    
    basis = get_basis(m2_clean, M)
    Chat_proj = project_to_subspace(Chat_init.T, basis).T
    m1_p, m2_p, m3_p = project_moments(m1, m2_clean, m3_clean, M)
    

    phat = compute_seg_lens(Chat_proj)
    phat = phat / jnp.sum(phat)
    Chat_refined, _ = finetune_C_with_moments(Chat_proj, phat, m3_p, nit=2000)
    

    Chat_final = jnp.array(deproject_from_subspace(Chat_refined.T, basis).T)
    loss = m123_loss(Chat_final, m1, m2_clean, m3_clean)
    print(f"{cluster_name} Loss: {loss:.6f}")
    Chat_final = Chat_final + center 
    
    return Chat_final,loss


def compute_geometric_mse(C_true, C_rec):

    mse_forward = jnp.mean(jnp.sum((C_true - C_rec)**2, axis=1))
    mse_reverse = jnp.mean(jnp.sum((C_true - C_rec[::-1])**2, axis=1))
    

    return jnp.minimum(mse_forward, mse_reverse)

def run_experiment(trial):
    print(f"--- Two-Curve Recovery via Clustering ---")
    key = random.PRNGKey(SEED)
    
    # Generate Truth
    key, k1, k2 = random.split(key, 3)
    seg_lens = jnp.ones(SEGMENTS)
    C1_true = gen_curve_sphere_sampling(int(k1[0]), SEGMENTS, DIM, seg_lens) - 0.85
    C2_true = gen_curve_sphere_sampling(int(k2[0]), SEGMENTS, DIM, seg_lens) + 0.85


    key, k_cloud = random.split(key)
    Y_cloud = generate_mixture_cloud(k_cloud, C1_true, C2_true, N_POINTS, SIGMA)

    # Clustering K-means
    Y_numpy = np.array(Y_cloud)
    clustering = KMeans(n_clusters=2, random_state=42).fit(Y_numpy)
    labels = clustering.labels_
    
    Cloud_A = jnp.array(Y_numpy[labels == 0])
    Cloud_B = jnp.array(Y_numpy[labels == 1])


    print(f"Split into Cluster A ({len(Cloud_A)} pts) and Cluster B ({len(Cloud_B)} pts)")

    # Solve Each Cluster
    C_rec_A, loss_A = solve_for_cluster(Cloud_A, SIGMA, SEGMENTS, cluster_name='Cluster A')
    C_rec_B, loss_B = solve_for_cluster(Cloud_B, SIGMA, SEGMENTS, cluster_name='Cluster B')
    MSE_A = compute_geometric_mse(C1_true,C_rec_A)
    MSE_B = compute_geometric_mse(C2_true,C_rec_B)
    print(f"Claster A MSE: {MSE_A}\nCluster B MSE: {MSE_B}")
    # Plotting
    plt.figure(figsize=(10, 8))
    
    # Plot Cloud
    # plt.scatter(Cloud_A[:,0], Cloud_A[:,1], c='cyan', alpha=0.1, s=1, label='Cluster A')
    # plt.scatter(Cloud_B[:,0], Cloud_B[:,1], c='blue', alpha=0.1, s=1, label='Cluster B')
    indices = np.random.choice(len(Y_cloud), size=2000, replace=False)
    subsample = Y_cloud[indices]
    plt.scatter(subsample[:, 0], subsample[:, 1], 
                s=2, color="blue", alpha=0.3, label="Point Cloud")
    
    # Plot Truths
    plt.plot(C1_true[:,0], C1_true[:,1], color='green', linewidth=4, alpha=0.4, label='True C1')
    plt.plot(C2_true[:,0], C2_true[:,1], color='orange', linewidth=4, alpha=0.4, label='True C2')
    
    # Plot Recovered
    plt.plot(C_rec_A[:,0], C_rec_A[:,1], 'r--', linewidth=2, label=f'Recovered A (loss={loss_A:.4f})')
    plt.plot(C_rec_B[:,0], C_rec_B[:,1], 'm--', linewidth=2, label=f'Recovered B (loss={loss_B:.4f})')

    all_truth = jnp.concatenate([C1_true, C2_true], axis=0)
    x_min, x_max = all_truth[:, 0].min() - 1.0, all_truth[:, 0].max() + 1.0
    y_min, y_max = all_truth[:, 1].min() - 1.0, all_truth[:, 1].max() + 1.0
    
    plt.xlim(x_min, x_max)
    plt.ylim(y_min, y_max)
    plt.axis('equal')
    plt.legend()
    plt.title(f"Two Curves Recovery")
    # plt.show()
    filename = f"two_curves_experiment_{trial}.png"
    plt.savefig(filename, dpi=300)
    print(f"Saved figure to {filename}")
    plt.close()


if __name__ == "__main__":
    # run_experiment()
    num_trials = 40
    for i in range(num_trials):
        SEED = SEED + i
        run_experiment(i+60)