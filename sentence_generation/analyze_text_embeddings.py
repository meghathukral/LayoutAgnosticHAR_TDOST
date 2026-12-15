import numpy as np
from scipy.stats import wasserstein_distance_nd
from sklearn.metrics.pairwise import rbf_kernel, cosine_similarity

import torch
import os
import joblib
from utils import *

# Datasets and embedding types
datasets = [ 'cairo', 'kyoto7', 'milan', 'aruba']
types = ['tdost_temporal']

def load_embeddings(dataset, emb_type):
    # Load embeddings from .npy file
    folder_path = './folds/pre-segmented'
    file_name = f"{dataset}-fold_1_test_{emb_type}_all-distilroberta-v1.npy"
    file_path = os.path.join(folder_path, file_name)
    return np.load(file_path)

def compute_kernel(X, Y=None, sigma=1.0, batch_size=100):
    if Y is None:
        Y = X

    # Check for empty arrays
    if X.shape[0] == 0 or Y.shape[0] == 0:
        raise ValueError("Input arrays must have at least one sample. Found empty array.")

    n_batches = X.shape[0] // batch_size
    kernel_result = []

    # Compute kernel in batches
    for i in range(n_batches):
        X_batch = X[i * batch_size:(i + 1) * batch_size]
        Y_batch = Y[i * batch_size:(i + 1) * batch_size]

        # Only compute the kernel if batches are not empty
        if X_batch.shape[0] > 0 and Y_batch.shape[0] > 0:
            kernel_result.append(rbf_kernel(X_batch, Y_batch, gamma=1 / (2 * sigma ** 2)))

    # Handle the remaining points if any
    if X.shape[0] % batch_size != 0:
        X_batch = X[n_batches * batch_size:]
        Y_batch = Y[n_batches * batch_size:]

        if X_batch.shape[0] > 0 and Y_batch.shape[0] > 0:
            kernel_result.append(rbf_kernel(X_batch, Y_batch, gamma=1 / (2 * sigma ** 2)))

    return np.mean(kernel_result) 




def mmd_rbf(X, Y, sigma=1.0):
    """Compute the Maximum Mean Discrepancy (MMD) between two distributions with an RBF kernel."""
    XX = compute_kernel(X, sigma=sigma)
    YY = compute_kernel(Y, sigma=sigma)
    XY = compute_kernel(X, Y, sigma=sigma)

    return XX.mean() + YY.mean() - 2 * XY.mean()


# def compute_cosine_similarity(emb1, emb2):
#     """Compute the average cosine similarity between two embeddings."""
#     # Reshape to (n_samples, n_features) and compute pairwise cosine similarities



def mmd_rbf_seg(X, Y, gamma=1.0):
    """MMD using rbf (gaussian) kernel (i.e., k(x,y) = exp(-gamma * ||x-y||^2 / 2))

    Arguments:
        X {[n_sample1, dim]} -- [X matrix]
        Y {[n_sample2, dim]} -- [Y matrix]

    Keyword Arguments:
        gamma {float} -- [kernel parameter] (default: {1.0})

    Returns:
        [scalar] -- [MMD value]
    """

    XX = rbf_kernel(X, X, gamma)
    YY = rbf_kernel(Y, Y, gamma)
    XY = rbf_kernel(X, Y, gamma)
    return XX.mean() + YY.mean() - 2 * XY.mean()


def main(random_seed):
    set_all_seeds(random_seed)
    result = {}
    for emb_type in types:
        print(f"for embedding type {emb_type}")
        for i, dataset1 in enumerate(datasets):
            if dataset1=='milan':
                continue
            
            
            emb1 = load_embeddings(dataset1, emb_type)
            emb1 = emb1.reshape(-1, emb1.shape[-1])
            
            
            
            for dataset2 in datasets[i+1:]:
                key = f"{dataset1}_{dataset2}"
                if key not in result:
                    result[key]={"mmd":0.0, "wass":0.0}
                emb2 = load_embeddings(dataset2, emb_type)
                emb2 = emb2.reshape(-1, emb2.shape[-1])
                min_shape = min(emb1.shape[0], emb2.shape[0])
                
                #random_samling
                random_indices = torch.randperm(min_shape)[:min_shape]

                # Take random samples
                emb1_resampled = emb1[random_indices, :]
                emb2_resampled = emb2[random_indices, :]
                
            
                # # Calculate MMD
                mmd_dist = mmd_rbf_seg(emb1_resampled, emb2_resampled)
                print(f"MMD distance between {dataset1} and {dataset2} for {emb_type}: {mmd_dist}")
                
                
                    
                
                
                #on cuda
                
            
                
                result[key]["mmd"]=mmd_dist
                
                # Calculate Wasserstein Distance
                
                # # Calculate Cosine Similarity
                
    return result

if __name__ == "__main__":
    results = []
    for random_seed in [10,20,30,40,50,600,700,800,1000,1200]:
       result =  main(random_seed)
       results.append(result)
       
    print(results)
    
    joblib.dump(results, "emb_analysis_mmd.joblib")
   