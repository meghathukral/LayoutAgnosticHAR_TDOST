import argparse

import os
import torch

dir_path = os.path.dirname(os.path.realpath(__file__))


def parse_args():
    parser = argparse.ArgumentParser(
        description='Parameters for the autoencoder pre-training and '
                    'classification')

    # Data loading parameters
    parser.add_argument('--window', type=int,
                        default=100, help='Window size')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size for the classifier')
    parser.add_argument('--fold', type=int, default=2)
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--input_size', type=int, default=768)
    parser.add_argument('--dataset', type=str, default='milan')
    parser.add_argument('--root_dir', type=str,default='./folds/pre-segmented/')
    parser.add_argument('--npy_path', type=str,default='./npy/pre-segmented/')
 
    # pretraining settings
    parser.add_argument('--pre_dataset', type=str, default='cairo',
                        help='Dataset used for training')
    parser.add_argument('--saved_model_folder', type=str, default=None,
                        help='Folder where pretrained model is stored')
    

    parser.add_argument('--num_epochs', type=int, default=75)
    parser.add_argument('--sentence_encoder_name', type=str, default="all-distilroberta-v1", 
                        choices=["all-MiniLM-L6-v2", "all-distilroberta-v1",'sentence-t5-base'],
                        help='name of the sentence encoder')
   
    # -----------------------------------------------------------

    # Encoder and decoder params
    parser.add_argument('--kernel_size', type=int, default=3,
                        help='The filter size for the conv layers')
    parser.add_argument('--padding', type=int, default=1,
                        help='The padding size for the conv layers')
    
    parser.add_argument('--num_steps_prediction', type=int, default=2,
                        help='Number of steps in the future to predict')

    # -----------------------------------------------------------

    # Classification parameters
    parser.add_argument('--classifier_lr', type=float, default=5e-3,
                        help='Learning rate for the classifier')
    parser.add_argument('--classifier_wd', type=float, default=1e-4,
                        help='L2 norm for the classifier')
    parser.add_argument('--classifier_batch_size', type=int, default=64,
                        help='Batch size for the classifier')
    parser.add_argument('--learning_schedule', type=str, default='all_layers',
                        choices=['last_layer', 'all_layers', 'last_conv'],
                        help='whether to train all layers or the last layer')
    parser.add_argument('--drop_last', type=str, default='False',
                        help='To drop the last batch if necessary')
    parser.add_argument('--classification_model', type=str, default='mlp',
                        choices=['linear', 'mlp'],
                        help='Choosing the classifier: linear is a single FC '
                             'layer whereas MLP is the 3-layer network with '
                             'BN and ReLU and dropout.')

    # ------------------------------------------------------------
    # Random seed setting
    parser.add_argument('--random_seed', type=int, default=42)

    # -----------------------------------------------------------
    
    parser.add_argument('--embedding_type', type=str, default="tdost_basic")
    parser.add_argument('--classifier_model', type=str, default="bilstm", choices=["bilstm", "convlstm"])
    parser.add_argument('--gpu_id', type=int, default=0)
    
    ## domain adaptation settings
    
    # The 'cpc' and 'deepcasas' baselines are not part of this code release;
    # see the README for where to obtain them.
    # naive:      the sentence encoder is frozen - train over the precomputed
    #             embeddings produced in stage 2.
    # finetuning: train the sentence encoder itself instead of using frozen
    #             embeddings - sentences are tokenised on the fly and the
    #             transformer is updated end to end.
    parser.add_argument('--method', type=str, default="naive", choices=["naive", "finetuning"])
    parser.add_argument('--shots', type=int, default=10)
    
    
    args, _ = parser.parse_known_args()


    args.device = torch.device(
        "cuda:" + str(args.gpu_id) if torch.cuda.is_available() else "cpu")

    args.padding = int(args.kernel_size // 2)

    # ------------------------------------------------------------
    # Getting the dataset locs based on args.dataset

    return args
