import os
from pathlib import Path

import yaml
from time import time
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import torch.nn as nn
from arguments import parse_args
from dataset import load_dataset
from meter import RunningMeter, BestMeter
from model import Classifier
from torch import optim
from torch.optim.lr_scheduler import StepLR
from utils import save_meter, compute_best_metrics, compute_metrics, \
    model_save_name, set_all_seeds, save_model, update_args

import copy

# ---------------------------------------------------------------------------
# Tuned hyperparameters are kept in cfg/hyperparameters.yaml rather than inline
# here, so they can be inspected and edited without touching code.
# ---------------------------------------------------------------------------
_HP_PATH = Path(__file__).resolve().parent.parent / "cfg" / "hyperparameters.yaml"
with open(_HP_PATH) as _f:
    _HP = yaml.safe_load(_f)

param_map_naive = _HP["few_shot"]["naive"]


def pick_few_shots(args, data, labels, shots=0):
    unique_labels = np.unique(labels)

    collated_frames = np.zeros((len(unique_labels) * shots, data.shape[1],
                                data.shape[2]))
    collated_labels = np.zeros((len(unique_labels) * shots ,))


    for i in range(0, len(unique_labels)):
        # Obtaining the locations of the particular label
        locs = np.array(np.where(labels == unique_labels[i])).flatten()
        np.random.shuffle(locs)

        # Picking locations based on the number of shots of learning
        picked = locs[:shots]
        
        if len(picked)< shots:
            cur_shots = len(picked)
        else:
            cur_shots = shots
        
        frames = data[picked, :, :]
        collated_frames[i * cur_shots:(i + 1) * cur_shots, :, :] = frames
            
            
            
        collated_labels[i * cur_shots:(i + 1) * cur_shots] = np.repeat(
            unique_labels[i],
            cur_shots)
        

    collated_frames = collated_frames.astype(np.float32)
    collated_labels = collated_labels.astype(np.uint8)
    collated_frames = torch.from_numpy(collated_frames)
    collated_labels = torch.from_numpy(collated_labels)
    return collated_frames, collated_labels

def evaluate_with_classifier_fs(config, args=None):
    print('Inside evaluate classifier function')
 
    # Adding the config params back into the arg parser
    args = update_args(config, args)
    
    if args.dataset==args.pre_dataset:
        return

    print(args)
    
    print(f"random seed {args.random_seed}")
    set_all_seeds(args.random_seed)

    #load pretrained and only train with few shots of train set of target data

    if args.method=='naive':
        args.classifier_lr = float(param_map_naive[args.embedding_type][args.dataset]['all-distilroberta-v1']['best_params']['lr'])
        args.classifier_wd = float(param_map_naive[args.embedding_type][args.dataset]['all-distilroberta-v1']['best_params']['wd'])
        
        dir_path = os.path.dirname(os.path.realpath(__file__))
        
        args.saved_model = os.path.join(
            dir_path,
            'naive_pretrained',
            model_save_name(args, pretrained=True) + '.pkl'
        )
    
    
    args = update_args(config, args)   
    print(args.saved_model)
   
    # Load the target data
    trainset, data_loaders, dataset_sizes = load_dataset(args, classifier=True, target=True, return_trainset=True)
    

    # Tracking meters
    running_meter = RunningMeter(args=args)
    best_meter = BestMeter()

   
    # Creating the model
    model = Classifier(args).to(args.device)
   
    
    # Loading pre-trained weights if available
    model.load_pretrained_weights(args, few_shot=True)

   
    # Optimizer settings
    optimizer = optim.Adam(model.parameters(), lr=args.classifier_lr,
                           weight_decay=args.classifier_wd)
    scheduler = StepLR(optimizer, step_size=10, gamma=0.8)
    criterion = nn.CrossEntropyLoss()


    # NOTE: the best epoch's weights are not retained - only the best score is
    # tracked, and the model returned is the one from the final epoch.
    max_f1 =0.0
    
    picked_train_data = pick_few_shots(args=args, data= trainset.data , labels= trainset.labels, shots = args.shots) 
    total_data_size = picked_train_data[0].shape[0]
    X = picked_train_data[0].to(args.device)
    y = picked_train_data[1].to(args.device)
    
    batch_size =args.shots*2
    print(model)
    
    for epoch in range(0, args.num_epochs):
        since = time()
        print('Epoch {}/{}'.format(epoch, args.num_epochs - 1))
        print('-' * 10)

        # Training
        model, optimizer, scheduler = train(model,
                                            X,
                                            y,
                                            criterion,
                                            optimizer,
                                            scheduler,
                                            args,
                                            epoch,
                                            total_data_size,
                                            batch_size,
                                            running_meter)
        

        # Validation
        evaluate(model,
                 data_loaders["val"],
                 args,
                 criterion,
                 epoch,
                 phase="val",
                 dataset_size=dataset_sizes["val"],
                 running_meter=running_meter)

        # Evaluating on the test data
        evaluate(model,
                 data_loaders["test"],
                 args,
                 criterion,
                 epoch,
                 phase="test",
                 dataset_size=dataset_sizes["test"],
                 running_meter=running_meter)
        
      
        if max_f1 < max(running_meter.f1_score_weighted['val']):
            max_f1 = max(running_meter.f1_score_weighted['val'])
            
            
        # Printing the time taken
        time_elapsed = time() - since
        print('Epoch {} completed in {:.0f}m {:.0f}s'
              .format(epoch, time_elapsed // 60, time_elapsed % 60))

  
    best_meter = compute_best_metrics(running_meter, best_meter,
                                      classifier=True)
    running_meter.update_best_meter(best_meter)
    print("saving meter")
    save_meter(args, running_meter, classifier=True, few_shot=True)
    print('Best weights at epoch: {}'.
          format(running_meter.best_meter.epoch))
    
    
    best_meter.display()
    

    


    return


def train(model, X,y, criterion, optimizer, scheduler, args, epoch,
          total_data_size, batch_size, running_meter):
    # Setting the model to training mode
    model.train()

    # Set only softmax layer to trainable
    if args.learning_schedule == 'last_layer':
        print("last layer")

        model.freeze_encoder_layers()


    # To track the loss and other metrics
    running_loss = 0.0
    actual_labels = []
    pred_labels = []

    rand_id = np.random.permutation(total_data_size)
        
    dataset_size=0
    # Iterating over the data
    for j in range(0, total_data_size, batch_size):
        selected_id = torch.from_numpy( rand_id[j: min(j+batch_size, total_data_size)]).to(args.device)
        inputs =  X[selected_id]
        labels = y[selected_id]
        
        inputs = inputs.float().to(args.device)
        labels = labels.long().to(args.device)

        optimizer.zero_grad()

        with torch.set_grad_enabled(True):
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

        # Appending predictions and loss
        running_loss += loss.item() * inputs.size(0)
        actual_labels.extend(labels.cpu().data.numpy())
        pred_labels.extend(preds.cpu().data.numpy())

        dataset_size += inputs.size(0)
    scheduler.step()

    # Statistics
    loss = running_loss / dataset_size
    _ = compute_metrics(actual_labels, pred_labels,
                        'train', running_meter, loss,
                        epoch)

    return model, optimizer, scheduler


def evaluate(model, data_loader, args, criterion, epoch, phase, dataset_size,
             running_meter):
    # Setting the model to eval mode
    model.eval()

    # To track the loss and other metrics
    running_loss = 0.0
    actual_labels = []
    pred_labels = []

    # Iterating over the data
    for inputs, labels in data_loader:
        inputs = inputs.float().to(args.device)
        labels = labels.long().to(args.device)

        with torch.set_grad_enabled(False):
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)

        # Appending predictions and loss
        running_loss += loss.item() * inputs.size(0)
        actual_labels.extend(labels.cpu().data.numpy())
        pred_labels.extend(preds.cpu().data.numpy())

    # Statistics
    loss = running_loss / dataset_size
    _ = compute_metrics(actual_labels, pred_labels,
                        phase, running_meter, loss,
                        epoch)

    return


# ------------------------------------------------------------------------------
if __name__ == '__main__':
    args = parse_args()
    set_all_seeds(args.random_seed)
    print(args)

    evaluate_with_classifier_fs(config={}, args=args)

    print('------ Evaluation complete! ------')
