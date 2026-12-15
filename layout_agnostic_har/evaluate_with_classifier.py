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
    set_all_seeds, save_model, update_args

import copy

# ---------------------------------------------------------------------------
# Tuned hyperparameters are kept in cfg/hyperparameters.yaml rather than inline
# here, so they can be inspected and edited without touching code.
# ---------------------------------------------------------------------------
_HP_PATH = Path(__file__).resolve().parent.parent / "cfg" / "hyperparameters.yaml"
with open(_HP_PATH) as _f:
    _HP = yaml.safe_load(_f)

param_map_naive = _HP["layout_agnostic_har"]["naive"]
param_map_finetuning = _HP["layout_agnostic_har"]["finetuning"]


def evaluate_with_classifier_zs(config, args=None):
    print('Inside evaluate classifier function')
 
    # Adding the config params back into the arg parser
    args = update_args(config, args)
    
    if args.dataset==args.pre_dataset:
        return
    


    print(args)

    print(f"random seed {args.random_seed}")
    set_all_seeds(args.random_seed)

    args.saved_model = None

    # Load the target data
    data_loaders, dataset_sizes, source_label_ratios = load_dataset(args, classifier=True)
    target_data_loaders, target_dataset_sizes, target_label_ratios = load_dataset(args, classifier=True, target=True)

    print(dataset_sizes, target_dataset_sizes)
    # Tracking meters
    running_meter = RunningMeter(args=args)
    best_meter = BestMeter()

   
    # Creating the model
    model = Classifier(args).to(args.device)
    
    print(model)

    if args.method =='naive':
        print("Updated lr and wd")
        args.classifier_lr = float(param_map_naive[args.embedding_type][args.pre_dataset][args.sentence_encoder_name][args.classifier_model]['best_params']['lr'])
        args.classifier_wd = float(param_map_naive[args.embedding_type][args.pre_dataset][args.sentence_encoder_name][args.classifier_model]['best_params']['wd'])
    
    if args.method=='finetuning':
        print("Updated lr and wd")
        args.classifier_lr = float(param_map_finetuning[args.embedding_type][args.pre_dataset][args.sentence_encoder_name][args.classifier_model]['best_params']['lr'])
        args.classifier_wd = float(param_map_finetuning[args.embedding_type][args.pre_dataset][args.sentence_encoder_name][args.classifier_model]['best_params']['wd'])

    print(f"params {args.classifier_wd}, {args.classifier_lr}")

    # Optimizer settings
    optimizer = optim.Adam(model.parameters(), lr=args.classifier_lr,
                           weight_decay=args.classifier_wd)
    scheduler = StepLR(optimizer, step_size=10, gamma=0.8)
    criterion = nn.CrossEntropyLoss()


    max_f1 =0.0
    best_model_wts = model.state_dict()
    best_epoch =0
    for epoch in range(0, args.num_epochs):
        since = time()
        print('Epoch {}/{}'.format(epoch, args.num_epochs - 1))
        print('-' * 10)

        # Training
        model, optimizer, scheduler = train(model,
                                            data_loaders["train"],
                                            criterion,
                                            optimizer,
                                            scheduler,
                                            args,
                                            epoch,
                                            dataset_sizes["train"],
                                            running_meter,
                                            source_label_ratios)

        # Validation
        evaluate(model,
                 data_loaders["val"],
                 args,
                 criterion,
                 epoch,
                 phase="val",
                 dataset_size=dataset_sizes["val"],
                 running_meter=running_meter,
                 label_ratios=source_label_ratios)

        # Evaluating on the test data
        evaluate(model,
                 target_data_loaders["test"],
                 args,
                 criterion,
                 epoch,
                 phase="test",
                 dataset_size=target_dataset_sizes["test"],
                 running_meter=running_meter,
                 label_ratios=target_label_ratios
                 )
        
      
        if max_f1 < max(running_meter.f1_score_weighted['val']):
            max_f1 = max(running_meter.f1_score_weighted['val'])
            best_model_wts = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            
            
        # Printing the time taken
        time_elapsed = time() - since
        print('Epoch {} completed in {:.0f}m {:.0f}s'
              .format(epoch, time_elapsed // 60, time_elapsed % 60))

  
    best_meter = compute_best_metrics(running_meter, best_meter,
                                      classifier=True)
    running_meter.update_best_meter(best_meter)
    print("saving meter")
    save_meter(args, running_meter, classifier=True)
    print('Best weights at epoch: {}'.
          format(running_meter.best_meter.epoch))
    
    
    best_meter.display()
    

    model.load_state_dict(best_model_wts)
    
    save_model(model, args, best_epoch)


    return


def calculate_sample_weight(y_true, label_ratios):
    # Handle cases where label_ratios may contain zero to avoid division by zero
    safe_label_ratios = {label: (ratio if ratio > 0 else 1e-10) for label, ratio in label_ratios.items()}

    # Assign sample weights based on safe label ratios
    sample_weights = np.array([1 / safe_label_ratios[label] for label in y_true])
    
    # Optional: Normalize weights (sum to 1)
    sample_weights /= sample_weights.sum()
    


    return sample_weights
    
    
def train(model, data_loader, criterion, optimizer, scheduler, args, epoch,
          dataset_size, running_meter, label_ratios):
    # Setting the model to training mode
    model.train()

    # NOTE: --learning_schedule last_layer has no effect here. The encoder is
    # never frozen on this path, unlike in in_domain_har. The flag is accepted
    # but silently ignored.

    # To track the loss and other metrics
    running_loss = 0.0
    actual_labels = []
    pred_labels = []


    # Iterating over the data
    for inputs, attention_mask, labels in data_loader:

        if args.method=='finetuning':
            inputs =  inputs.long().to(args.device)
            attention_mask = attention_mask.long().to(args.device)
        else:
            inputs = inputs.float().to(args.device)
        labels = labels.long().to(args.device)

        optimizer.zero_grad()

        with torch.set_grad_enabled(True):
            outputs = model(inputs, attention_mask)
            
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

        # Appending predictions and loss
        running_loss += loss.item() * inputs.size(0)
        actual_labels.extend(labels.cpu().data.numpy())
        pred_labels.extend(preds.cpu().data.numpy())

    scheduler.step()

    sample_weight = calculate_sample_weight(actual_labels, label_ratios)
    # Statistics
    loss = running_loss / dataset_size
    _ = compute_metrics(actual_labels, pred_labels,
                        'train', running_meter, loss,
                        epoch, sample_weight)

    return model, optimizer, scheduler


def evaluate(model, data_loader, args, criterion, epoch, phase, dataset_size,
             running_meter, label_ratios):
    # Setting the model to eval mode
    model.eval()

    # To track the loss and other metrics
    running_loss = 0.0
    actual_labels = []
    pred_labels = []

    # Iterating over the data
    for inputs, attention_mask, labels in data_loader:
        if args.method=='finetuning':
            inputs =  inputs.long().to(args.device)
            attention_mask = attention_mask.long().to(args.device)
        else:
            inputs = inputs.float().to(args.device)
        labels = labels.long().to(args.device)

        with torch.set_grad_enabled(False):
            outputs = model(inputs, attention_mask)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)

        # Appending predictions and loss
        running_loss += loss.item() * inputs.size(0)
        actual_labels.extend(labels.cpu().data.numpy())
        pred_labels.extend(preds.cpu().data.numpy())

    sample_weight = calculate_sample_weight(actual_labels, label_ratios)
    # Statistics
    loss = running_loss / dataset_size
    _ = compute_metrics(actual_labels, pred_labels,
                        phase, running_meter, loss,
                        epoch, sample_weight)

    return


# ------------------------------------------------------------------------------
if __name__ == '__main__':
    args = parse_args()
    set_all_seeds(args.random_seed)
    print(args)

    evaluate_with_classifier_zs(config={}, args=args)

    print('------ Evaluation complete! ------')
