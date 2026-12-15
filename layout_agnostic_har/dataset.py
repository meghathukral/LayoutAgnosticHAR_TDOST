from time import time

import joblib
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from common_classes import * 
from sklearn.preprocessing import LabelEncoder
from transformers import AutoTokenizer


def  encode_labels(labels):
    label_encoder = LabelEncoder()

    labels = label_encoder.fit_transform(labels)
    label_mapping = {label: index for index, label in enumerate(label_encoder.classes_)}
    
    print(label_mapping)
    
  
    return labels

def open_raw_data_file(path):

    data = np.load(path, allow_pickle=True)

    return data

  
# Defining the data loader for the implementation
class HARDataset(Dataset):
    def __init__(self, args, phase, target):
        
        print(args.root_dir)
        
        if target:
            dataset = args.dataset
            fold = args.fold
        else:
            dataset = args.pre_dataset
            fold =1
            
        
      
        

        if args.method=='deepcasas' or args.method=='cpc':
            # The DeepCASAS and CPC baselines are not redistributed with this
            # release (they are third-party code). To run them, obtain the
            # upstream implementations, generate their folds into
            # ./folds/deepcasas/, and re-enable this branch.
            raise NotImplementedError(
                f"method='{args.method}' is a third-party baseline and is not "
                "included in this release; see the README."
            )

        elif args.method =='finetuning':
            args.root_dir="./folds/pre-segmented/" 
            self.data = open_raw_data_file(args.root_dir + dataset + "-fold_" + str(fold) + "_" + phase + f"_{args.embedding_type}.npy")
            self.labels = open_raw_data_file(args.root_dir + dataset + "-fold_" + str(fold) + "_" + phase + "_labels" + f"_{args.embedding_type}.npy").astype(np.uint8)
        else:

            
            self.data = open_raw_data_file(args.root_dir + dataset + "-fold_" + str(fold) + "_" + phase + f"_{args.embedding_type}_{args.sentence_encoder_name}.npy").astype(np.float32)
            self.labels = open_raw_data_file(args.root_dir + dataset + "-fold_" + str(fold) + "_" + phase + "_labels_" + f"{args.embedding_type}_{args.sentence_encoder_name}" +  ".npy").astype(np.uint8)

        labels_to_delete_map , num_classes= find_common_classes(args,[args.dataset, args.pre_dataset])
        
        args.num_classes = num_classes # setting the right number of classes
        
        print(f"Number of classes to be prediced for {dataset} is {args.num_classes}")
        
        labels_to_delete = labels_to_delete_map[dataset]
        print(f"before deleting {np.unique(self.labels)}")
        
        mask = np.where(np.isin(self.labels, labels_to_delete))[0]

        self.labels = np.delete(self.labels, mask, axis=0)
        
        print(f"After deleting {np.unique(self.labels)}")
      
        self.data = np.delete(self.data, mask, axis=0)
        
        self.labels = encode_labels(self.labels)
        
        ## this if for adding sample_weight to confusion matrix 
        if phase=='train':
            unique_labels, counts = np.unique(self.labels, return_counts=True)

            total_count = counts.sum()
            ratios = counts / total_count
            self.label_ratios = dict(zip(unique_labels, ratios))
            print(f"{phase} {dataset} {self.label_ratios}")
            
        
        self.method = args.method
        
        if self.labels.shape[0]<args.classifier_batch_size:
            args.classifier_batch_size =self.labels.shape[0]

        ## set the tokenizer

        if args.sentence_encoder_name == 'all-distilroberta-v1':
                
            self.tokenizer = AutoTokenizer.from_pretrained('sentence-transformers/all-distilroberta-v1')
        elif args.sentence_encoder_name == 'sentence-t5-base':
            self.tokenizer = AutoTokenizer.from_pretrained('sentence-transformers/sentence-t5-base')

        elif args.sentence_encoder_name=='None':
            self.tokenizer = None
        
        
        

    def load_dataset(self, filename):
        since = time()
        data_raw = joblib.load(filename)

        time_elapsed = time() - since
        print('Data loading completed in {:.0f}m {:.0f}s'
              .format(time_elapsed // 60, time_elapsed % 60))

        return data_raw

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        if self.method =='finetuning':
            chosen_sentence = self.data[index, :].tolist()
            
            tokenized_sentence = self.tokenizer(
                chosen_sentence,
                padding="max_length",
                truncation=True,
                max_length=100,
                return_tensors='pt'
            )
            
            data = tokenized_sentence['input_ids'][0]
    
            # Attention mask (if we need it)
            attention_mask = tokenized_sentence['attention_mask'][0]
        else:
            data = self.data[index, :, :]
            data = torch.from_numpy(data)
            attention_mask = torch.zeros(data.shape)

        label = torch.from_numpy(np.asarray(self.labels[index]))
        return data, attention_mask, label


def load_dataset(args,  classifier=True, target=False, return_trainset=False):

    datasets = {x: HARDataset(args=args, phase=x, target=target) for x in ['train', 'val', 'test']}

    def get_batch_size():
        if classifier:
            batch_size = args.classifier_batch_size
        else:
            batch_size = args.batch_size

        return batch_size

    data_loaders = {x: DataLoader(datasets[x],
                                  batch_size=get_batch_size(),
                                  shuffle=True if x == 'train' else False,
                                  num_workers=2, pin_memory=True, drop_last=True)
                    for x in ['train', 'val', 'test']}

    # Printing the batch sizes
    for phase in ['train', 'val', 'test']:
        print('The batch size for {} phase is: {}'
              .format(phase, data_loaders[phase].batch_size))

    dataset_sizes = {x: len(datasets[x]) for x in ['train', 'val', 'test']}

    if return_trainset:
        return datasets['train'], data_loaders, dataset_sizes
    
    return data_loaders, dataset_sizes, datasets['train'].label_ratios





