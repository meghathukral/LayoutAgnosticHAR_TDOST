import os
import numpy as np


from utils import open_raw_data_file

global_to_actual_label_mapping= {
    "cairo":{0: 0, 3: 1, 5: 2, 6: 3, 7: 4, 8: 5, 10: 6},
    "milan":{0: 0, 1: 1, 2: 2, 3: 3, 5: 4, 6: 5, 7: 6, 8: 7, 9: 8, 10: 9},
    "aruba":{0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8}  ,
    "kyoto7":{0: 0, 1: 1, 2: 2, 5: 3, 7: 4, 8: 5, 11: 6},
    "orange":{0: 0, 1: 1, 2: 2, 3:3, 4:4, 5:5, 6:6, 7:7, 9:8, 11:9},
    } 


def find_common_classes(args,list_of_datasets):
    
    common = []
    global_labels_dict ={}
    actual_fold_labels_to_delete ={}
    for dataset in list_of_datasets:
        global_labels = open_raw_data_file(os.path.join(args.npy_path, "{}-global_labels.npy".format(dataset)))
        global_labels_dict[dataset]=global_labels
        uniq_global_labels = np.unique(global_labels)
        if len(common)==0:
            common = uniq_global_labels
        else:
            common = np.intersect1d(common, uniq_global_labels)
             
    print(common)
    num_classes = len(common)
    
    for dataset, global_labels in global_labels_dict.items():
        
        global_labels_to_delete = np.setdiff1d(np.unique(global_labels), common) 
        print(dataset, global_labels_to_delete)
        actual_fold_labels_to_delete[dataset] = [global_to_actual_label_mapping[dataset][label] for label in global_labels_to_delete]
         
        
    return actual_fold_labels_to_delete, num_classes
        
        
    
    
    
    
    
    
    