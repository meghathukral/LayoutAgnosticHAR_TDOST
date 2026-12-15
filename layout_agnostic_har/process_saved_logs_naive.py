import os
import meter
import joblib
import numpy as np
import pandas as pd

def process(folder_path, embedding_type):
    perf={
    }

        

    for file_name in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file_name)
        parts = file_name.split("_")
        info_map = {}
        
        if "gpt" in parts:
            info_map['dataset']= f"t_{parts[1]}_s_{parts[3]}"
            info_map["method"] = parts[5]
            info_map['emb'] =  parts[7] + "_" +parts[8]
            info_map['fold'] =  parts[10]
            info_map['lr'] = parts[12]
            info_map['wd'] = parts[14]
            info_map['batch_size'] = parts[16]
            info_map['encoder_name'] = parts[17]
            info_map['classifier_model'] = parts[18]
            
        else:
            

            info_map['dataset']= f"t_{parts[1]}_s_{parts[3]}"
            info_map["method"] = parts[5]
            info_map['emb'] =  parts[7] 
            info_map['fold'] =  parts[9]
            info_map['lr'] = parts[11]
            info_map['wd'] = parts[13]
            info_map['batch_size'] = parts[15]
            info_map['encoder_name'] = parts[16]
            info_map['classifier_model'] = parts[17]
        
        
        if  info_map['fold']=="1" and info_map["emb"]==embedding_type and info_map["method"]=='naive':
        
            dataset = info_map['dataset']
            encoder_name = info_map['encoder_name']
            classifier_model = info_map['classifier_model']
            
      
            
            data = joblib.load(file_path)
            f1=  max(data.f1_score_weighted["val"])
            acc=  max(data.accuracy["val"])
            # if np.isnan(f1):
                
            if dataset not in perf:
                perf[dataset]={encoder_name:{ classifier_model: {"f1":0.0, "acc":0.0}}}

            if encoder_name not in perf[dataset]:
                perf[dataset][encoder_name]={classifier_model: {"f1":0.0, "acc":0.0}}

            if classifier_model not in perf[dataset][encoder_name]:
                perf[dataset][encoder_name][classifier_model]= {"f1":0.0, "acc":0.0}


            if perf[dataset][encoder_name][classifier_model]["f1"] < f1:
                perf[dataset][encoder_name][classifier_model]['f1']= f1
                perf[dataset][encoder_name][classifier_model]['acc']= acc
                perf[dataset][encoder_name][classifier_model]['best_params']=info_map
                
                

  
            
    dict_to_save = {}      
    datasets =    ['kyoto7', 'aruba', 'milan', 'cairo'] 
    sent_encoders = [ "all-distilroberta-v1"]
    classifier_models = ['bilstm',] 
    
    

    for dataset in  perf.keys():
        for sentence_encoder_name in sent_encoders:
            for classifier_model in classifier_models:
                best_params = perf[dataset][sentence_encoder_name][classifier_model]["best_params"]
            
                for fold_a in [1]:
                    
                    file_name = "{dataset}_method_{method}_emb_{emb}_fold_{fold}_lr_{lr}_wd_{wd}_bs_{batch_size}_{encoder_name}_{classifier_model}_pretrained_eval_log.pkl".format(**best_params)
                    file_name = file_name.replace("fold_1", f"fold_{fold_a}")
                    

                    file_path = os.path.join(folder_path, file_name)
                    data = joblib.load(file_path)
                    key=f"{dataset}-{sentence_encoder_name}-{classifier_model}"
                    if key not in dict_to_save:
                        dict_to_save[key]={ "acc":[], "f1":[], "f1_m":[], "recall":[], "precision":[]}
                
                    epoch = np.argmax(data.f1_score_weighted['val'])
             
                    dict_to_save[key]["f1"].append(data.f1_score_weighted["test"][epoch])
                    dict_to_save[key]["acc"].append(data.accuracy["test"][epoch])
                    dict_to_save[key]["f1_m"].append(data.f1_score["test"][epoch])
                    dict_to_save[key]["recall"].append(data.recall_weighted["test"][epoch])
                    dict_to_save[key]["precision"].append(data.precision_weighted["test"][epoch])
                    
                   
                    #only going to visualize confusion matrices for fold 1 and TDOST-Basic
    #                 if fold_a ==1:
                    
                
    # for key, val in dict_to_save.items():
    
    
    for key in dict_to_save.keys():
        if "t_orange" in key:
            print(f"{key} {dict_to_save[key]}")
        # if "" in key:
                # f"'precision': {{'mean': {np.mean(dict_to_save[key]['precision'])}, 'std': {np.std(dict_to_save[key]['precision'])}}}}}")

    # for dataset, metrics in dict_to_save.items():

    # for key, val in averages_emb_tdost_basic.items():
    #     if 's_aruba' in key: 
            
            

    # # print(averages_emb_tdost_basic_df)




    

            

if __name__=="__main__":
    folder_path = "./layout_agnostic_har/saved_logs/Oct-27-2024"
    # for embedding_type in ["tdost_basic", "tdost_temporal", "tdost_llm", "tdost_llm_temporal"]:
    for embedding_type in ["tdost_llm"]:
        print("emb", embedding_type)
        process(folder_path,embedding_type)

