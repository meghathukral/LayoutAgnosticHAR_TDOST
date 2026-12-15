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
        
        
        
        if  info_map['fold']=="1" and info_map["emb"]==embedding_type and info_map["method"]=='finetuning':
            dataset = info_map['dataset']
            encoder_name = info_map['encoder_name']
      
            
            data = joblib.load(file_path)
            f1=  max(data.f1_score_weighted["val"])
            acc=  max(data.accuracy["val"])
            if np.isnan(f1):
                print(f1)
                
            if dataset not in perf:
                perf[dataset]={encoder_name:{"f1":0.0, "acc":0.0}}
            if perf[dataset][encoder_name]["f1"] < f1:
                perf[dataset][encoder_name]['f1']= f1
                perf[dataset][encoder_name]['acc']= acc
                perf[dataset][encoder_name]['best_params']=info_map
                


    sentence_encoder_name ="all-distilroberta-v1"
    classifier_model ="bilstm"
            
    dict_to_save = {}            

    for dataset in  perf.keys():
        
    
        best_params = perf[dataset][sentence_encoder_name]["best_params"]
        for fold_a in [1,2,3]:
            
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
                

    for key in dict_to_save.keys():
        if "" in key:
            print(f"{key}: {{'acc': {{'mean': {np.mean(dict_to_save[key]['acc'])}, 'std': {np.std(dict_to_save[key]['acc'])}}}, "
                f"'f1': {{'mean': {np.mean(dict_to_save[key]['f1'])}, 'std': {np.std(dict_to_save[key]['f1'])}}}, "
                f"'recall': {{'mean': {np.mean(dict_to_save[key]['recall'])}, 'std': {np.std(dict_to_save[key]['recall'])}}}, "
                f"'precision': {{'mean': {np.mean(dict_to_save[key]['precision'])}, 'std': {np.std(dict_to_save[key]['precision'])}}}}}")
   



    #Re-initialize dictionaries to collect results for each dataset

    # # Parse the data for 'emb tdost_basic'
    # for key, metrics in dict_to_save.items():
    #     for dataset in perf.keys():
    #         if dataset in key:
    #             for metric in ['acc', 'f1', 'recall', 'precision']:

    # Create a DataFrame with averages for 'emb tdost_basic'
    # for dataset, metrics in results_emb_tdost_basic.items():

    # # print(averages_emb_tdost_basic)

    # # print(averages_emb_tdost_basic_df)
    
    # for key, val in averages_emb_tdost_basic.items():
    #     if "s_kyoto7" in key:

 
if __name__=="__main__":
    folder_path = "./layout_agnostic_har/saved_logs/fine_naive_cpc_final_major_revision"
    embedding_type="tdost_llm"
    print("emb", embedding_type)
    process(folder_path,embedding_type)

    # for embedding_type in ["tdost_basic", "tdost_temporal", "tdost_llm",  "tdost_llm_temporal"]:
    #     for shots in [10]:
            