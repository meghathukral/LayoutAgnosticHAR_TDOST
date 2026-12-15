import os
import meter
import joblib
import numpy as np
import pandas as pd

def process_fold1(folder_path, embedding_type):
    perf={}
    for file_name in os.listdir(folder_path):
       
        file_path = os.path.join(folder_path, file_name)
        parts = file_name.split("_")
        info_map = {}
        
        if "gpt" in parts:
           
            info_map['dataset']= parts[0]
            info_map['emb'] =  parts[2] + "_" +parts[3]
            info_map['method'] =  parts[5]
            info_map['fold'] =  parts[7]
            info_map['lr'] = parts[9]
            info_map['wd'] = parts[11]
            info_map['batch_size'] = parts[13]
            info_map['encoder_name'] = parts[14]
            info_map['classifier_model'] = parts[15]
            
        else:
            

            info_map['dataset']= parts[0]
            info_map['emb'] =  parts[2] 
            info_map['method'] =  parts[4]
            info_map['fold'] =  parts[6]
            info_map['lr'] = parts[8]
            info_map['wd'] = parts[10]
            info_map['batch_size'] = parts[12]
            info_map['encoder_name'] = parts[13]
            info_map['classifier_model'] = parts[14]

        if info_map["wd"]=='0':
            info_map["wd"]='0.0'
        
        if  info_map['fold']=="1" and info_map["emb"]==embedding_type and info_map["method"]=='finetuning':
            dataset = info_map['dataset']
            encoder_name = info_map['encoder_name']
            classifier_model = info_map['classifier_model']
            if classifier_model =='convlstm':
                continue
      
            
            data = joblib.load(file_path)
            f1=  max(data.f1_score_weighted["val"])
            acc=  max(data.accuracy["val"])
            f1_m = max(data.f1_score["val"])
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
                
    

    return perf


def process(folder_path, perf):
     

    
            
    dict_to_save = {}       
    datasets =    ['milan', 'cairo', 'aruba', 'kyoto7' ,'orange'] 

    sent_encoders = [ "all-distilroberta-v1"]
    classifier_models = ['bilstm'] 

    for dataset in datasets:
        for sentence_encoder_name in sent_encoders:
            for classifier_model in classifier_models:
                best_params = perf[dataset][sentence_encoder_name][classifier_model]["best_params"]
                
                for fold_a in [1,2,3]:
                
                    file_name = "{dataset}_emb_{emb}_method_{method}_fold_{fold}_lr_{lr}_wd_{wd}_bs_{batch_size}_{encoder_name}_{classifier_model}_pretrained_eval_log.pkl".format(**best_params)
                    file_name = file_name.replace("fold_1", f"fold_{fold_a}")
                    

                    file_path = os.path.join(folder_path, file_name)
         
                    data = joblib.load(file_path)
                    key=f"{dataset}-{sentence_encoder_name}-{classifier_model}"
                    
                
                    
                    epoch = np.argmax(data.f1_score_weighted['val'])
                    if key not in dict_to_save:
                        dict_to_save[key]={ "acc":[], "f1":[], "f1_m":[], "recall":[], "precision":[]}
                
                    dict_to_save[key]["f1"].append(data.f1_score_weighted["test"][epoch])
                    dict_to_save[key]["acc"].append(data.accuracy["test"][epoch])
                    dict_to_save[key]["f1_m"].append(data.f1_score["test"][epoch])
                    dict_to_save[key]["recall"].append(data.recall_weighted["test"][epoch])
                    dict_to_save[key]["precision"].append(data.precision_weighted["test"][epoch])
                
    print(dict_to_save)
    
    assert 1==0 
                
    for key in dict_to_save.keys():
        if "" in key:
            print(f"{key}: {{'acc': {{'mean': {np.mean(dict_to_save[key]['acc'])}, 'std': {np.std(dict_to_save[key]['acc'])}}}, "
                f"'f1': {{'mean': {np.mean(dict_to_save[key]['f1'])}, 'std': {np.std(dict_to_save[key]['f1'])}}}, "
                f"'recall': {{'mean': {np.mean(dict_to_save[key]['recall'])}, 'std': {np.std(dict_to_save[key]['recall'])}}}, "
                f"'precision': {{'mean': {np.mean(dict_to_save[key]['precision'])}, 'std': {np.std(dict_to_save[key]['precision'])}}}}}")

    



    # for dataset, metrics in dict_to_save.items():

    # # print(averages_emb_tdost_basic)

    # # print(averages_emb_tdost_basic_df)

            

if __name__=="__main__":
    folder_path = "./in_domain_har/saved_logs/final_major_revision"

    for embedding_type in ["tdost_llm"]:
        print("emb", embedding_type)

        perf = process_fold1(folder_path,embedding_type)
        process(folder_path,perf)

