import os
import joblib
import numpy as np

folder = "./layout_agnostic_har/final_perf_files"

for embedding_type in ['tdost_basic']:
    print(embedding_type)  
    for file_name in  os.listdir(folder):              
        for dataset in [ "s_aruba", "s_milan", "s_cairo", "s_kyoto7"]:


            f1={}
            acc={}
        

            if file_name == f"{embedding_type}_naive_perf.joblib" :
                print(dataset)
                data = joblib.load(os.path.join(folder, file_name))
                
                for key in data.keys():
                    
                    if dataset in key:
                        
                        target = key.split("_")[1]
                       
                        if target not in f1:
                            f1[target]=[]
                            acc[target]=[]
                            
                        f1[target].append(data[key]["f1"])
                        acc[target].append(data[key]["acc"])
                        

                print("F1 ", f1)
                print("Acc ", acc)
                # for key in f1.keys():
                    
# for embedding_type in ['tdost_basic', 'tdost_temporal', 'tdost_llm', 'tdost_llm_temporal']:
#     for file_name in  os.listdir(folder):              
#         for dataset in [ "s_cairo"]:

#             if file_name ==f"{embedding_type}_shots_10_naive_perf.joblib":
            

                
            
#                 for key in data.keys():
                    
                    
#                     if dataset in key:
                        
                        
                        
                        
#                         if target not in f1:
                            
#                         if f"fold_{fold}" not in f1[target]:
                            
#                 # print(f1)
#                 # assert 1==0
                
#                 for key , val_acc in acc.items():
                    
#                     for fold in val_acc.keys():
                        
                    
        