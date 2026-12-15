import argparse
import numpy as np
from collections import Counter

arubaDict = {0 : "Other", 1 : "Bed_to_Toilet", 2 : "Eat", 3 : "Enter_Home", 4 : "Housekeeping", 5 : "Leave_Home", 6 : "Meal_Preparation", 7 : "Relax", 8 : "Resperate", 9 : "Sleeping", 10 : "Wash_Dishes", 11 : "Work"}
milanDict = {0 : "Other", 1 : "Bed_to_Toilet", 2 : "Chores", 3 : "Desk_Activity", 4 : "Dining_Rm_Activity", 5 : "Evening_Meds", 6 : "Guest_Bathroom", 7 : "Kitchen_Activity", 8 : "Leave_Home", 9 : "Master_Bathroom", 10 : "Master_Bedroom_Activity", 11 : "Meditate", 12 : "Morning_Meds", 13 : "Read", 14 : "Sleep", 15 : "Watch_TV"}
cairoDict = {0 : "Other", 1 : "Bed_to_Toilet", 2 : "Breakfast", 3 : "Dinner", 4 : "Laundry", 5 : "Leave_Home", 6 : "Lunch", 7 : "Night_Wandering", 8 : "R1_Sleep", 9 : "R1_Wake", 10 : "R1_Work_in_Office", 11 : "R2_Sleep", 12 : "R2_Take_Meds", 13 : "R2_Wake"}
kyoto7Dict = {0: "Other", 1: "Clean", 2: "Meal_Preparation", 3: "R1_Bed_to_Toilet", 4: "R1_Personal_Hygiene", 5: "R1_Sleep", 6: "R1_Work", 7: "R2_Bed_to_Toilet", 8: "R2_Personal_Hygiene", 9: "R2_Sleep", 10: "R2_Work", 11: "Study", 12: "Wash_Bathtub", 13: "Watch_TV"}

orangeDict = {0: "Other", 1: "Bathroom|Cleaning", 2: "Bathroom|Showering", 3: "Bathroom|Using_the_sink", 4: "Bathroom|Using_the_toilet", 5: "Bedroom|Cleaning", 6: "Bedroom|Dressing", 7: "Bedroom|Napping", 8: "Bedroom|Reading", 9: "Entrance|Entering", 10: "Entrance|Leaving", 11: "Kitchen|Cleaning", 12: "Kitchen|Cooking", 13: "Kitchen|Preparing", 14: "Kitchen|Washing_the_dishes", 15: "Living_room|Cleaning", 16: "Living_room|Computing", 17: "Living_room|Eating", 18: "Living_room|Watching_TV", 19: "Office|Cleaning", 20: "Office|Computing", 21: "Office|Watching_TV", 22: "Staircase|Going_down", 23: "Staircase|Going_up", 24: "Toilet|Using_the_toilet"}

translateDict = {"Other" : 0, "Relax" : 1, "Cook" : 2, "Leave_Home" : 3, "Enter_Home" : 4, "Sleep" : 5, "Eat" : 6, "Work" : 7, "Bed_to_Toilet" : 8, "Bathing" : 9, "Take_Medicine" : 10, "Wash_Dishes" : 7, "Housekeeping" : 7, "Resperate" : 0, "Meal_Preparation" : 2, "Sleeping" : 5, "Eating" : 6, "Kitchen_Activity" : 2, "Guest_Bathroom" : 9, "Read" : 1, "Master_Bathroom" : 9, "Master_Bedroom_Activity" : 0, "Watch_TV" : 1, "Desk_Activity" : 7, "Morning_Meds" : 10, "Chores" : 7, "Dining_Rm_Activity" : 6, "Evening_Meds" : 10, "Meditate" : 0, "Night_Wandering" : 0, "R1_Wake" : 0, "R2_Wake" : 0, "R2_Sleep" : 5, "R1_Sleep" : 5, "Breakfast" : 6, "R1_Work_in_Office" : 7, "R2_Take_Meds" : 10, "Dinner" : 6, "Lunch" : 6, "Laundry" : 7, "Clean": 7, "R1_Bed_to_Toilet": 8, "R1_Personal_Hygiene": 11, "R2_Bed_to_Toilet": 8, "R2_Personal_Hygiene": 11, "R2_Work": 7, "Study": 0, "Wash_Bathtub": 0, "R1_Work": 7,
                 "Bathroom|Cleaning": 7, "Bathroom|Showering": 9, "Bathroom|Using_the_sink": 11, "Bathroom|Using_the_toilet": 11, "Bedroom|Cleaning": 7, "Bedroom|Dressing": 0, "Bedroom|Napping": 5, "Bedroom|Reading": 1, "Entrance|Entering": 4, "Entrance|Leaving": 3, "Kitchen|Cleaning": 7, "Kitchen|Cooking": 2, "Kitchen|Preparing": 2, "Kitchen|Washing_the_dishes": 7, "Living_room|Cleaning": 7, "Living_room|Computing": 7, "Living_room|Eating": 6, "Living_room|Watching_TV": 1, "Office|Cleaning": 7, "Office|Computing": 7, "Office|Watching_TV": 1, "Staircase|Going_down": 0, "Staircase|Going_up": 0, "Toilet|Using_the_toilet": 11}



npy_path = "./npy/pre-segmented"   # overridden by --npy_path
def open_raw_data_file(path):

    data = np.load(path, allow_pickle=True)

    return data

def convert_num_labels_to_text_labels(labels, datasetDict):

    text_labels = []

    for num_label in labels:
        text_labels.append(datasetDict[num_label])

    text_labels = np.array(text_labels)

    return text_labels

def convert_text_labels_to_global_labels(labels, translateDict):

    global_labels = []

    for text_label in labels:
        global_labels.append(translateDict[text_label])

    global_labels = np.array(global_labels)

    return global_labels

def merge_classes(dataset_name):

    labels = open_raw_data_file(f"{npy_path}/{dataset_name}-y.npy")

    if dataset_name == "aruba":
        text_labels = convert_num_labels_to_text_labels(labels, arubaDict)
    elif dataset_name == "milan":
        text_labels = convert_num_labels_to_text_labels(labels, milanDict)
    elif dataset_name == "cairo":
        text_labels = convert_num_labels_to_text_labels(labels, cairoDict)
    elif dataset_name == "kyoto7":
        text_labels = convert_num_labels_to_text_labels(labels, kyoto7Dict)
    elif dataset_name == "orange":
        text_labels = convert_num_labels_to_text_labels(labels, orangeDict)
    else:
        print("Dataset Not Incorporated Here!")

    global_labels = convert_text_labels_to_global_labels(text_labels, translateDict)

    print("Dataset:\t" + str(dataset_name))
    print(Counter(global_labels))

    np.save(f"{npy_path}/{dataset_name}-global_labels.npy", global_labels)


# Main.
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Merge per-house activity labels into the shared label space.')
    parser.add_argument('--datasets', type=str, nargs='+',
                        default=["aruba", "milan", "cairo"],
                        help='name(s) of the house(s) to process')
    parser.add_argument('--npy_path', type=str, default="./npy/pre-segmented",
                        help='directory holding <house>-y.npy, where the merged '
                             'labels are also written')
    args = parser.parse_args()

    npy_path = args.npy_path

    # Merge the classes as per DeepCASAS
    for dataset_name in args.datasets:
        merge_classes(dataset_name)