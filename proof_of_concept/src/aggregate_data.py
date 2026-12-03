"""
aggregates data from all 3 pecan street csv files into 1 dataset to be used for ML training
each csv file contains data on only ~25 houses each.
if we want to train models on pecan street data, we need more than 25 houses, so we need to use more
all 3 gives us roughly 75 houses to work with.
"""

import csv
import sys
import random

newyork = "15minute_data_newyork.csv"
austin = "15minute_data_austin.csv"
california = "15minute_data_california.csv"
# id's of all houses in each dataset 
newyork_houses = [
    27, 142, 387, 558, 914, 950, 1222, 1240, 1417, 2096, 2318, 2358, 3000, 3488, 3517, 3700, 3996, 4283, 4550, 5058, 5587, 5679, 5982, 5997, 9053]
austin_houses = [661, 1642, 2335,2361,2818,3039,3456,3538,4031,4373,4767,5746,6139,7536,7719,7800,7901,7951,8156,8386,8565,9019,9160,9278,9922]
california_houses = [203,1450,1524,1731,2606,3687,3864,3938,4495,4934,5938,6377,6547,7062,7114,8061,8342,8574,8733,9213,9612,9775,9836]
# outliers we ignore
ignore_houses = [9019]
ignore_cols = [
    "local_15min",
    "leg1v",
    "leg2v",
    "grid",
    "air2",
    "air3",
    "airwindowunit1",
    "aquarium1",
    "bathroom2",
    "battery1",
    "bedroom3",
    "bedroom4",
    "bedroom5",
    "car2",
    "circpump1",
    "diningroom1",
    "diningroom2",
    "furnace2",
    "garage2",
    "heater2",
    "heater3",
    "housefan1",
    "icemaker1",
    "jacuzzi1",
    "kitchen2",
    "lights_plugs4",
    "lights_plugs5",
    "lights_plugs6",
    "livingroom2",
    "outsidelights_plugs1",
    "outsidelights_plugs2",
    "oven2",
    "pool1",
    "pool2",
    "poollight1",
    "poolpump1",
    "refrigerator2",
    "security1",
    "sewerpump1",
    "shed1",
    "solar2",
    "sprinkler1",
    "sumppump1",
    "waterheater2",
    "winecooler1"
]

csv_data = [] # residential fields and 1 ev peak load 

def sanitize_res(row, new_row):
    for k,v in row.items(): # turn blanks into 0's 
        if v == '': row[k] = 0
        if k not in ignore_cols or k != "car1" or k != "car2":
            new_row[k] = row[k]
    return new_row

def sanitize_ev(row, new_row): # we only need the 2 car columns here
    # todo. make this a sum
    new_row["car1"] = row["car1"]
    #new_row["car2"] = row["car2"]
    # turn blanks into 0's 
    if new_row["car1"] == '':
            new_row["car1"] = 0
    #if new_row["car2"] == '':
           # new_row["car2"] = 0
    return new_row

def sum_res(row):
    sum = 0.0
    for k, v in row.items():
        if k == "dataid" or k in ignore_cols or v == '' or k =="car1" or k=="car2":
            continue
        sum+= float(v)
    #print(sum)
    return sum

def sum_ev(row):
    sum = 0.0
    if row["car1"] != '': sum += float(row["car1"])
    #if row["car2"] != '': sum += float(row["car2"])
    #print(f"{row} {row['car1']} {row['car2']} {sum}")
    return sum

def peak_demand(data, house_num):
    new_row = {"dataid": house_num}
    max_res =0.0
    max_ev = 0.0

    for row in data:
        #print(f"dataid: {row['dataid']} house_num: {house_num} equal: {int(row['dataid']) == house_num}")
        if int(row["dataid"]) != house_num: continue # only include the given house number

        #print(f"row: {row}")
        ev_load = sum_ev(row)
        res_load = sum_res(row)
        if ev_load > max_ev:
            maxc_ev = ev_load
            #new_row = sanitize_ev(row, new_row)
            #print(ev_load)
            new_row["EV"] = ev_load
        if res_load > max_res:
            max_res = res_load
            new_row = sanitize_res(row, new_row)
    #print(new_row["EV"])
    return new_row

def append_to_csv(row):
    csv_data.append(list(row.items())) # converts the dict to a list to store into csv later

def to_csv():
    with open("aggregate.csv", mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerows(csv_data)

def from_csv(file):
    try:
        with open(file, "r") as f:
            data = list(csv.DictReader(f))
            return data
    except FileNotFoundError:
        print(f"Couldnt open {file}. make sure to add the 3 csv files to the directory")
        sys.exit()

def pop_bad_rows(data):
    for row in data:
        for col in ignore_cols:
            row.pop(col)
        #row.pop("local_15min")
        #row.pop("leg1v")
        #row.pop("leg2v")
        #row.pop("grid")
        #row.pop("dataid")
        #row.pop("car1")
        #row.pop("car2")
        row["EV"] = 0.0
    return data

if __name__ == '__main__':

    # create keys for the csv 
    data = from_csv(newyork)
    data = pop_bad_rows(data)
    data_keys = data[0]
    #print(data_keys.keys())
    asc = {k: v for k, v in sorted(data_keys.items(), key=lambda item: item[0])}
    csv_data.append(list(asc.keys())) # add the keys

    # newyork
    for house_num in newyork_houses:
        if house_num in ignore_houses: continue
        peak = peak_demand(data, house_num)
        asc = {k: v for k, v in sorted(peak.items(), key=lambda item: item[0])}# sort
        csv_data.append(list(asc.values()))
    print("done NY")

    # austin
    data = from_csv(austin)
    data = pop_bad_rows(data)
    for house_num in austin_houses:
        if house_num in ignore_houses: continue
        peak = peak_demand(data, house_num)
        asc = {k: v for k, v in sorted(peak.items(), key=lambda item: item[0])}# sort
        csv_data.append(list(asc.values()))
    print("done austin")

    # california 
    data = from_csv(california)
    data = pop_bad_rows(data)
    for house_num in california_houses:
        if house_num in ignore_houses: continue
        peak = peak_demand(data, house_num)
        asc = {k: v for k, v in sorted(peak.items(), key=lambda item: item[0])}# sort
        csv_data.append(list(asc.values()))
    print("done cali")

    # the data is currently ordered by location. different weather patterns
    #random.shuffle(csv_data)

    to_csv()

