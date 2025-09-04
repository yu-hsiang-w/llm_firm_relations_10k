import argparse
import csv
import json
import os

import numpy as np

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument('--year', type=int, default=2020, choices=[2020, 2021, 2022, 2023])

    args = parser.parse_args()

    with open('ticker_cik_conversion_tables/cik_to_ticker.json', 'r') as file:
        cik_to_ticker = json.load(file)
    
    path = "/historical_stock_price_data"
    all_files = os.listdir(path)
    firm_absolute_returns = {}
    for file in all_files:
        if file.split('.')[0] in cik_to_ticker:
            temp_list = []
            with open(f'{path}/{file}', mode='r', newline='', encoding='utf-8') as csv_file:
                reader = csv.reader(csv_file)
                for row in reader:
                    if row[0].startswith(f'{args.year}'):
                        temp_list.append(row[4])
            temp_list = [float(x) for x in temp_list]
            absolute_return = [abs((temp_list[i] - temp_list[i-1]) / temp_list[i-1]) for i in range(1, len(temp_list))]
            firm_absolute_returns[file.split('.')[0]] = absolute_return

    correlation_dict = {}

    for key1 in firm_absolute_returns:
        correlation_dict[key1] = {}
        for key2 in firm_absolute_returns:
            # Calculate the correlation between the lists
            correlation = np.corrcoef(firm_absolute_returns[key1], firm_absolute_returns[key2])[0, 1]
            correlation_dict[key1][key2] = correlation

    with open(f'CAVDSR_results/CAVDSR_{args.year}.json', 'w') as json_file:
        json.dump(correlation_dict, json_file, indent=4)
    

if __name__ == "__main__":
    main()