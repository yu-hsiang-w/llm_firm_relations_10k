import argparse
import csv
import os
import json

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument('--year', type=str, default="2020", choices=["2020", "2021", "2022", "2023"])

    args = parser.parse_args()

    with open('ticker_cik_conversion_tables/cik_to_ticker.json', 'r') as file:
        cik_to_ticker = json.load(file)

    keys_list = list(cik_to_ticker.keys())

    relation_graph = {outer_key: {inner_key: 0 for inner_key in keys_list} for outer_key in keys_list}

    with open('ticker_cik_conversion_tables/ticker_to_cik.json', 'r') as file:
        ticker_to_cik = json.load(file)

    # Open the CSV file
    with open('10K_direct_mention_counts.csv', mode='r') as file:
        # Create a CSV reader object
        csv_reader = csv.reader(file)
        
        # Iterate through the rows in the CSV file
        for row in csv_reader:
            if (row[2] == args.year) and (row[0] in ticker_to_cik) and (row[1] in ticker_to_cik):
                relation_graph[ticker_to_cik[row[0]]][ticker_to_cik[row[1]]] = int(row[4])

    with open(f'direct_mention_relation_graphs/direct_mention_relation_graphs_{args.year}.json', 'w') as json_file:
        json.dump(relation_graph, json_file, indent=4)

if __name__ == "__main__":
    main()