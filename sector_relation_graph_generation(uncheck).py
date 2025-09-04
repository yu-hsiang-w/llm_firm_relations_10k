import torch
from transformers import BertModel, AutoTokenizer, AutoModel
import random
import os
import json
import math
random.seed(2024)

import faiss
import numpy as np

from collections import Counter

import pickle

def main():
    with open('ticker_cik_conversion_tables/cik_to_ticker.json', 'r') as file:
        cik_to_ticker = json.load(file)

    keys_list = list(cik_to_ticker.keys())

    relation_graph = {outer_key: {inner_key: 0 for inner_key in keys_list} for outer_key in keys_list}

    with open('/home/ythsiao/fin.relation/metadata/spx_list.json', 'r') as file:
        industry_info = json.load(file)

    for key1 in relation_graph:
        for key2 in relation_graph[key1]:
            if industry_info[key1]["GICS Industry"] == industry_info[key2]["GICS Industry"]:
                relation_graph[key1][key2] = 1
            else:
                relation_graph[key1][key2] = 0

    print(len(relation_graph))

    with open('firms_relation_graph_industry.json', 'w') as json_file:
        json.dump(relation_graph, json_file, indent=4)

if __name__ == "__main__":
    main()