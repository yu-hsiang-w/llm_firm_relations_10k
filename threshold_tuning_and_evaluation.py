import argparse
import os
import json
import pickle
import torch
import faiss
import numpy as np
import logging

logger = logging.getLogger(__name__)

def create_faiss_index(embeddings):
    d = embeddings.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(embeddings)
    return index

def search_index(index, query_embedding, k):
    distances, indices = index.search(query_embedding, k)
    return indices, distances

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument('--encoder_model', type=str, default="our_financial_encoder", choices=["our_financial_encoder", "contriever", "dpr", "finbert"])

    args = parser.parse_args()

    with open('ticker_cik_conversion_tables/cik_to_ticker.json', 'r') as file:
        cik_to_ticker = json.load(file)

    keys_list = list(cik_to_ticker.keys())
    
    # Load the data
    with open(f"10K_paragragh_embeddings/10K_paragragh_embeddings_{args.encoder_model}.pkl", 'rb') as f:
        para_info = pickle.load(f)

    years = ['2020', '2021', '2022', '2023']
    similarity_thresholds = [0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6]
    best_correlation = [0, 0, 0, 0]
    for similarity_threshold in similarity_thresholds:
        current_correlation = [0, 0, 0, 0]
        for year in years:

            #logger.info(f"Starting: {year} ({args.encoder_model})")

            # Filter the entries to keep only those whose ids start with "2022"
            filtered_para_info = [item for item in para_info if item[2].startswith(year)]
            filtered_para_info2 = [item for item in filtered_para_info if item[2].split('_')[2] in keys_list]
            filtered_para_info3 = [item for item in filtered_para_info2 if (item[2].split('_')[4] == "item1") or (item[2].split('_')[4] == "item1a") or (item[2].split('_')[4] == "item7a")]

            # Extract embeddings, texts, and ids from the filtered data
            final_embeddings = np.vstack([item[1] for item in filtered_para_info3]).astype('float32')
            final_texts = [item[0] for item in filtered_para_info3]
            final_ids = [item[2] for item in filtered_para_info3]

            # Create a FAISS index
            index = create_faiss_index(final_embeddings)

            relation_graph = {outer_key: {inner_key: 0 for inner_key in keys_list} for outer_key in keys_list}
            firm_number_of_paras = {key: 0 for key in keys_list}
            intersection_paras = {key: set() for key in keys_list}

            #First Loop
            for i in range(len(final_ids)):
                cik = final_ids[i].split('_')[2]
                firm_number_of_paras[cik] = firm_number_of_paras[cik] + 1
            
            #Second Loop
            # Define batch size and other parameters
            batch_size = 512
            k = 5000
            threshold = similarity_threshold

            # Iterate over the embeddings in batches
            for batch_start in range(0, len(final_embeddings), batch_size):
                batch_end = min(batch_start + batch_size, len(final_embeddings))
                batch_embeddings = np.array(final_embeddings[batch_start:batch_end])
                batch_ids = final_ids[batch_start:batch_end]

                # Perform batch search
                similar_indices, similar_scores = search_index(index, batch_embeddings, k)

                for i, (indices, scores) in enumerate(zip(similar_indices, similar_scores)):
                    cik = batch_ids[i].split('_')[2]

                    similar_ids = [final_ids[int(idx)] for idx, score in zip(indices, scores) if score > threshold]

                    if len(similar_ids) == k:
                        logger.info("Exceed")
                        return

                    for similar_id in similar_ids:
                        if similar_id.split('_')[2] != cik:
                            intersection_paras[cik].add(similar_id)

            #Third Loop
            for key in intersection_paras:
                connected_firms_dict = {}
                for item in intersection_paras[key]:
                    if item.split('_')[2] not in connected_firms_dict:
                        connected_firms_dict[item.split('_')[2]] = 1
                    else:
                        connected_firms_dict[item.split('_')[2]] = connected_firms_dict[item.split('_')[2]] + 1
                for connected_firm in connected_firms_dict:
                    relation_graph[key][connected_firm] = relation_graph[key][connected_firm] + connected_firms_dict[connected_firm]
                    relation_graph[connected_firm][key] = relation_graph[connected_firm][key] + connected_firms_dict[connected_firm]

            #Forth Loop
            for key1 in relation_graph:
                for key2 in relation_graph[key1]:
                    number_of_union = firm_number_of_paras[key1] + firm_number_of_paras[key2]
                    relation_graph[key1][key2] = relation_graph[key1][key2] / number_of_union

            #Fifth Loop
            for key1 in relation_graph:
                for key2 in relation_graph[key1]:
                    if key1 == key2:
                        relation_graph[key1][key2] = 1

            file = f'CAVDSR_results/CAVDSR_{year}.json'

            with open(file, 'r') as f1:
                data = json.load(f1)

            relation_vec = []
            absolute_return_correlation_vec = []

            for key1 in data:
                for key2 in data[key1]:
                    relation_vec.append(relation_graph[key1][key2])
                    absolute_return_correlation_vec.append(data[key1][key2])

            # Convert lists to numpy arrays
            array1 = np.array(relation_vec)
            array2 = np.array(absolute_return_correlation_vec)

            # Calculate the correlation coefficient
            correlation = np.corrcoef(array1, array2)[0, 1]

            if year == '2020':
                current_correlation[0] = correlation
            if year == '2021':
                current_correlation[1] = correlation
            if year == '2022':
                current_correlation[2] = correlation
            if year == '2023':
                current_correlation[3] = correlation

        if (sum(current_correlation) > sum(best_correlation)):
            best_correlation[0] = current_correlation[0]
            best_correlation[1] = current_correlation[1]
            best_correlation[2] = current_correlation[2]
            best_correlation[3] = current_correlation[3]
            logger.info(f'The current best threshold is {similarity_threshold} and the best correlations are {best_correlation}')
        else:
            logger.info(f'The current threshold is {similarity_threshold} and the correlations are {current_correlation}')

    logger.info("Finished")

                        
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    main()