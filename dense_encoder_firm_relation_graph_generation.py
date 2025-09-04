import argparse
import json
import logging
import pickle

import numpy as np
import faiss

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
    parser.add_argument('--threshold', type=float)

    args = parser.parse_args()

    with open('ticker_cik_conversion_tables/cik_to_ticker.json', 'r') as file:
        cik_to_ticker = json.load(file)

    keys_list = list(cik_to_ticker.keys())
    
    # Load the data
    with open(f"10K_paragragh_embeddings/10K_paragragh_embeddings_{args.encoder_model}.pkl", 'rb') as f:
        para_info = pickle.load(f)

    years = ['2020', '2021', '2022', '2023']
    for year in years:
        logger.info(f"Starting: year {year} ({args.encoder_model})")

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

        for i in range(len(final_ids)):
            cik = final_ids[i].split('_')[2]
            firm_number_of_paras[cik] = firm_number_of_paras[cik] + 1
        
        # Define batch size and other parameters
        batch_size = 512
        k = 5000
        threshold = args.threshold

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
                    print("Exceed")
                    return

                for similar_id in similar_ids:
                    if similar_id.split('_')[2] != cik:
                        intersection_paras[cik].add(similar_id)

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

        for key1 in relation_graph:
            for key2 in relation_graph[key1]:
                number_of_union = firm_number_of_paras[key1] + firm_number_of_paras[key2]
                relation_graph[key1][key2] = relation_graph[key1][key2] / number_of_union

        for key1 in relation_graph:
            for key2 in relation_graph[key1]:
                if key1 == key2:
                    relation_graph[key1][key2] = 1

        with open(f"firm_relation_graphs/firms_relation_graph_{year}_{args.encoder_model}_{args.threshold}.json", 'w') as json_file:
            json.dump(relation_graph, json_file, indent=4)
        
        logger.info(f"Finishing: year {year} ({args.encoder_model})")

                        
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    main()