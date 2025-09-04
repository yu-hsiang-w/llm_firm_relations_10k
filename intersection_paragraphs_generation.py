import argparse
import json
import logging
import pickle

import faiss
import numpy as np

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

    parser.add_argument('--threshold', type=float)

    args = parser.parse_args()

    with open('ticker_cik_conversion_tables/cik_to_ticker.json', 'r') as file:
        cik_to_ticker = json.load(file)

    keys_list = list(cik_to_ticker.keys())
    
    # Load the data
    with open('10K_paragragh_embeddings/10K_paragragh_embeddings_our_financial_encoder.pkl', 'rb') as f:
        para_info = pickle.load(f)

    years = ['2020', '2021', '2022', '2023']
    for year in years:

        logger.info(f"Starting: year {year}")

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

        intersection_graph = {outer_key: {inner_key: set() for inner_key in keys_list} for outer_key in keys_list}
        intersection_combined_graph = {outer_key: {inner_key: None for inner_key in keys_list} for outer_key in keys_list}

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
                similar_texts = [final_texts[int(idx)] for idx, score in zip(indices, scores) if score > threshold]

                for similar_id, similar_text in zip(similar_ids, similar_texts):
                    if similar_id.split('_')[2] != cik:
                        intersection_graph[cik][similar_id.split('_')[2]].add(similar_text)

        for outer_key in intersection_graph:
            for inner_key in intersection_graph[outer_key]:
                intersection_graph[outer_key][inner_key] = list(intersection_graph[outer_key][inner_key])
        
        with open(f'firms_directed_shared_paragraphs/firms_directed_mrps_{year}.json', 'w') as json_file:
            json.dump(intersection_graph, json_file, indent=4)

        for outer_key in intersection_combined_graph:
            for inner_key in intersection_combined_graph[outer_key]:
                intersection_combined_graph[outer_key][inner_key] = intersection_graph[outer_key][inner_key] + intersection_graph[inner_key][outer_key]

        with open(f'firms_undirected_shared_paragraphs/firms_undirected_mrps_{year}.json', 'w') as json_file:
            json.dump(intersection_combined_graph, json_file, indent=4)

                        
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    main()