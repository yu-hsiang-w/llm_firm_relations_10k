import argparse
import json
import logging
import numpy as np

logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--year', type=int, default=2020, choices=[2020, 2021, 2022, 2023])
    parser.add_argument('--encoder_model', type=str, default="our_financial_encoder", choices=["our_financial_encoder", "contriever", "dpr", "finbert"])

    args = parser.parse_args()

    file1 = f"firm_relation_graphs/firms_relation_graph_{args.year}_{args.encoder_model}.json"
    file2 = f"CAVDSR_results/CAVDSR_{args.year}.json"

    with open(file1, 'r') as f1:
        data1 = json.load(f1)

    with open(file2, 'r') as f2:
        data2 = json.load(f2)

    relation_vec = []
    absolute_return_correlation_vec = []

    for key1 in data1:
        for key2 in data1[key1]:
            relation_vec.append(data1[key1][key2])
            absolute_return_correlation_vec.append(data2[key1][key2])

    # Convert lists to numpy arrays
    array1 = np.array(relation_vec)
    array2 = np.array(absolute_return_correlation_vec)

    # Calculate the correlation coefficient
    correlation = np.corrcoef(array1, array2)[0, 1]

    logger.info(f"Correlation coefficient for year {args.year}, model {args.encoder_model}: {correlation}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    main()