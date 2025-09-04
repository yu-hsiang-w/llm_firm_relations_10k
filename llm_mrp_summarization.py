from openai import OpenAI
import json
import time
import logging

logger = logging.getLogger(__name__)

def main():

    years = ['2020', '2021', '2022', '2023']
    for year in years:

        logger.info(f"Starting: year {year}")

        with open(f"firms_directed_mrps/firms_directed_mrps_{year}.json", 'r') as f1:
            intersection_matrix = json.load(f1)

        with open('ticker_cik_conversion_tables/cik_to_ticker.json', 'r') as file:
            cik_to_ticker = json.load(file)

        keys_list = list(cik_to_ticker.keys())

        summarization_matrix = {outer_key: {inner_key: None for inner_key in keys_list} for outer_key in keys_list}
        
        count = 0
        
        client = OpenAI()

        for outer_key in summarization_matrix:
            for inner_key in summarization_matrix[outer_key]:
                if (summarization_matrix[outer_key][inner_key] is None) and (outer_key != inner_key):
                    count = count + 1
                    intersection_paragraph1 = str(intersection_matrix[outer_key][inner_key])
                    intersection_paragraph2 = str(intersection_matrix[inner_key][outer_key])
                    if intersection_paragraph1 != "[]":
                        query_string = f'The following two lists represent similar risks from two different firms. Please summarize the key risks into a coherent and concise paragraph, combining both lists. Within the summary, use the HTML <strong> tag to highlight up to three important phrases or sentences. Additionally, select up to three relevant keywords from the combined text that represent central concepts or themes. The output should start with "Keywords:" followed by the selected keywords, separated by commas. After the keywords, leave a blank line before providing the summary. Ensure the format follows this structure: "Keywords: RiskA, RiskB, RiskC" followed by the paragraph with important phrases or sentences highlighted in bold using the <strong> tag.\n\n{intersection_paragraph1}\n\n{intersection_paragraph2}'
                        logger.info(query_string)
                        logger.info("")
                        
                        completion = client.chat.completions.create(
                            model="gpt-4o-mini",
                            messages=[
                                {"role": "system", "content": "You are a helpful assistant."},
                                {
                                    "role": "user",
                                    "content": query_string
                                }
                            ]
                        )

                        summarization_matrix[outer_key][inner_key] = completion.choices[0].message.content
                        summarization_matrix[inner_key][outer_key] = completion.choices[0].message.content
                        logger.info(completion.choices[0].message.content)
                        logger.info("")
                        logger.info("")
                        logger.info("")
                        logger.info("")
                        logger.info("")
                    else:
                        summarization_matrix[outer_key][inner_key] = "No Common Risk Found"
                        summarization_matrix[inner_key][outer_key] = "No Common Risk Found"

                    if count % 100 == 0:
                        with open(f'firms_relation_summarization/firms_relation_summarization_{year}.json', 'w') as json_file:
                            json.dump(summarization_matrix, json_file, indent=4)

        break
                    
                

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    main()