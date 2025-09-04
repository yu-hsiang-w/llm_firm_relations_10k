import json
import os
import random
import re

# Set the random seed
random.seed(2024)

def contains_single_date(string):
    # Check if the string contains "December 31" or "January 1"
    if re.search(r'\b(?:December 31|January 1), \d{4}\b', string, re.IGNORECASE):
        return "NA"

    pattern = r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2}, \d{4}\b'
    
    # Find all occurrences of the date pattern in the string
    dates = re.findall(pattern, string, re.IGNORECASE)

    # Check if there is exactly one date in the string
    if len(dates) == 1:
        return dates[0]
    else:
        return "NA"

def remove_date_pattern(text):
    pattern = r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2}, \d{4}\b'
    modified_text = re.sub(pattern, '', text, flags=re.IGNORECASE)
    return modified_text

def random_crop_with_word_overlap(s, min_overlap=1):
    words = s.split()
    num_words = len(words)
    
    max_overlap = num_words - 2
    
    # Ensure the overlap is within the allowed range
    overlap = random.randint(min_overlap, max_overlap)
    
    # Randomly select a splitting point ensuring overlap
    split_index = random.randint(overlap + 1, num_words)
    
    # Create the two overlapping parts, ensuring the overlap
    part1 = ' '.join(words[:split_index])
    part2 = ' '.join(words[split_index - overlap:])
    
    return part1, part2


def append_data(existed_dataset, question, positive_ctxs_title, positive_ctxs_text, negative_ctxs_title, negative_ctxs_text, hard_negative_ctxs_title, hard_negative_ctxs_text):
    new_entry = {
        "question": question,
        "positive_ctxs": [{
            "title": positive_ctxs_title,
            "text": positive_ctxs_text
        }],
        "negative_ctxs": [{
            "title": negative_ctxs_title,
            "text": negative_ctxs_text,
        }],
        "hard_negative_ctxs": [{
            "title": hard_negative_ctxs_title,
            "text": hard_negative_ctxs_text,
        }]
    }

    existed_dataset.append(new_entry)

    return existed_dataset

def main():
    directory1 = "/output"
    firm_list = os.listdir(directory1)
    existed_dataset1 = []
    all_firms_special_dates = {}

    total_count = 0
    
    for firm in firm_list:
        special_dates = {}
        directory2 = os.path.join(directory1, firm)
        directory3 = os.path.join(directory2, "10-K")
        tenK_list = os.listdir(directory3)
        tenK_list = sorted(tenK_list)


        for tenK in tenK_list:
            if (tenK[:4] == "2018") or (tenK[:4] == "2019") or (tenK[:4] == "2020"):
                file_path = os.path.join(directory3, tenK)
                with open(file_path, 'r') as file:
                    for line in file:
                        data = json.loads(line)
                        if 'paragraph' in data:
                            concatenated_string = " ".join(data["paragraph"])
                            result = contains_single_date(concatenated_string)
                            number_ratio = (sum(1 for character in concatenated_string if character.isdigit())) / len(concatenated_string)
                            if (result != "NA") and (result in special_dates) and (number_ratio < 0.1):
                                special_dates[result].append(concatenated_string)
                            elif (result != "NA") and (result not in special_dates) and (number_ratio < 0.1):
                                special_dates[result] = [concatenated_string]

        for key, value in special_dates.items():
            special_dates[key] = list(set(value))

        if firm not in all_firms_special_dates:
            all_firms_special_dates[firm] = special_dates

    for firm, dic in all_firms_special_dates.items():
        for key, value in dic.items():
            if len(value) > 1 and len(value) < 6:
                if len(value) > 2:
                    for i in range(len(value)):
                        if i != (len(value) - 1):
                            first_view = value[i]
                            second_view = value[i+1]
                        elif i == (len(value) - 1):
                            first_view = value[i]
                            second_view = value[0]

                        first_view = remove_date_pattern(first_view)
                        second_view = remove_date_pattern(second_view)
                        
                        existed_dataset1 = append_data(
                            existed_dataset=existed_dataset1,
                            question=first_view,
                            positive_ctxs_title="",
                            positive_ctxs_text=second_view,
                            negative_ctxs_title="",
                            negative_ctxs_text="",
                            hard_negative_ctxs_title="",
                            hard_negative_ctxs_text=""
                        )

                elif len(value) == 2:
                    first_view = value[0]
                    second_view = value[1]

                    first_view = remove_date_pattern(first_view)
                    second_view = remove_date_pattern(second_view)                  
                    
                    existed_dataset1 = append_data(
                        existed_dataset=existed_dataset1,
                        question=first_view,
                        positive_ctxs_title="",
                        positive_ctxs_text=second_view,
                        negative_ctxs_title="",
                        negative_ctxs_text="",
                        hard_negative_ctxs_title="",
                        hard_negative_ctxs_text=""
                    )

    existed_dataset1 = random.sample(existed_dataset1, 9500)


    existed_dataset2 = []
    for firm in firm_list:
        directory2 = os.path.join(directory1, firm)
        directory3 = os.path.join(directory2, "10-K")
        tenK_list = os.listdir(directory3)
        tenK_list = sorted(tenK_list)


        for tenK in tenK_list:
            if (tenK[:4] == "2018") or (tenK[:4] == "2019") or (tenK[:4] == "2020"):
                file_path = os.path.join(directory3, tenK)
                with open(file_path, 'r') as file:
                    for line in file:
                        data = json.loads(line)
                        if 'paragraph' in data:
                            concatenated_string = " ".join(data["paragraph"])
                            words = concatenated_string.split()
                            if len(words) >= 3:
                                first_view, second_view = random_crop_with_word_overlap(concatenated_string)
                                existed_dataset2 = append_data(
                                    existed_dataset=existed_dataset2,
                                    question=first_view,
                                    positive_ctxs_title="",
                                    positive_ctxs_text=second_view,
                                    negative_ctxs_title="",
                                    negative_ctxs_text="",
                                    hard_negative_ctxs_title="",
                                    hard_negative_ctxs_text=""
                                )
    existed_dataset2 = random.sample(existed_dataset2, 9500)

    existed_dataset = existed_dataset1[:8500] + existed_dataset2[:8500]

    with open('contrastive_learning_dataset/contrastive_learning_data_training.json', 'w') as f:
        json.dump(existed_dataset, f, indent=2)

    existed_dataset = existed_dataset1[8500:] + existed_dataset2[8500:]

    with open('contrastive_learning_dataset/contrastive_learning_data_validation.json', 'w') as f:
        json.dump(existed_dataset, f, indent=2)
    

if __name__ == "__main__":
    main()