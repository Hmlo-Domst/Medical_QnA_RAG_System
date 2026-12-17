import os
import xml.etree.ElementTree as ET

import pandas as pd

# 1. DEFINITIVE TOPIC MAPPING DICTIONARY
TOPIC_MAPPING = {
    "1_CancerGov_QA": "cancer",
    "2_GARD_QA": "Genetic_and_Rare_Diseases",
    "3_GHR_QA": "Genetics_Home_Reference",
    "4_MPlus_Health_Topics_QA": "others",
    "5_NIDDK_QA": "Diabetes_Digestive_Kidney",
    "6_NINDS_QA": "Neurological_Disorders_Stroke",
    "7_SeniorHealth_QA": "seniorHealth",
    "8_NHLBI_QA_XML": "Heart_Lung_Blood",
    "9_CDC_QA": "Disease_Control_Prevention",
    "10_MPlus_ADAM_QA": "MPlus_ADAM_Encyclopedia",
    "11_MPlusDrugs_QA": "MPlus_Drugs",
    "12_MPlusHerbsSupplements_QA": "MPlus_Herbs_Supplements"
}

def parse_single_xml_file(file_path, clean_topic_name):
    """
    Parses a single XML file and safely extracts relevant columns.
    Extracts qtype directly from the Question tag attributes.
    """
    rows = []
    try:
        tree = ET.parse(file_path)
        root = tree.getroot()

        # Extract disease focus name safely from the <Focus> tag
        focus_element = root.find('Focus')
        focus_topic = focus_element.text.strip() if (focus_element is not None and focus_element.text is not None) else "Unknown"

        # Extract the source URL website attribute for future UI citations
        doc_url = root.attrib.get('url', 'Unknown').strip()

        # Loop through each QAPair block inside the file
        for qa_pair in root.findall('.//QAPair'):
            q_element = qa_pair.find('Question')
            a_element = qa_pair.find('Answer')

            # CRITICAL CORRECTION: Extract the qtype attribute from the q_element instead of qa_pair
            query_type = "unknown"
            if q_element is not None:
                query_type = q_element.attrib.get('qtype', 'unknown').strip()

            # Safe text retrieval checking to completely avoid the NoneType strip error
            question_str = q_element.text.strip() if (q_element is not None and q_element.text is not None) else ""
            answer_str = a_element.text.strip() if (a_element is not None and a_element.text is not None) else ""

            rows.append({
                "topic": clean_topic_name,   # Standardized category (e.g., 'cancer')
                "focus": focus_topic,        # Specific disease string
                "qtype": query_type,         # Extracted from <Question qtype="...">
                "question": question_str,    # User query text
                "answer": answer_str,        # Ground-truth context
                "url": doc_url               # Verification link for citations
            })

    except Exception as e:
        print(f"   [Error] Failed parsing file {os.path.basename(file_path)}: {e}")

    return rows

def batch_process_all_folders(master_dir, output_dir):
    """
    Scans folders dynamically, maps them to clean topic names,
    and saves isolated CSVs for each distinct medical category.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory at: {output_dir}")

    for item in os.listdir(master_dir):
        item_path = os.path.join(master_dir, item)

        if os.path.isdir(item_path):
            clean_topic = TOPIC_MAPPING.get(item, item)
            print(f"Processing directory: '{item}' ➔ Topic: '{clean_topic}'")
            folder_rows = []

            for sub_file in os.listdir(item_path):
                if sub_file.endswith(".xml"):
                    xml_file_path = os.path.join(item_path, sub_file)
                    file_records = parse_single_xml_file(xml_file_path, clean_topic_name=clean_topic)
                    folder_rows.extend(file_records)

            if folder_rows:
                df_folder = pd.DataFrame(folder_rows)
                csv_output_path = os.path.join(output_dir, f"{clean_topic}.csv")
                df_folder.to_csv(csv_output_path, index=False, encoding='utf-8')
                print(f" ✓ Generated: {csv_output_path} ({len(df_folder)} entries)")

if __name__ == "__main__":
    MASTER_MEDQUAD_DIR = "MedQuAD-master"  # Path to your master folder
    OUTPUT_CSV_DIR = "../data"      # Destination path for your CSV files

    batch_process_all_folders(MASTER_MEDQUAD_DIR, OUTPUT_CSV_DIR)
    print("\n✓ Individual folder CSV datasets generated successfully with correct qtypes!")
