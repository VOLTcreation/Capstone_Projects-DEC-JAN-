import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from extractor import extract_text_from_pdf, clean_text

def calculate_match(resume_text, jd_text):
    if not resume_text or not jd_text: return 0.0
    corpus = [resume_text, jd_text]
    vectorizer = TfidfVectorizer(stop_words='english') 
    tfidf_matrix = vectorizer.fit_transform(corpus)
    score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])
    return score[0][0] * 100

def get_missing_skills(resume_text, jd_text):
    resume_words = set(resume_text.split())
    # EXPANDED list to catch more skills
    tech_keywords = {
        'sql', 'python', 'tableau', 'excel', 'powerbi', 'aws', 'java', 'sap', 
        'accounting', 'marketing', 'react', 'machine', 'statistics', 'hadoop', 
        'spark', 'azure', 'docker', 'kubernetes', 'legal', 'finance'
    }
    jd_words = set(jd_text.split())
    missing = jd_words.intersection(tech_keywords) - resume_words
    return list(missing)

# --- PATHS ---
resume_root = 'data/resumes/Resumes PDF'
csv_path = 'data/job_descriptions/clean_jobs.csv'
output_path = 'results/final_match_report.csv'

if __name__ == "__main__":
    test_resume_path = os.path.join(resume_root, 'AAA_Test_Resume.pdf')
    
    if os.path.exists(test_resume_path) and os.path.exists(csv_path):
        raw_resume = extract_text_from_pdf(test_resume_path)
        clean_res = clean_text(raw_resume)
        
        # Load and CLEAN the DataFrame itself
        df = pd.read_csv(csv_path)
        
        # REMOVE rows that contain too many asterisks (more than 3 in a row)
        df = df[~df['title'].str.contains(r'\*\*\*', na=False)]
        
        results = []
        print(f"\n{'Job Title':<35} | {'Match':<8} | {'Missing Skills'}")
        print("-" * 85)

        # Get 15 random CLEAN jobs
        sample_df = df.sample(n=15) 

        for _, row in sample_df.iterrows():
            job_title = str(row['title'])
            job_desc = str(row['description'])
            
            clean_jd = clean_text(job_desc)
            score = calculate_match(clean_res, clean_jd)
            missing = get_missing_skills(clean_res, clean_jd)
            
            missing_str = ", ".join(missing) if missing else "None"
            print(f"{job_title[:35]:<35} | {score:>6.2f}% | {missing_str}")
            
            results.append({
                'Job Title': job_title,
                'Match Score': round(score, 2),
                'Missing Skills': missing_str
            })

        pd.DataFrame(results).to_csv(output_path, index=False)
        print(f"\n[Success] Cleaned report saved to: {output_path}")
    else:
        print("Error: Files not found.")