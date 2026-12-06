# Student performance classification
CDS 3513 • Streamlit demonstration for end-of-term academic review.

## Run locally
Extract the ZIP, open a terminal in the folder containing app.py, and use Python 3.12.
```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
The trained models, form metadata and aggregate dashboard data are included. For Streamlit Community Cloud, upload these files to your repository, keep training.py beside app.py, select app.py (or Student_Performance_App/app.py if you retain the parent folder), and choose Python 3.12.

## Demonstrate the project
1. Open **Classify a profile**, select Random Forest, choose a sample and click **Classify profile**. The output compares all four learners on the submitted profile.
2. Open **Model comparison**. The first table reproduces the cleaned-data figures in FINAL.docx. The second view reports measured Python validation metrics and a confusion matrix for the selected classifier.
3. Open **Academic dashboard**. All grades gives 10,200 records and 37 Poor outcomes. Grade 11 gives 2,539 records and 11 Poor outcomes.
4. Use **About the project** to explain why this is a post-exam classroom demonstration.

## Models and data
The app ships Python-trained classifiers rather than AI Studio model exports. Performance_Category is the target. All 29 remaining columns were retained, including Student_ID and Final_Exam_Score. Random Forest uses 100 trees and depth 10; Decision Tree uses depth 10, a minimum leaf size of 2 and minimum split size of 4. Both use scikit-learn entropy in place of the AI Studio gain-ratio criterion. The Python tree does not reproduce AI Studio's confidence pruning. Naive Bayes combines Gaussian numeric likelihoods with Laplace-smoothed categorical likelihoods. Weighted k-NN uses five neighbors and Euclidean distance over one-hot categories and original numerical scales. The Python validation uses ten shuffled stratified folds with seed 2001; each model is then refitted on all records for the app. The recorded score bands are Poor below 50, Average 50–69, Good 70–84 and Excellent from 85 (observed scores are integers).

The packaged aggregate file summarizes the 10,000 original and 200 simulated cleaning-practice records. The fitted k-NN model retains training examples internally. Keep the model bundle within the intended project audience and verify data-sharing permissions before public deployment. The fitted models load only from the bundled local file.

## Rebuild if needed
With the supplied cleaned CSV available locally:
```sh
python training.py "Student_Performance_Cleaned(1).csv"
```
This refreshes student_models.joblib, student_metadata.json and cohort.csv. The saved report table in app.py remains the historical AI Studio comparison.
