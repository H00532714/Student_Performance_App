from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Student performance review", layout="wide")


@st.cache_resource
def resources():
    return (joblib.load(ROOT / "student_models.joblib"),
            json.loads((ROOT / "student_metadata.json").read_text()),
            pd.read_csv(ROOT / "cohort.csv"))


models, meta, cohort = resources()
classes = meta["classes"]
groups = {
    "Academic results": ["Final_Exam_Score", "Previous_GPA", "Current_GPA", "Math_Score", "Science_Score", "English_Score", "Computer_Score"],
    "Engagement": ["Grade_Level", "Attendance_Rate", "Homework_Completion_Rate", "Study_Hours_Per_Week", "Participation_Score", "Absences", "Extracurricular_Activities"],
    "Support and context": ["Tutoring", "Internet_Access", "Device_Availability", "Motivation_Level", "Stress_Level", "Sleep_Hours", "Physical_Activity_Hours", "Screen_Time_Hours", "Learning_Disability", "Student_ID", "Age", "Gender", "School_Type", "Parent_Education", "Family_Income_Level"]
}
report = pd.DataFrame([
    ["Random Forest",99.98,94.87,100.,97.37], ["Decision Tree",99.88,100.,67.57,80.65],
    ["Naive Bayes",91.09,40.70,94.59,56.91], ["k-NN",77.94,None,0.,0.]
], columns=["Model","Accuracy (%)","Poor precision (%)","Poor recall (%)","Poor F1 (%)"]).set_index("Model")


def predict_page():
    st.title("Classify a student profile")
    st.write("Choose a sample, enter the available end-of-term results, and compare how the four classifiers assign a performance category.")
    a,b = st.columns(2)
    name = a.selectbox("Classifier", list(models))
    sample = b.selectbox("Starting profile", list(meta["samples"]))
    if st.session_state.get("active_sample") != sample:
        for k,v in meta["samples"][sample].items():
            st.session_state["field_"+k] = v
        st.session_state["active_sample"] = sample
    values = {}
    with st.form("student"):
        for i,(title,fields) in enumerate(groups.items()):
            with st.expander(title, expanded=i==0):
                cols = st.columns(3)
                for j,k in enumerate(fields):
                    spec = meta["fields"][k]
                    args = dict(label=k.replace("_"," "),key="field_"+k)
                    if spec["type"]=="category":
                        v=cols[j%3].selectbox(**args, options=spec["options"])
                    else:
                        cast=int if spec["type"]=="integer" else float
                        v=cols[j%3].number_input(**args, min_value=cast(spec["min"]), max_value=cast(spec["max"]), step=1 if cast is int else 0.01)
                    values[k]=v
        submit=st.form_submit_button("Classify profile",type="primary")
    if submit:
        x=pd.DataFrame([values],columns=list(meta["fields"]))
        answers={n:str(model.predict(x)[0]) for n,model in models.items()}
        st.metric(name+" classification",answers[name])
        st.table(pd.DataFrame(answers.items(), columns=["Classifier","Assigned outcome"]).set_index("Classifier"))
        st.caption("Final exam score is an input. The source labels follow exam-score bands, so these results describe post-exam classification.")


def validation_page():
    st.title("Model comparison")
    st.write("The group selected Random Forest in AI Studio. The cleaned-data results below are transcribed from FINAL.docx.")
    st.dataframe(report.style.format("{:.2f}",na_rep="Undefined"))
    st.subheader("Validation of the Python models")
    st.write("Each record received one held-out prediction across ten stratified folds. Select a classifier to inspect its counts.")
    name=st.selectbox("Classifier for validation",list(models))
    cm=np.asarray(meta["validation"][name])
    tp=cm[0,0]; recall=tp/cm[0].sum()
    precision=tp/cm[:,0].sum() if cm[:,0].sum() else None
    cols=st.columns(4)
    for col, label, val in zip(cols,["Accuracy","Poor recall","Poor precision","Poor F1"],[np.trace(cm)/cm.sum(),recall,precision,2*tp/(cm[0].sum()+cm[:,0].sum())]):
        col.metric(label,"Undefined" if val is None else f"{val:.2%}")
    st.write("Confusion matrix • rows are recorded outcomes and columns are predictions.")
    st.table(pd.DataFrame(cm,index=pd.Index(classes,name="Actual"),columns=classes))
    st.caption("Python uses one-hot encoding for tree and distance models, entropy-based tree splits, and a mixed Gaussian/categorical Naive Bayes model. Results can differ from AI Studio.")


def dashboard():
    st.title("Academic performance review")
    grade=st.selectbox("Grade selection",["All grades","Grade 9","Grade 10","Grade 11","Grade 12"])
    data=cohort if grade=="All grades" else cohort.loc[cohort.Grade_Level==grade]
    g=data.groupby("Performance_Category").sum(numeric_only=True).reindex(classes,fill_value=0)
    n=g.Records.sum(); poor=g.loc["Poor","Records"]
    metrics=[("Records in selected group",f"{n:,}"),("Poor outcomes",str(poor)),("Poor outcome rate",f"{poor/n:.2%}"),("Excellent outcome rate",f"{g.loc['Excellent','Records']/n:.2%}"),
             ("Mean exam score",f"{g.Exam.sum()/n:.2f}"),("Attendance",f"{g.Attendance.sum()/n:.2f}%"),("Homework completion",f"{g.Homework.sum()/n:.2f}%"),("Weekly study hours",f"{g.Study.sum()/n:.2f}")]
    for offset in (0,4):
        for col,(label,value) in zip(st.columns(4),metrics[offset:offset+4]):col.metric(label,value)
    st.caption("The full dataset contains 10,000 original records and 200 simulated cleaning-practice records.")
    a,b=st.columns(2)
    a.subheader("Recorded outcomes");a.bar_chart(g.Records,sort=False,color="#246276")
    b.subheader("Engagement by outcome")
    b.bar_chart(pd.DataFrame({"Attendance (%)":g.Attendance/g.Records,"Homework (%)":g.Homework/g.Records}),stack=False,sort=False)
    st.subheader("Grade-level review")
    grade_counts=data.groupby("Grade_Level").Records.sum().to_frame("Records")
    grade_counts["Poor outcomes"]=data[data.Performance_Category=="Poor"].set_index("Grade_Level").Records
    grade_counts["Poor rate"]=grade_counts["Poor outcomes"]/grade_counts.Records
    st.table(grade_counts.style.format({"Records":"{:,}","Poor rate":"{:.2%}"}))


def about():
    st.title("About the project")
    st.write("Our CDS 3513 education project uses CRISP-DM to classify recorded student performance and compare engagement across grades. Advisers can use the cohort summaries to plan a review of academic support.")
    st.write("The Python implementation uses all 29 input columns, including student ID and final exam score, to match the reported input scope. The identifier and the original measurement scales can affect k-NN distances. The exam thresholds in the supplied data are 50, 70 and 85.")
    st.write("The saved models were refitted on the cleaned data after validation. The example profiles are editable demonstration inputs. The 200 simulated rows may resemble original records in another fold, which limits generalization to new cohorts.")

st.sidebar.title("Student performance")
page=st.sidebar.radio("Project views",["Classify a profile","Model comparison","Academic dashboard","About the project"])
{"Classify a profile":predict_page,"Model comparison":validation_page,"Academic dashboard":dashboard,"About the project":about}[page]()
