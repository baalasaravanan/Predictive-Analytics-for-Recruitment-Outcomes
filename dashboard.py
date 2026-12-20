"""Streamlit companion for the educational recruitment study."""
import json
import os
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(page_title="Recruitment outcomes",page_icon="📊",layout="wide")
API = os.environ.get("API_URL","http://127.0.0.1:8000").rstrip("/")
base = Path(__file__).resolve().parent
@st.cache_data(ttl=120,show_spinner=False)
def load_report(origin):
    if not os.environ.get("RENDER") and not os.environ.get("API_URL") and (base/"results.json").is_file():
        return json.loads((base/"results.json").read_text(encoding="utf-8"))
    response=requests.get(origin+"/report",timeout=(10,85))
    response.raise_for_status()
    return response.json()

try:
    with st.spinner("Loading the study from the API…"):
        data=load_report(API)
except (requests.RequestException,ValueError):
    st.title("Recruitment outcomes")
    st.info("The study is unavailable. The API may be waking up or waiting for its private study file.")
    if st.button("Try again"):
        st.rerun()
    st.link_button("Check service status",API+"/health")
    st.stop()
m = data["summary"]
green, purple, ink = "#087966", "#7852a6", "#18323b"
labels = {"EducationLevel":"Education code","ExperienceYears":"Experience (years)",
  "PreviousCompanies":"Previous companies","DistanceFromCompany":"Distance from company",
  "InterviewScore":"Interview score","SkillScore":"Skill score","PersonalityScore":"Personality score",
  "RecruitmentStrategy":"Recruitment strategy code"}

def plot(fig, height=330, left=8):
    fig.update_layout(height=height,margin=dict(t=20,r=35,b=38,l=left),
                      paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=ink,size=13),legend=dict(orientation="h",y=1.15),
                      hoverlabel=dict(font_size=13))
    st.plotly_chart(fig, width="stretch",theme=None,config={"displayModeBar":False})

def stat(label,value,subtext):
    st.metric(label,value)
    st.caption(subtext)

def table(rows):
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

st.markdown("**RECRUITMENT STUDY**　 /　 MODEL EVALUATION")
st.title("Predicting recorded hiring decisions")
st.caption("An academic study of recorded outcomes. The model learns historical labels. It cannot determine who deserves a job.")
page = st.segmented_control("View",["Results","Model comparison","SHAP","Group audit","Try an example"],
                             default="Results", label_visibility="collapsed",key="view")
st.divider()

if page in ("Results",None):
    a,b,c,d=st.columns(4)
    with a: stat("Holdout accuracy",f"{m['scores']['accuracy']:.2%}",f"{m['correct']} correct out of {m['test']}")
    with b: stat("F1 score",f"{m['scores']['f1']:.2%}","Recorded hires, label 1")
    with c: stat("Precision",f"{m['scores']['precision']:.2%}","Correct among positive predictions")
    with d: stat("Recall",f"{m['scores']['recall']:.2%}","Share of recorded hires found")
    a,b=st.columns([1.05,1],gap="large")
    with a:
        st.subheader("Where the model was wrong")
        cm=m["confusion"]
        fig=go.Figure(go.Heatmap(z=cm,x=["Predicted 0","Predicted 1"],y=["Recorded 0","Recorded 1"],
                    colorscale=[[0,"#eef6f1"],[1,green]],showscale=False,text=cm,
                    texttemplate="%{text}",textfont=dict(size=25),xgap=5,ygap=5,
                    hovertemplate="%{y} · %{x}<br>%{z} records<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        plot(fig,265)
        st.caption(f"The model missed {cm[1][0]} recorded hires and predicted label 1 for {cm[0][1]} records marked 0.")
    with b:
        st.subheader("How the test was set up")
        st.markdown(f"""**{m['name']}** had the highest mean validation F1 across four model families and 32 configurations.

We excluded **{m['generated_excluded']} generated rows** that were related to earlier records. The remaining data was split into {m['train']:,} training rows and {m['test']} test rows. The study used five-fold cross-validation.

Age and gender were kept for auditing only. Recruitment strategy had the largest average SHAP contribution. Its timing needs verification before any broader interpretation.""")
        st.info("The holdout has been analysed in earlier project versions. These are internal results.")
    st.download_button("Download aggregate results", json.dumps(data,ensure_ascii=False,indent=2),
                       file_name="study-results.json",mime="application/json")

elif page=="Model comparison":
    st.subheader("Which model performed best?")
    st.write("Each row shows the strongest of eight configurations by mean positive-class F1 on the same five folds.")
    rows=[]
    for i in data["models"]:
        rows.append({"Model":i["model"],"F1":f"{i['f1']:.2%}","Accuracy":f"{i['accuracy']:.2%}",
           "Precision":f"{i['precision']:.2%}","Recall":f"{i['recall']:.2%}","ROC AUC":round(i["auc"],4)})
    table(rows)
    with st.expander("Selected hyperparameters by model"):
        for r in data["models"]:
            st.write("**"+r["model"]+"**")
            st.json(json.loads(r["parameters"]))
    st.subheader("Learning curve")
    d=pd.DataFrame(data["curve"])
    fig=go.Figure()
    for label,key,sd,col in [("Training","training","train_sd",purple),("Validation","validation","validation_sd",green)]:
        fig.add_trace(go.Scatter(x=d.n_train,y=d[key],error_y=dict(type="data",array=d[sd],thickness=1),
          mode="lines+markers",name=label,line=dict(color=col,width=3),marker=dict(size=8),
          hovertemplate="%{x} records · %{y:.2%}<extra>"+label+"</extra>"))
    fig.update_yaxes(tickformat=".0%",title="F1",gridcolor="#dfe6e4")
    fig.update_xaxes(title="Training records per fold",tickvals=d.n_train)
    plot(fig,360)
    st.caption("Whiskers show one standard deviation across folds. Hyperparameters stay fixed as the sample size changes.")

elif page=="SHAP":
    st.subheader("Which fields changed the score?")
    st.write("The longer the bar, the more that field moved the score on average across the 300 test records. This does not establish causation.")
    v=list(reversed(data["shap"]))
    fig=go.Figure(go.Bar(x=[r["mean_abs_shap"] for r in v],y=[labels[r["feature"]] for r in v],
                    marker_color=green,orientation="h",texttemplate="%{x:.3f}",textposition="outside",cliponaxis=False))
    fig.update_xaxes(title="Mean absolute contribution in log-odds",gridcolor="#dfe6e4")
    fig.update_yaxes(automargin=True)
    plot(fig,335)
    st.subheader("Explain one fictional example")
    i=st.radio("Example",range(3),format_func=lambda x:data["examples"][x]["name"],horizontal=True,
               label_visibility="collapsed",key="explain")
    ex=data["examples"][i]
    st.write(f"Starting log-odds **{ex['baseline']:.3f}**. After adding all contributions, the label 1 score is **{ex['probability']:.2%}**.")
    keys=sorted(ex["contributions"],key=lambda f:abs(ex["contributions"][f]),reverse=True)
    table([{"Field":labels[k],"Input":ex["features"][k],"SHAP (log-odds)":f"{ex['contributions'][k]:+.3f}"} for k in keys])
    st.caption("Positive values push the model towards label 1. Negative values push it towards 0.")

elif page=="Group audit":
    st.subheader("How did the error rates vary?")
    name=st.radio("Group by",["Gender code","Age band","Intersection"],horizontal=True,key="grouping")
    rows=[r for r in data["groups"] if r["dimension"]==name]
    g=next(r for r in data["gaps"] if r["dimension"]==name)
    a,b,c=st.columns(3)
    with a: stat("Positive-rate gap",f"{g['demographic_parity_gap']*100:.2f} pp","Largest minus smallest predicted positive rate")
    with b: stat("Equal opportunity gap",f"{g['equal_opportunity_gap']*100:.2f} pp","Difference in true positive rates")
    with c: stat("Equalized odds gap",f"{g['equalized_odds_gap']*100:.2f} pp","Larger of the true and false positive rate gaps")
    metric=st.selectbox("Rate with 95% Wilson intervals",["True positive rate","False positive rate","Predicted positive rate","Precision"])
    k={"True positive rate":"tpr","False positive rate":"fpr","Predicted positive rate":"selection","Precision":"precision"}[metric]
    fig=go.Figure(go.Scatter(x=[r[k] for r in rows], y=[r["group"] for r in rows],mode="markers",
        marker=dict(color=green,size=12),error_x=dict(type="data",symmetric=False,
        array=[r[k+"_hi"]-r[k] for r in rows],arrayminus=[r[k]-r[k+"_lo"] for r in rows]),
        hovertemplate="%{y} · %{x:.2%}<extra></extra>"))
    fig.update_xaxes(range=[-.03,1.03],tickformat=".0%",gridcolor="#dfe6e4")
    fig.update_yaxes(automargin=True,autorange="reversed")
    plot(fig,170+24*len(rows))
    table([{"Group":r["group"],"Rows":r["n"],"TP":r["tp"],"FN":r["fn"],"FP":r["fp"],"TN":r["tn"],
            "Predicted positive":f"{r['selection']:.1%}","Recall":f"{r['tpr']:.1%}","FPR":f"{r['fpr']:.1%}"} for r in rows])
    if any(r["small_denominator"] for r in rows):
        st.warning("At least one rate has fewer than 20 observations in its denominator. Treat small-group differences cautiously.")
    st.caption("pp means percentage points. Codes follow the CSV. The intervals apply to individual rates. No fairness or legal compliance conclusion follows from these results.")

else:
    st.subheader("Explore a fictional scenario")
    st.write("Change the example values to see how the trained model behaves. Use fictional values only. Do not use this app for hiring decisions.")
    i=st.radio("Starting example",range(3),format_func=lambda x:data["examples"][x]["name"],horizontal=True,key="scenario")
    ex=data["examples"][i]
    ranges=[(1,4),(0,15),(1,5),(1.,51.),(0,100),(0,100),(0,100),(1,3)]
    with st.form("whatif"+str(i)):
        cols=st.columns(2)
        values={}
        for j, (k,default) in enumerate(ex["features"].items()):
            lo,hi=ranges[j]
            with cols[j%2]:
                values[k]=st.number_input(labels[k],min_value=lo,max_value=hi,value=default,
                    step=0.5 if isinstance(lo,float) else 1,key=str(i)+k)
        submit=st.form_submit_button("Run FastAPI prediction",type="primary")
    if submit:
        try:
            with st.spinner("Scoring the example. A sleeping service may take a moment to start."):
                r=requests.post(API+"/predict",json=values,timeout=(10,85))
                r.raise_for_status()
                score=r.json()["score_for_recorded_label_1"]
            st.metric("Model score for recorded label 1",f"{score:.2%}")
            st.caption("This is a model score for an outcome in the study, not a measure of job suitability.")
        except (requests.RequestException,KeyError,ValueError):
            st.warning("The API is unavailable. Check that it has started and that API_URL points to it. The study charts remain available.")
    st.link_button("API documentation",API+"/docs")
