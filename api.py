"""Serve aggregate study results and stateless predictions on fictional inputs."""
from pathlib import Path
import json
import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field
if __package__:
    from .inference import read_artifact, positive_score
else:
    from inference import read_artifact, positive_score

def load_study():
    # Render mounts this private file outside the published source tree.
    private = Path(os.environ.get("STUDY_FILE", "/etc/secrets/study.json"))
    if private.is_file():
        bundle = json.loads(private.read_text(encoding="utf-8"))
        return bundle["results"], bundle["model"]
    if os.environ.get("STUDY_FILE") or os.environ.get("RENDER"):
        return None, None
    try:
        return read_artifact("results.json"), read_artifact("model.json")
    except FileNotFoundError:
        return None, None

data, model = load_study()
if data is not None:
    assert model["fields"] == data["summary"]["features"]
    for example in data["examples"]:
        assert abs(positive_score(model,example["features"]) - example["probability"]) < 1e-8

def require_study():
    if not data:
        raise HTTPException(503, "The service is running. An administrator must configure its private study file.")
    return data

app = FastAPI(title="Recruitment outcomes · Research API", version="1.0",
              description="Explore model behaviour using fictional examples. No personal identifiers, age or gender inputs. Scores describe historical labels only.")

class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False,
        json_schema_extra={"examples":[dict(EducationLevel=2,ExperienceYears=6,PreviousCompanies=2,
            DistanceFromCompany=22.0,InterviewScore=68,SkillScore=73,PersonalityScore=65,RecruitmentStrategy=2)]})
    EducationLevel: int = Field(ge=1,le=4)
    ExperienceYears: int = Field(ge=0,le=15)
    PreviousCompanies: int = Field(ge=1,le=5)
    DistanceFromCompany: float = Field(ge=1,le=51)
    InterviewScore: int = Field(ge=0,le=100)
    SkillScore: int = Field(ge=0,le=100)
    PersonalityScore: int = Field(ge=0,le=100)
    RecruitmentStrategy: int = Field(ge=1,le=3)

@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/docs")

@app.get("/health")
def health():
    if not data:
        return {"status":"setup_required","model_ready":False}
    return {"status":"ok","model_ready":True,"model":data["summary"]["name"],"trees":len(model["trees"])}

@app.get("/report")
def report():
    """The dashboard receives only the aggregate report and fictional scenarios."""
    return require_study()

@app.get("/metrics")
def metrics():
    study = require_study()
    return {"holdout":study["summary"], "cross_validation":study["models"]}

@app.get("/learning-curve")
def learning_curve():
    return require_study()["curve"]

@app.get("/fairness")
def fairness():
    study = require_study()
    return {"groups":study["groups"],"disparities":study["gaps"],
            "note":"Wilson intervals cover individual rates. Gaps are descriptive differences, not a fairness certification."}

@app.get("/shap")
def explain():
    study = require_study()
    return {"unit":"log odds","global":study["shap"],"fictional_examples":study["examples"]}

@app.post("/predict")
def predict(scenario:Scenario):
    """Score one fictional scenario. The endpoint does not write inputs to disk."""
    summary = require_study()["summary"]
    p=positive_score(model,scenario.model_dump())
    return {"model":summary["name"], "score_for_recorded_label_1":p,
            "predicted_label":int(p>=summary["threshold"]), "threshold":summary["threshold"],
            "purpose":"Academic simulation of recorded labels only. Never use to select or reject a person."}
