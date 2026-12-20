# Recruitment outcomes · Research dashboard

The FastAPI service and Streamlit dashboard explore a retrospective classification study. The UI provides model comparison, learning curves, SHAP explanations for fictional examples and an audit of error rates across groups. The simulator is for academic experiments only. It cannot establish job suitability or justify hiring decisions.

This deployment branch contains **application code only**. The original data, training notebooks, model weights and per-record explanations are excluded. The API only publishes aggregate metrics, fictional scenarios and simulation scores, never the private model file.

## Deploy on Render

1. In a Render workspace, create a Blueprint from this repository. Select **render-recruitment** and use **render.yaml** at the branch root. The Blueprint declares two free web services in Singapore. Check the plan and available workspace capacity before applying.
2. In the new API service, open **Environment → Secret Files**. Add **study.json** using the contents of the private study export from the project owner. Save and deploy. Never commit or post that file.
3. The dashboard uses the API's external URL via **API_URL**. For a manual deployment, supply the HTTPS origin without a trailing path. The API's **/health** must return **model_ready** as true. A running service with no model returns **setup_required** and refuses predictions.
4. Open the dashboard and submit a fictional example. Check the interactive API at **/docs**. See [Render web services](https://render.com/docs/web-services), [secret files](https://render.com/docs/configure-environment-variables#secret-files) and [free service limits](https://render.com/docs/free).

## Run locally

Use Python 3.12 in a virtual environment. Set the API environment variable STUDY_FILE to the absolute path of the private study.json. Keep that file outside the repository.

```shell
python -m pip install -r api-requirements.txt -r ui-requirements.txt
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

In a second terminal with the same environment, run the following.

```shell
python -m streamlit run dashboard.py --server.address 127.0.0.1 --server.port 8501
```

Open the [dashboard](http://127.0.0.1:8501) or [API documentation](http://127.0.0.1:8000/docs).

## Interface

GET /health, /report, /metrics, /learning-curve, /fairness and /shap provide study information. POST /predict accepts the eight numeric fields shown in the API example. Only use fictional inputs. The model uses a 0.5 classification threshold. SHAP values describe log-odds contributions and cannot establish causal effects.
