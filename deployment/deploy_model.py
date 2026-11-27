"""Store the trained pipeline in Watson Machine Learning and create an online deployment.
Run: python -m deployment.deploy_model
Verify names/versions in YOUR account: client.software_specifications.list()
"""
import json
import os

import joblib
from dotenv import load_dotenv

from src import config
from src.preprocess import load_data, split_xy

load_dotenv()


def make_client():
    url, key = os.environ["WML_URL"], os.environ["IBM_API_KEY"]
    try:                                                    # current SDK
        from ibm_watsonx_ai import APIClient, Credentials
        client = APIClient(Credentials(url=url, api_key=key))
    except ImportError:                                     # legacy SDK
        from ibm_watson_machine_learning import APIClient
        client = APIClient({"url": url, "apikey": key})
    client.set.default_space(os.environ["WML_SPACE_ID"])
    return client


def store_model(client, pipeline, X, y, name="attrition-model", custom=None) -> str:
    rm = client.repository.ModelMetaNames
    meta = {rm.NAME: name,
            rm.TYPE: os.getenv("WML_MODEL_TYPE", "scikit-learn_1.3"),
            rm.SOFTWARE_SPEC_ID: client.software_specifications.get_id_by_name(
                os.getenv("WML_SOFTWARE_SPEC", "runtime-24.1-py3.11"))}
    if custom:
        meta[rm.CUSTOM] = custom
    details = client.repository.store_model(model=pipeline, meta_props=meta,
                                            training_data=X, training_target=y)
    return client.repository.get_model_id(details)


def create_deployment(client, model_id, name="attrition-online"):
    dm = client.deployments.ConfigurationMetaNames
    dep = client.deployments.create(model_id, meta_props={dm.NAME: name, dm.ONLINE: {}})
    return client.deployments.get_id(dep), client.deployments.get_scoring_href(dep)


def main():
    art = joblib.load(config.MODEL_PATH)
    X, y = split_xy(load_data())
    client = make_client()
    model_id = store_model(client, art["pipeline"], X, y, custom={"threshold": art["threshold"], "model": art["name"]})
    dep_id, url = create_deployment(client, model_id)
    info = {"model_id": model_id, "deployment_id": dep_id, "scoring_url": url, "threshold": art["threshold"]}
    (config.ROOT / "deployment/deployment_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2), "\nCopy these into .env (WML_MODEL_ID, WML_DEPLOYMENT_ID, WML_SCORING_URL).")


if __name__ == "__main__":
    main()
