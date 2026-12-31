import hashlib,io,json,os,secrets,tempfile
from pathlib import Path
import numpy as np,pandas as pd,joblib
from sklearn.model_selection import train_test_split
from fastapi.testclient import TestClient
from backend.auth import write_credential

with tempfile.TemporaryDirectory(prefix="automl-data-accept-") as td:
    root=Path(td); password=secrets.token_urlsafe(24); cred=root/"owner.json";write_credential(cred,password)
    os.environ.update(DATABASE_URL=f"sqlite+aiosqlite:///{root/'db.sqlite'}",UPLOAD_DIR=str(root/"uploads"),
        AUTOML_OUTPUT_DIR=str(root/"outputs"),CENTRAL_STORE_PATH=str(root/"central.duckdb"),
        CENTRAL_STORE_IN_MEMORY="true",MLFLOW_TRACKING_URI=str(root/"mlruns"),LLM_PROVIDER="local",
        LLM_FALLBACK_PROVIDER="none",INTELLIGENT_MODE="false",ENABLE_OFFLINE_PAPER_BANK="true",
        LOCAL_LLM_BASE_URL="http://127.0.0.1:9",AUTOML_AUTH_FILE=str(cred),LLM_RATE_LIMIT_REQUESTS="60")
    from backend.main import app
    from backend.agents import ml_workflow as wf
    from backend.agents.llm import LocalLLM
    def forbidden(*args,**kwargs): raise AssertionError("External provider/research forbidden for data acceptance")
    wf.research_bundle=forbidden; wf.search_papers=forbidden; wf._search=forbidden
    LocalLLM.chat_json=forbidden; LocalLLM.chat_with_tools=forbidden
    origin="http://127.0.0.1"
    with TestClient(app,base_url=origin,client=("127.0.0.1",50000),headers={"origin":origin}) as c:
        assert c.post("/auth/login",data={"password":password},follow_redirects=False).status_code==303
        def project(name):
            pid=c.post("/projects",json={"name":name}).json()["id"]
            sid=c.post("/sessions",params={"project_id":pid},json={"name":"Data QA"}).json()["id"]
            return pid,sid
        def upload(pid,sid,name,raw):
            return c.post("/datasets",params={"project_id":pid,"session_id":sid},files={"file":(name,raw,"text/csv")})
        def run(pid,sid,command):
            r=c.post("/api/chat",json={"message":command,"project_id":pid,"session_id":sid})
            assert r.status_code==200,r.text
            return r.json()["text"]
        def runs(pid): return c.get("/runs",params={"project_id":pid}).json()["runs"]
        def ingest(pid,sid,frame,target):
            raw=frame.to_csv(index=False).encode()
            resp=upload(pid,sid,"fixture.csv",raw);assert resp.status_code==201,resp.text
            d=resp.json(); p=Path(d["file_path"])
            assert p.read_bytes()==raw and d["file_size_bytes"]==len(raw)
            assert d["rows"]==len(frame) and d["columns"]==len(frame.columns)
            assert d["column_info"]["columns"]==list(frame.columns)
            pv=c.get(f"/datasets/{d['id']}/preview",params={"limit":100}).json()
            assert pv["rows"]==len(frame) and pv["columns"]==list(frame.columns)
            actual=pd.read_csv(io.BytesIO(raw))
            assert pd.read_csv(p).equals(actual)
            print("INGEST",target,len(frame),list(frame.columns),pv["dtypes"],"SHA256",hashlib.sha256(raw).hexdigest(),flush=True)
            return actual
        def split_independent(frame,features,target,classification):
            # Independently count missing/duplicate inputs and compute expected split indices;
            # do not call app's _split or _metrics.
            clean=frame[[target,*features]].dropna(subset=[target]).drop_duplicates()
            clean=clean.loc[~clean.duplicated(subset=features,keep=False)]
            X=clean[features].copy();y=clean[target].copy()
            for column in X.columns:
                if not pd.api.types.is_numeric_dtype(X[column]): X[column]=X[column].fillna("").astype(str)
            ix=np.arange(len(X)); dev,test=train_test_split(ix,test_size=.2,random_state=42,stratify=y if classification else None)
            tr,val=train_test_split(dev,test_size=.25,random_state=42,stratify=y.iloc[dev] if classification else None)
            ss=[set(a) for a in (tr,val,test)]; assert not ss[0]&ss[1] and not ss[0]&ss[2] and not ss[1]&ss[2]; assert len(set.union(*ss))==len(X)
            for i in range(3):
                a=(tr,val,test)[i]
                for j in range(i):
                    b=(tr,val,test)[j]
                    ha=set(pd.util.hash_pandas_object(X.iloc[a],index=False));hb=set(pd.util.hash_pandas_object(X.iloc[b],index=False));assert not ha&hb
            return X,y,tr,val,test
        def independent_metrics(y,pred,classification):
            y=np.asarray(y);pred=np.asarray(pred)
            if classification:
                classes=np.unique(np.concatenate([y,pred]));p=[];r=[];f=[]
                for label in classes:
                    tp=np.sum((y==label)&(pred==label));fp=np.sum((y!=label)&(pred==label));fn=np.sum((y==label)&(pred!=label))
                    p.append(tp/(tp+fp) if tp+fp else 0);r.append(tp/(tp+fn) if tp+fn else 0);f.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
                return dict(accuracy=np.mean(y==pred),macro_f1=np.mean(f),macro_precision=np.mean(p),macro_recall=np.mean(r))
            err=pred-y
            return dict(mae=np.mean(np.abs(err)),rmse=np.sqrt(np.mean(err**2)),r2=1-np.sum(err**2)/np.sum((y-y.mean())**2))
        def verify(pid,sid,frame,features,target,classification,sample,truth):
            dataset=ingest(pid,sid,frame,target)
            cmd=f"Train my uploaded dataset to predict {target} using "+("macro F1" if classification else "MAE")
            report=run(pid,sid,cmd);assert "Experiment completed" in report,report
            rs=runs(pid);assert len(rs)==1 and rs[0]["status"]=="done";record=rs[0];best=record["best"];mid=best["model_id"]
            art=c.get(f"/models/{mid}/artifact");assert art.status_code==200
            pipeline=joblib.load(io.BytesIO(art.content));assert list(pipeline.feature_names_in_)==features
            X,y,tr,val,test=split_independent(dataset,features,target,classification)
            preds=pipeline.predict(X.iloc[test])
            raw_preds=pipeline.named_steps["model"].predict(pipeline.named_steps["features"].transform(X.iloc[test]))
            np.testing.assert_array_equal(preds,raw_preds)
            metric=independent_metrics(y.iloc[test],preds,classification)
            for k,v in metric.items(): np.testing.assert_allclose(float(v),best["metrics"][k],rtol=0,atol=1e-10)
            assert f"{len(tr):,} training, {len(val):,} validation and {len(test):,} held-out rows" in report
            raw_sample=pipeline.named_steps["model"].predict(pipeline.named_steps["features"].transform(pd.DataFrame([sample],columns=features)))[0]
            api=c.post(f"/models/{mid}/predict",json={"rows":[sample]});assert api.status_code==200,api.text;api_pred=api.json()["predictions"][0]
            if classification: assert api_pred==raw_sample==truth and metric["accuracy"]>.9
            else: np.testing.assert_allclose(api_pred,raw_sample,rtol=0,atol=1e-10);assert abs(api_pred-truth)<1 and metric["mae"]<1
            history=run(pid,sid,"Predict with run "+record["run_id"]+": "+json.dumps(sample));assert mid in history and "No model was retrained" in history;assert len(runs(pid))==1
            invalid={**sample}; invalid.pop(features[-1]); assert c.post(f"/models/{mid}/predict",json={"rows":[invalid]}).status_code==422
            invalid_type=dict(sample); invalid_type[features[0]]="definitely-not-a-number"; assert c.post(f"/models/{mid}/predict",json={"rows":[invalid_type]}).status_code==422
            numeric_string=dict(sample);numeric_string[features[0]]=str(numeric_string[features[0]])
            string_result=c.post(f"/models/{mid}/predict",json={"rows":[numeric_string]})
            assert string_result.status_code==422,string_result.text
            # Explicit missing-value imputation remains supported, but a missing key is not.
            null_sample=dict(sample);null_sample[features[0]]=None
            assert c.post(f"/models/{mid}/predict",json={"rows":[null_sample]}).status_code==200
            bool_sample=dict(sample);bool_sample[features[0]]=True
            assert c.post(f"/models/{mid}/predict",json={"rows":[bool_sample]}).status_code==422
            print("TRAIN",target,"selected",best["model"],"split",len(tr),len(val),len(test),"metrics",{k:round(float(v),9) for k,v in metric.items()},"sample_truth",truth,"sample_model",api_pred,"raw_equal",True,"numeric_string_status",string_result.status_code,"artifact_sha256",hashlib.sha256(art.content).hexdigest(),flush=True)
        # Classification fixture: deterministic threshold + categorical input,
        # one exact duplicate, conflicting duplicate inputs, and missing target.
        s=np.linspace(-6,6,120); g=pd.DataFrame(dict(row_id=np.arange(120),signal=s,noise=np.sin(s),category=np.where(np.arange(120)%2,"red","blue"),label=np.where(s>0,"positive","negative")))
        g["target_copy"]=g.label
        exact=g.iloc[[0]].copy();exact["row_id"]=120
        conflict=g.iloc[[1]].copy();conflict["row_id"]=121;conflict["label"]="positive";conflict["target_copy"]="positive"
        missing=g.iloc[[2]].copy();missing["row_id"]=122;missing["label"]=None;missing["target_copy"]=None
        g=pd.concat([g,exact,conflict,missing],ignore_index=True)
        pid,sid=project("Class QA");verify(pid,sid,g,["signal","noise","category"],"label",True,{"signal":5.5,"noise":0.1,"category":"blue"},"positive")
        # Regression fixture: known affine function and one missing numeric feature.
        x=np.arange(120)/10;load=(np.arange(120)%11)/10
        reg=pd.DataFrame(dict(row_id=np.arange(120),feature=x,load=load,demand=5+2*x+3*load))
        reg.loc[17,"feature"]=np.nan; reg["target_copy"]=reg["demand"]
        pid,sid=project("Regression QA");verify(pid,sid,reg,["feature","load"],"demand",False,{"feature":4.5,"load":.5},15.5)
        for name,frame,command,expected in [
            ("non-numeric target",pd.DataFrame({"x":range(60),"demand":[*range(59),"oops"]}),"Train my uploaded dataset to predict demand using MAE","varying numeric target"),
            ("one class",pd.DataFrame({"x":range(60),"label":["same"]*60}),"Train my uploaded dataset to predict label using macro F1","2–100 distinct classes"),
            ("insufficient cleaned rows",pd.DataFrame({"x":[1,2]*30,"label":["a","b"]*30}),"Train my uploaded dataset to predict label using macro F1","Fewer than 50 distinct usable rows"),
            ("missing requested target",pd.DataFrame({"x":range(60),"label":["a","b"]*30}),"Train my uploaded dataset to predict missing using macro F1","Which target column"),
            ("repeat entity",pd.DataFrame({"customer_id":[1,2]*30,"x":range(60),"label":["a","b"]*30}),"Train my uploaded dataset to predict label using macro F1","Possible repeated entity"),
            ("time series",pd.DataFrame({"date":pd.date_range("2024-01-01",periods=60),"x":range(60),"label":["a","b"]*30}),"Train my uploaded dataset to predict label using macro F1","chronological index"),
        ]:
            p,sid=project(name); raw=frame.to_csv(index=False).encode();assert upload(p,sid,"fixture.csv",raw).status_code==201
            answer=run(p,sid,command);assert expected in answer,(name,answer);assert not runs(p)
            print("REFUSED",name,expected,flush=True)
        for label,raw in [("empty",b"x,y\n"),("extra fields",b"x,y\n1,2,3\n4,5,6\n"),("short row",b"x,y\n1,2\n3\n"),("duplicate header",b"x,x,y\n1,2,3\n")]:
            p,sid=project("Malformed "+label); resp=upload(p,sid,"malformed.csv",raw)
            assert resp.status_code==400,(label,resp.text)
            print("CSV_REJECTED",label,resp.status_code,flush=True)
        p,sid=project("Valid quoted CSV")
        quoted=b'x,text,y\n1,"comma, here",a\n\n2,"line one\nline two",b\n3,,c\n'
        good=upload(p,sid,"valid.csv",quoted);assert good.status_code==201,good.text
        preview=c.get(f"/datasets/{good.json()['id']}/preview").json()
        assert preview["rows"]==3 and preview["columns"]==["x","text","y"]
        assert preview["preview"][0]["text"]=="comma, here" and preview["preview"][1]["text"]=="line one\nline two"
        print("CSV_VALID quoted commas, multiline cell, blank line, explicit missing field, 3 rows",flush=True)
        assert c.post("/auth/logout",follow_redirects=False).status_code==303
