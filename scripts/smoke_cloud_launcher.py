"""Start the packaged private cloud launcher on loopback and verify a real demo.
No developer/user data is used, no provider requests, no long-running process.
"""
from __future__ import annotations
import json, os, socket, subprocess, tempfile, time, secrets
from http.cookiejar import CookieJar
from urllib.parse import urlencode
from backend.auth import write_credential, COOKIE
from pathlib import Path
from urllib.error import URLError, HTTPError
from websockets.sync.client import connect
from websockets.exceptions import InvalidStatus, ConnectionClosed
from urllib.request import Request, build_opener, HTTPCookieProcessor

root=Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix="automl-cloud-live-") as temp:
    temp=Path(temp)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    base=f"http://127.0.0.1:{port}"
    password=secrets.token_urlsafe(24)
    credential=temp/"owner.json"
    write_credential(credential,password)
    jar=CookieJar()
    opener=build_opener(HTTPCookieProcessor(jar))
    env={**os.environ,"AUTOML_AUTH_FILE":str(credential),"AUTOML_CLOUD_PORT":str(port),"AUTOML_CLOUD_DEMO_DIR":str(temp/"demo")}
    def request(path, data=None, binary=False):
        payload=json.dumps(data).encode() if data is not None else None
        with opener.open(Request(base+path,data=payload,headers={"Content-Type":"application/json","Origin":base}),timeout=180 if payload else 10) as res:
            return res.read() if binary else json.load(res)
    with (temp/"server.log").open("w",encoding="utf-8") as log:
        child=subprocess.Popen([str(root/"Run-Cloud-Demo.sh")],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            deadline=time.monotonic()+120
            while time.monotonic()<deadline:
                if child.poll() is not None: raise RuntimeError("Private launcher exited before startup")
                try:
                    assert request("/health")["status"]=="healthy"
                    break
                except (URLError,TimeoutError): time.sleep(.5)
            else: raise RuntimeError("Private launcher startup timed out")
            # These are real loopback HTTP and RFC6455 connections, not a mock.
            try:
                request("/projects")
                raise AssertionError("Unauthenticated project list opened")
            except HTTPError as exc:
                assert exc.code == 401
            ws_url=f"ws://127.0.0.1:{port}/ws/automl?project_id=none"
            try:
                with connect(ws_url,origin=base,proxy=None):
                    raise AssertionError("Unauthenticated WebSocket opened")
            except InvalidStatus as exc:
                assert exc.response.status_code == 403
            with opener.open(Request(base+"/auth/login",data=urlencode({"password":password}).encode(), headers={"Content-Type":"application/x-www-form-urlencoded","Origin":base})) as res:
                assert res.geturl() == base+"/static/workspace.html"
            pid=request("/projects",{"name":"Cloud source-only acceptance fixture"})["id"]
            sid=request("/sessions?project_id="+pid,{"name":"Synthetic only"})["id"]
            started=time.monotonic()
            result=request("/api/chat",{"message":"Run the synthetic classification demo","project_id":pid,"session_id":sid})
            elapsed=time.monotonic()-started
            assert "Experiment completed" in result["text"],result
            assert "Prediction executed" in result["text"],result
            record=request("/runs?project_id="+pid)["runs"][0]
            assert record["status"]=="done",record
            mid=record["best"]["model_id"]
            assert mid in result["text"]
            assert len(request("/models/"+mid+"/artifact",binary=True))>100
            assert len(record["best"]["trials"])==3
            rid=record["run_id"]
            assert f"Prediction draft: Predict with run {rid}:" in result["text"]
            sample={"temperature":26,"load":0.8}
            prediction=request("/api/chat",{"message":f"Predict with run {rid}: "+json.dumps(sample),"project_id":pid,"session_id":sid})
            expected=request("/models/"+mid+"/predict",{"rows":[sample]})
            assert mid in prediction["text"] and rid in prediction["text"]
            assert json.dumps(expected["predictions"]) in prediction["text"] and "No model was retrained" in prediction["text"]
            assert len(request("/runs?project_id="+pid)["runs"])==1
            token=next(cookie.value for cookie in jar if cookie.name==COOKIE)
            with connect(ws_url,origin=base,additional_headers={"Cookie":COOKIE+"="+token},proxy=None) as ws:
                assert json.loads(ws.recv(timeout=5))["type"] == "snapshot"
                with opener.open(Request(base+"/auth/logout",data=b"",headers={"Origin":base})) as res:
                    assert res.geturl()==base+"/auth/login"
                try:
                    while True:
                        ws.recv(timeout=5)
                except ConnectionClosed as exc:
                    assert exc.rcvd.code==1008
            try:
                opener.open(Request(base+"/models/"+mid+"/artifact",headers={"Cookie":COOKIE+"="+token}))
                raise AssertionError("Revoked session downloaded model")
            except HTTPError as exc:
                assert exc.code==401
            print("Real loopback HTTP/WS login, artifact access, logout and revoked-session replay denial passed.")
            print("Live cloud launcher passed; actual HTTP demo",round(elapsed,3),"s; held-out metrics",record["best"]["metrics"],"; exact run prediction",expected["predictions"],"; same artifact downloadable and no duplicate run",flush=True)
        except Exception:
            log.flush()
            print((temp/"server.log").read_text(errors="replace")[-8000:])
            raise
        finally:
            child.terminate()
            try: child.wait(timeout=15)
            except subprocess.TimeoutExpired: child.kill();child.wait()
