import json, tempfile
from pathlib import Path
from reme.direct.store import RemeDirectMemoryStore, LockedDirectWorkQueue, RemeDirectIngestEngine
from reme.direct._vendor.steno_model_adapter import extractor as E
from reme.direct._vendor.steno_model_adapter import prompt as P

def test_live_memory_selection_and_reopen():
    def entry(title="偏好", text="喜欢中文", op="new", target=None):
        return dict(item=title,text=text,op=[op],target=[target],src=[["u"]])
    def parse(items, history=None):
        return P.parse_five_field_response(json.dumps(items), {"p1":"偏好"},live_history=history or [])
    old=[["p1","偏好","2026-01-01","喜欢中文"]]
    assert parse([entry(),entry()])==[entry()]
    assert parse([entry()],old)[0]["op"]==["none"]
    assert parse([entry(op="cancel",target="p1")],old)[0]["op"]==["cancel"]
    five = [entry(str(i)) for i in range(5)]
    assert parse(five)==five
    for bad in [five+[entry()], [entry(op="edit",target="p9")], [entry(),{}], {"memories":[]}]:
        try:parse(bad)
        except ValueError:pass
        else:raise AssertionError(bad)
    try:P.parse_five_field_response("[]",{})
    except ValueError:pass
    else:raise AssertionError("rebuild protocol changed")
    calls=[]
    def model(messages):
        calls.append(messages)
        assert "宁缺毋滥" in messages[0]["content"]
        u=json.loads(messages[1]["content"])["turn"][-1]
        return json.dumps({"嗯":[],"我喜欢中文":[entry(),entry()],"改成英文":[entry(text="喜欢英文",op="edit",target="p1")]}[u])
    messages=[dict(id="m"+str(i),role="user",content=x,created_at="2026-01-01T00:00:0%d+00:00"%i) for i,x in enumerate(["嗯","我喜欢中文","改成英文"])]
    with tempfile.TemporaryDirectory() as t:
        def run(msgs):
            store=RemeDirectMemoryStore(t)
            engine=RemeDirectIngestEngine(store,LockedDirectWorkQueue(store))
            ex=E.FiveFieldModelExtractor(purpose=E.ExtractionPurpose.AUTO_MEMORY,chat_model=model,env={},session_id="s1")
            out=engine.ingest_messages(session_id="s1",messages=msgs,request_id="batch1",extractor=ex)
            assert out["ok"], (out.get("error"),out.get("errorCode"))
            return out
        a=run(messages[:1]); assert not a["created_paths"] and len(calls)==1
        b=run(messages); assert len(b["created_paths"])==2 and len(calls)==3
        assert "supersedes_ids" in (Path(t)/b["created_paths"][-1]).read_text(encoding="utf8")
        c=run(messages);assert c["skipped_already_accepted"]==3 and not c["created_paths"] and len(calls)==3
        raw=(Path(t)/c["transcript_path"]).read_text(encoding="utf8").splitlines()
        assert [json.loads(l)["content"][0]["text"] for l in raw]==[m["content"] for m in messages]
        rebuild=E.FiveFieldModelExtractor(purpose=E.ExtractionPurpose.REEXTRACT,chat_model=lambda m: json.dumps([entry()]) if "宁缺毋滥" not in m[0]["content"] else "[]",env={})
        assert rebuild({"payload":{"turn":["u","2026-01-01","我喜欢中文"]}})==[entry()]
        print("OK: 3 turns / 3 model calls / 2 notes / 1 no-op / 1 supersession / 0 repeated calls or writes after reopen")
