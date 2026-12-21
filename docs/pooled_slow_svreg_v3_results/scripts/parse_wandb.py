import sys, json, struct
from wandb.proto import wandb_internal_pb2 as pb
data=open(sys.argv[1],'rb').read()
print(data[:7], file=sys.stderr)
HDR=7; BLK=32768
pos=HDR; recs=[]; buf=b''
while pos+7<=len(data):
    off=pos%BLK
    if BLK-off<7: pos+=BLK-off; continue
    crc,ln,t=struct.unpack('<IHB',data[pos:pos+7])
    if ln==0 and t==0: pos+=BLK-off; continue
    chunk=data[pos+7:pos+7+ln]; pos+=7+ln
    if t==1: recs.append(chunk)
    elif t==2: buf=chunk
    elif t==3: buf+=chunk
    elif t==4: recs.append(buf+chunk); buf=b''
rows=[]; kinds={}
for d in recs:
    r=pb.Record(); r.ParseFromString(d)
    k=r.WhichOneof("record_type"); kinds[k]=kinds.get(k,0)+1
    if k=="history":
        rows.append({(i.key or "/".join(i.nested_key)): json.loads(i.value_json) for i in r.history.item})
print(kinds, file=sys.stderr)
json.dump(rows, open(sys.argv[2],"w"))
stats=[]
for d in recs:
    r=pb.Record(); r.ParseFromString(d)
    if r.WhichOneof("record_type")=="stats":
        stats.append({i.key: json.loads(i.value_json) for i in r.stats.item})
json.dump(stats, open(sys.argv[2].replace('hist','stats'),"w"))
