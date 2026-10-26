import concurrent.futures,subprocess,pathlib,json,hashlib,datetime
root=pathlib.Path(__file__).parent; dest=root/'sources'
sources={
'jiang2015':'https://proceedings.mlr.press/v37/jiang15.html',
'abel2016':'https://proceedings.mlr.press/v48/abel16.html',
'howard2021':'https://arxiv.org/abs/1810.08240',
'dreamcoder':'https://arxiv.org/abs/2006.08381',
'pobax':'https://arxiv.org/abs/2508.00046',
'control_deepmdp':'https://proceedings.mlr.press/v97/gelada19a.html',
'psr2001':'https://proceedings.neurips.cc/paper/2001/hash/1e6e0a04d20f50967c64dac2d639a577-Abstract.html',
'hansen1998':'https://arxiv.org/abs/1301.7380',
'bisimulation2004':'https://arxiv.org/abs/1207.4114',
}
x=json.loads((dest/'zenodo-record-21954123.json').read_text())
for f in x['files']: sources[f['key']]=f['links']['self']
def fetch(item):
 name,url=item; path=dest/(name if '.' in name else name+'.html')
 p=subprocess.run(['curl','-fLsS','--max-time','50',url,'-o',str(path)],capture_output=True,text=True)
 return {'name':name,'url':url,'exit':p.returncode,'error':p.stderr.strip(),'bytes':path.stat().st_size if path.exists() else None,'sha256':hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None}
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool: results=list(pool.map(fetch,sources.items()))
(root/'retrieval-status.json').write_text(json.dumps({'retrieved_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'sources':results},indent=2)+'\n')
print(json.dumps(results,indent=2))
