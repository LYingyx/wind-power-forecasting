import json,csv,sys
def rows(r): return {int(x['id']):x for x in csv.DictReader(open(f'{r}/{r}_qc_metrics.csv'))}
def f(x,k):
    try: return float(x[k])
    except: return float('nan')
JX=[('S型R²均值<0.40',lambda x:f(x,'r2m')>=0.40),('任一年 R²<0.35',lambda x:min(f(x,'isoR2_2024'),f(x,'isoR2_2025'))>=0.35),
 ('曲线高段年际比>1.12',lambda x:f(x,'top_ratio')<=1.12),('大风中位数年际比<0.88',lambda x:f(x,'hw_ratio')>=0.88),
 ('p99.5年际比>1.075',lambda x:f(x,'p995_ratio')<=1.075),('季度上限比>1.40',lambda x:f(x,'q99_ratio')<=1.40),('死值>1%',lambda x:max(f(x,'flat_2024'),f(x,'flat_2025'))<=0.01)]
JL=[('S型R²均值<0.55',lambda x:f(x,'r2m')>=0.55),('任一年 R²<0.48',lambda x:min(f(x,'isoR2_2023'),f(x,'isoR2_2024'))>=0.48),
 ('2023 可用率<0.90',lambda x:f(x,'avail_2023')>=0.90),('大风中位数年际比<0.55',lambda x:f(x,'hw_ratio')>=0.55),
 ('曲线高段年际比>1.45',lambda x:f(x,'top_ratio')<=1.45),('p99.5年际比>1.05',lambda x:f(x,'p995_ratio')<=1.05),('死值>1%',lambda x:max(f(x,'flat_2023'),f(x,'flat_2024'))<=0.01)]
MAN={'jx':{58037000:'2024 年上半年分批投运，出力上限由 0.6 爬升到 0.8'},
     'jl':{1043060:'2022 年分期扩容（上限 0.69→0.96）',1043068:'月 p99 在 0.65–0.89 之间漂移',1043078:'2024 年大风段降到约 0.55',1043079:'月 p99 在 0.6–0.8 波动，限电重'}}
out={}
for r,crit in (('jx',JX),('jl',JL)):
    M=rows(r); F=json.load(open(f'{r}/{r}_final_candidates.json')); kept,drop=[],{}
    for i in F['candidates']:
        w=[n for n,c in crit if not c(M[i])]+(['人工：'+MAN[r][i]] if i in MAN[r] else [])
        (drop.__setitem__(i,'; '.join(w)) if w else kept.append(i))
    out[r]=(kept,drop,crit)
    print(r,len(kept)); [print(' ',i,w) for i,w in drop.items()]
if len(sys.argv)>1:
    for r,(kept,drop,crit) in out.items():
        F=json.load(open(f'{r}/{r}_final_candidates.json')); M=rows(r)
        F['strict']=dict(date='2026-11-28', rule='在上一轮候选上再收紧：'+'；'.join(n.replace('<','≥').replace('>','≤') if False else n for n,_ in crit)+'（以上任一项不满足即剔除），另剔除人工标记的边界场站',
            n=len(kept), stations=kept, removed=drop,
            table={i:dict(cap=float(M[i]['cap']),name=M[i]['name'],r2m=round(f(M[i],'r2m'),3),hw_ratio=round(f(M[i],'hw_ratio'),3),top_ratio=round(f(M[i],'top_ratio'),3),p995_ratio=round(f(M[i],'p995_ratio'),3)) for i in kept})
        json.dump(F,open(f'{r}/{r}_final_candidates.json','w'),ensure_ascii=False,indent=1)
    print('written')
