"""Paired hurdle assessment. All time windows are relative to detected contact."""
import argparse,json,subprocess,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'exp15_final'))
from report import write,sections
MODELS=('B','D')
OUT=HERE/'results'
METRICS=['rear_ms','sole_after_cm','rise_cm','sole_peak_cm','sole_at_hit_cm','ankle_forward_m_s','ankle_vertical_m_s',
         'body_forward_m_s','peak_force_N','impulse_norm_Ns','braking_Ns','opposite_floor_mean_N',
         'post_peak_deg_s','recovery_s']
def read(folder):
    name=folder.name
    m=json.loads((folder/'EXP15F_A.json').read_text())
    seed=m['seed']
    assert seed==int(folder.parent.name) and len(m['rows'])==10
    source=HERE.parent/'exp22/EXP22_20261217_200354'/(name+'.done')
    assert m['hurdle_checkpoint']==source.read_text().strip() and m['mode']=='EXP15F'
    with np.load(folder/'EXP15F_A.npz') as z:
        F,H,init=z['frames'],z['touches'],z['init']
    with np.load(folder/'feet.npz') as z:
        X=z['samples']
        dt=float(z['dt'])
        assert np.isclose(z['floor_z'],0)
    step=m['dt']
    q=X.shape[1]
    assert np.isclose(q*dt,step) and X.shape==(len(F),q,10,40)
    runs=[]; events=[]; traces=[]
    for i,r in enumerate(m['rows']):
        f=F[:,i]
        f=f[np.isfinite(f[:,0])].astype(float)
        x=X[:len(f),:,i].reshape(-1,2,20).astype(float)
        omega=np.degrees(np.linalg.norm(f[:,6:8],axis=1))
        tilt=np.degrees(np.arctan2(np.linalg.norm(f[:,3:5],axis=1),-f[:,5]))
        gates=[(sl,ok) for label,sl,ok in sections(f[:,0],f[:,1],m) if label.startswith('Hurdle')]
        key=dict(model=name,seed=seed,pair=i+1)
        runs.append(dict(**key,entered=int(gates[0][0] is not None),passed=int(all(b for _,b in gates)),
                         hurdle_s=(gates[-1][0].stop-gates[0][0].start)*step if all(b for _,b in gates) else '',
                         finished=int(r['status'] in ['finished','bonus']),goal=r['goal_scored'],
                         lap_s=r['lap_time_s'],reason=r['fail_reason']))
        for j,(sl,ok) in enumerate(gates):
            k=5+j*5
            mask=x[:,:,k+4]>0
            np.testing.assert_array_equal(mask.reshape(-1,q,2).any((1,2)),H[:len(f),i,j,3]>0)
            hits=np.flatnonzero(mask.any(1))
            if not len(hits):continue
            a,b=hits[0],hits[-1]+1
            foot=int(mask[a].argmax())
            v=x[:,foot]
            # First 100 ms after initial trailing-foot side contact, same foot and hurdle.
            end=a+round(.1/dt)
            valid=end<=len(x)
            force=v[a:end,k:k+3]
            floor=x[a:end,1-foot,4]
            peak=np.linalg.norm(force,axis=1).max()
            suspect=bool(peak>5000 or np.max(abs(floor))>5000)
            # Preserve raw outliers, exclude flagged windows from force comparisons.
            good=valid and not suspect
            before=round(.02/dt)
            vel=(v[a-1,:3]-v[a-1-before,:3])/(dt*before)
            start=(b-1)//q+1
            other=np.flatnonzero(H[start:len(f),i,j+1:,:2].any(axis=(1,2)))
            stop=min(len(f),start+round(2/step),start+other[0] if len(other) else len(f))
            w=omega[start:stop]
            stable=(tilt[start:stop]<=5)&(w<=20)
            n=round(.2/step)
            recover=np.flatnonzero(np.convolve(stable.astype(int),np.ones(n),'valid')==n) if len(w)>=n else []
            window=round(.3/dt)
            after=100*v[a:a+window,3].max() if a+window<=len(v) else None
            event=dict(sole_after_cm=after,rise_cm=after-100*v[a,3] if after is not None else None,**key,hurdle=j+1,foot='LR'[foot],passed=int(ok),first_s=a*dt,
                rear_ms=len(hits)*dt*1000,sole_peak_cm=100*v[max(0,a-round(.3/dt)):a+1,3].max(),
                sole_at_hit_cm=100*v[a,3],ankle_forward_m_s=-vel[1],ankle_vertical_m_s=vel[2],
                body_forward_m_s=-f[a//q,10],suspect_force=int(suspect),raw_peak_N=peak,
                peak_force_N=peak if good else None,
                impulse_norm_Ns=np.linalg.norm(force.sum(0))*dt if good else None,
                braking_Ns=force[:,1].sum()*dt if good else None,
                opposite_floor_mean_N=floor.mean() if good else None,
                post_peak_deg_s=w[:round(.5/step)].max() if len(w)>=round(.5/step) else None,
                recovery_s=recover[0]*step if len(recover) else None)
            events.append(event)
            for t in range(max(0,a-round(.3/dt)),min(len(v),a+round(.5/dt))):
                traces.append(dict(**key,hurdle=j+1,foot='LR'[foot],relative_ms=round((t-a)*dt*1000),
                    ankle_forward_m=v[a,1]-v[t,1],ankle_z_m=v[t,2],sole_z_m=v[t,3],
                    Fx_N=v[t,k],Fy_N=v[t,k+1],Fz_N=v[t,k+2],opposite_floor_N=x[t,1-foot,4],
                    rear_side=int(mask[t,foot]),omega_deg_s=omega[t//q]))
    return init,runs,events,traces

def summarize(out,runs,events,traces):
    write(out/'runs.csv',runs)
    if events:
        write(out/'events.csv',events)
        write(out/'trajectories.csv',traces)
    lines=['# EXP24 허들 접촉 분석','', '모델 | 주행 | 허들 진입 | 세 허들 통과 | 골 | 완주 | 완주 평균(초)',
           '---|---:|---:|---:|---:|---:|---:']
    groups=[]
    for name in MODELS:
        rows=[r for r in runs if r['model']==name]
        times=[float(r['lap_s']) for r in rows if r['finished']]
        vals=[len(rows)]+[sum(r[k] for r in rows) for k in ('entered','passed','goal','finished')]
        lines.append(' | '.join(map(str,[name,*vals,round(np.mean(times),2) if times else '—'])))
        groups.append({(r['seed'],r['pair'],r['hurdle']):r for r in events if r['model']==name})
    lines+=['','같은 시드·출발 번호·허들에서 양쪽 모두 뒷발 측면 접촉이 관측된 경우만 비교했다. 각 열은 중앙값이다. 한 주행에서 최대 3개 허들이 포함된다.','',
            '지표 | 쌍 | B | D | 쌍별 차이 D−B','---|---:|---:|---:|---:']
    A,C=groups
    stats=[]
    for k in METRICS:
        pairs=[(A[i][k],C[i][k]) for i in sorted(A.keys()&C.keys()) if A[i][k] is not None and C[i][k] is not None]
        if pairs:
            a,c=np.array(pairs).T
            vals=[round(float(np.median(v)),4) for v in (a,c,c-a)]
        else:vals=['—']*3
        stats.append(dict(metric=k,n=len(pairs),B=vals[0],D=vals[1],paired_delta=vals[2]))
        lines.append(' | '.join(map(str,stats[-1].values())))
    lines+=['',f"힘 이상치 표시 {sum(r['suspect_force'] for r in events)}건. 회복 미관측 {sum(r['recovery_s'] is None for r in events)}건. 세부 정의는 README.md 참고."]
    write(out/'paired.csv',stats)
    text='\n'.join(lines)
    (out/'summary.md').write_text(text+'\n')
    print(text,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,default=5,choices=range(1,6),help='2401부터 사용할 시드 개수')
    p.add_argument('--report-only',action='store_true')
    a=p.parse_args()
    runs=[];events=[];traces=[]
    for seed in range(2401,2401+a.seeds):
        first=None
        for name in MODELS:
            folder=OUT/str(seed)/name
            folder.mkdir(parents=True,exist_ok=True)
            if not (folder/'feet.npz').is_file():
                if a.report_only:raise FileNotFoundError(folder)
                print('평가 시작',seed,name,flush=True)
                with (folder/'eval.log').open('w') as log:
                    code=subprocess.call([sys.executable,'-u',str(HERE/'record.py'),str(folder)],stdout=log,stderr=subprocess.STDOUT)
                if code:raise SystemExit((folder/'eval.log').read_text()[-2000:])
            init,r,e,t=read(folder)
            if first is not None:np.testing.assert_allclose(first,init,rtol=0,atol=1e-5)
            else:first=init
            runs.extend(r);events.extend(e);traces.extend(t)
            print('확인 완료',seed,name,len(r),'주행',len(e),'접촉 구간',flush=True)
        summarize(OUT if a.seeds==5 else folder.parent,runs,events,traces)
    print('완료',OUT if a.seeds==5 else folder.parent)
if __name__=='__main__':main()
