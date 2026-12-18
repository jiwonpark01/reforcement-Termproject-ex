"""EXP22: continue EXP06B-200 for 300 updates at 50% hurdle columns."""
from pathlib import Path
import sys,os,io,contextlib
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'exp16'))
import train as base
os.chdir(base.LOCO)
trainer=base.load_upstream_script('train')

def configure(arm,tag):
    parent={'B':'A','D':'C'}[arm]
    with contextlib.redirect_stdout(io.StringIO()):
        cfg=base.configure(trainer,parent)
    g=cfg.env.scene.terrain.terrain_generator
    tiles=g.sub_terrains
    for key in ('pyramid_stairs','pyramid_stairs_inv'):
        tiles[key].proportion=.125
    tiles['hurdles'].proportion=.50
    weights=np.array([t.proportion for t in tiles.values()])
    counts=np.bincount(np.searchsorted(np.cumsum(weights/weights.sum()),np.arange(g.num_cols)/g.num_cols+.001,side='right'))
    assert counts.tolist()==[5,3,2,10]
    a=cfg.agent
    a.run_name=tag+'_'+arm
    target=cfg.env.rewards['foot_clearance'].params['target_height']
    assert target=={'B':.12,'D':.18}[arm]
    assert a.resume and a.load_checkpoint=='model_5545.pt' and a.load_run==base.RUN
    assert a.seed==42 and a.max_iterations==300 and cfg.env.scene.num_envs==2048
    print(a.run_name,'target',target,'columns',counts.tolist(),'source',a.load_run,a.load_checkpoint)
    return cfg

if __name__=='__main__':
    arm,tag=sys.argv[1:]
    if arm=='check':
        for key in 'BD':base.check(configure(key,tag))
        log=base.LOCO/'logs/rsl_rl/k1_velocity_stairs'
        state=base.torch.load(log/base.RUN/base.FILE,map_location='cpu',weights_only=False)
        assert state['iter']==5545
    else:
        if not base.torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        trainer.launch_training(base.TASK,configure(arm,tag))
