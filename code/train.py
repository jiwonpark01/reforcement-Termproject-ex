"""EXP16: fixed EXP06B terrain, three foot clearance targets."""
import argparse
import os
from pathlib import Path
from dataclasses import dataclass

ROOT = Path(__file__).resolve().parents[2]
LOCO = ROOT / 'third_party/cyclo_mjlab_locomotion'
os.environ.setdefault('MUJOCO_GL','egl')
import numpy as np
import torch
import mujoco
import k1_course
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainOutput, TerrainGeometry
from cyclo_mjlab_locomotion.upstream import load_upstream_script

TASK = 'Cyclo-Velocity-Loco-Stairs-K1-Rev1-v0'
RUN = '2026-12-15_23-17-57_EXP06B_fixed_from5346'
FILE = 'model_5545.pt'

@dataclass(kw_only=True)
class Hurdles(SubTerrainCfg):
    vary: bool = False

    def function(self, difficulty, spec, rng):
        # Two square rings keep approaches possible at arbitrary yaw.
        body = spec.body('terrain')
        parts = []
        def box(x, y, z, sx, sy, sz, color):
            g = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                              pos=(4+x,4+y,z),size=(sx,sy,sz))
            parts.append(TerrainGeometry(geom=g,color=color))
        box(0,0,-.05,4,4,.05,(.5,.5,.5,1.))
        # Equal random draws in B and C. Shapes are sampled once per tile.
        gap = rng.uniform(1.5,2.5)
        first = rng.uniform(1.1,min(1.8,3.85-gap))
        for i in range(2):
            h = np.clip(rng.uniform(.08,.16)+rng.uniform(-.01,.01),.08,.16)
            w = rng.uniform(.08,.12)
            r = first+i*gap
            if not self.vary:
                h,w,r = .143,.10,1.4+i*1.944
            t = w/2
            for sign in (-1,1):
                box(sign*r,0,h/2,t,r+t,h/2,(.9,.55,.2,1.))
                box(0,sign*r,h/2,r-t,t,h/2,(.9,.55,.2,1.))
        return TerrainOutput(origin=np.array([4.,4.,0.]),geometries=parts)

def configure(train, arm):
    cfg=train.TrainConfig.from_task(TASK)
    cfg.env.scene.num_envs=2048
    cfg.env.rewards['foot_clearance'].params['target_height']=dict(A=.12,B=.15,C=.18)[arm]
    gen=cfg.env.scene.terrain.terrain_generator
    cmd=cfg.env.commands['base_velocity']
    assert gen.curriculum and gen.num_cols==20 and gen.size==(8.,8.)
    assert cmd.flat_terrain_cols==5 and tuple(cmd.stairs_lin_vel_x)==(.3,.8)
    tiles=gen.sub_terrains
    assert list(tiles)==['flat','pyramid_stairs','pyramid_stairs_inv']
    for key in ('pyramid_stairs','pyramid_stairs_inv'):
        tiles[key].step_height_range=(.02,.15)
        tiles[key].proportion=.325
    tiles['hurdles']=Hurdles(proportion=.10,size=gen.size,vary=False)
    a=cfg.agent
    a.resume=True
    a.load_run=RUN
    a.load_checkpoint=FILE
    a.seed=42
    a.max_iterations=300
    # 5545 + N - 1 is the index after N updates.
    a.save_interval=5
    a.run_name='EXP16'+arm+'_clearance'+dict(A='12',B='15',C='18')[arm]+'cm_from5545'
    path=LOCO/'logs/rsl_rl'/a.experiment_name/RUN/FILE
    if not path.is_file():
        raise FileNotFoundError(path)
    weights=np.array([v.proportion for v in tiles.values()])
    counts=np.bincount(np.searchsorted(np.cumsum(weights/weights.sum()),np.arange(20)/20+.001))
    assert counts.tolist()==[5,7,6,2]
    print(a.run_name,path,dict(zip(tiles,counts.tolist())),flush=True)
    return cfg

def check(cfg):
    tiles=cfg.env.scene.terrain.terrain_generator.sub_terrains
    if 'hurdles' not in tiles:
        return
    tile=tiles['hurdles']
    rng=np.random.default_rng(42)
    heights=[]
    for _ in range(20):
        spec=mujoco.MjSpec()
        spec.worldbody.add_body(name='terrain')
        tile.function(.5,spec,rng)
        model=spec.compile()
        assert model.ngeom==9
        r=model.geom_pos[[1,5],:2]
        radii=4-r[:,0]
        assert 1.5<=np.diff(radii)[0]<=2.5 and radii[1]<3.9
        heights.extend(2*model.geom_size[[1,5],2])
    assert (np.ptp(heights)>0)==tile.vary
    print('Compiled 20 tiles. Height range:',min(heights),max(heights))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=list('ABC'),nargs='?')
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    os.chdir(LOCO)
    train=load_upstream_script('train')
    if args.check:
        for arm in 'ABC':
            cfg=configure(train,arm)
            assert cfg.env.rewards['foot_clearance'].params['target_height']==[.12,.15,.18]['ABC'.index(arm)]
            check(cfg)
        state=torch.load(LOCO/'logs/rsl_rl/k1_velocity_stairs'/RUN/FILE,map_location='cpu',weights_only=False)
        assert state['iter']==5545
        print('Checkpoint OK')
    elif args.arm:
        cfg=configure(train,args.arm)
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        train.launch_training(TASK,cfg)
    else:
        p.error('Choose A, B or C')
