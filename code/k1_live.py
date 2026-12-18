"""K1 live04 course driver and policy blend."""
from pathlib import Path
import math
import numpy as np
import torch
import k1_course as k

HERE = Path(__file__).resolve().parent
gates = []
CASES = {"A": (.6, .5, .5, .5)}
DURATIONS = {"EXP15F": 1.5}

def driver(c,case):
    from k1_course import CourseFollower
    d=CourseFollower(c)
    rough,*hurdles=CASES[case]
    a,b=d.tasks[0],d.tasks[-1]
    x,y=a.path.T
    mask=(abs(y)<=c.half_w)&(x>=c.rough_x0-.5)&(x<=c.rough_x1+.3)
    assert mask.any() and np.allclose(a.speeds[mask],.4)
    a.speeds[mask]=rough
    x,y=b.path.T
    for hy,hurdle in zip(c.low_hurdle_positions,hurdles,strict=True):
        mask=(abs(x)<=c.half_w)&(abs(y-hy)<.8)
        assert mask.any() and np.allclose(b.speeds[mask],.3)
        b.speeds[mask]=hurdle
    return d

class Feedback:
    def __init__(self, original):
        self.original=original
        self.reset()

    def reset(self):
        self.original.reset()
        self.x=None

    def relocalize(self):
        self.reset()

    def command(self,s):
        if s.y>=self.original.y_end:
            return None
        # Avoid chasing the ball after it has rolled away or crossed behind us.
        fallback=self.original.command(s)
        if self.x is None:
            self.x=s.ball_x
        if .02 < s.ball_y-s.y < .65:
            self.x+=(1-math.exp(-s.dt/.08))*(s.ball_x-self.x)
            dx=self.original.target[0]-self.x
            dy=max(.3,self.original.target[1]-s.ball_y)
            yaw=math.pi/2+max(-.22,min(.22,math.atan2(-dx,dy)))
            ex=self.x-(s.ball_y-s.y)*math.cos(yaw)/math.sin(yaw)
            err=math.atan2(math.sin(yaw-s.yaw),math.cos(yaw-s.yaw))
            return self.original.speed,max(-.2,min(.2,2*(s.x-ex))),max(-1.,min(1.,2*err))
        return fallback

class Soccer:
    def __init__(self,c,mode):
        self.d=driver(c,'A')
        self.sample=(0.,)*4
        if mode in ('EXP14B','EXP14D'):
            pose=self.d.tasks[2]
            pose.tol=.02
            pose.yaw_tol=.04
        if mode in ('EXP14C','EXP14D'):
            self.d.tasks[3]=Feedback(self.d.tasks[3])

    def command(self,s):
        cmd=self.d.command(s)
        self.sample=(s.ball_x,s.ball_y,s.yaw,self.d.k)
        return cmd

    def reset(self):
        self.d.reset()

    def on_respawn(self):
        self.d.on_respawn()
class Flat(Soccer):
    def __init__(self,c,mode):
        super().__init__(c,mode)
        self.c=c
        self.zones=[]
        for k in (0,4):
            t=self.d.tasks[k]
            x,y=t.path.T
            # Only axis-aligned straights. Include the follower's 0.6 m lookahead
            # in the speed table, so it brakes before entering the next zone.
            if k==0:
                m=((abs(y)<1e-5)&(x>c.rough_x1+.4)&(x<c.L-1.05)) | ((abs(x-c.L)<1e-5)&(y>1.05)&(y<c.L-1.05)&((y<c.stairs_y0-.65)|(y>c.stairs_y1+.4)))
            else:
                m=(abs(x)<1e-5)&(y<c.L-1.05)&((y>max(c.low_hurdle_positions)+1.5)|((y<min(c.low_hurdle_positions)-.9)&(y>c.lap_end_y-.65)))
            m &= np.isclose(t.speeds,.6)
            t.speeds[m]=.84
            n=int(.6/t.ds)+1
            self.zones.append(np.flatnonzero(np.convolve(m.astype(int),np.ones(n),mode='valid')==n))
    def command(self, s):
        vx, vy, wz = super().command(s)
        c = self.c
        if (abs(s.x - c.L) <= c.half_w + .2
                and c.stairs_y0 <= s.y < c.stairs_top_y[0]
                and abs(vx - .3) < 1e-6):
            vx = .4
        return vx, vy, wz


class Gate:
    def __init__(self, driver, course):
        self.driver=driver
        self.y=max(course.low_hurdle_positions)+1.5
        self.limit=course.half_w+.2
        self.active=False
    def reset(self):
        self.driver.reset()
        self.active=False
    def command(self,s):
        cmd=self.driver.command(s)
        if self.driver.d.k==4 and abs(s.x)<=self.limit and s.y<=self.y:
            self.active=True
        return cmd

class Mixer:
    def __init__(self,base,hurdle,gates,mode,dt):
        self.base,self.hurdle,self.gates,self.mode=base,hurdle,gates,mode
        self.count=np.zeros(len(gates),int)
        self.steps=max(1,round(DURATIONS[mode]/dt))
        self.prev=None
    def __call__(self,obs):
        self.on=np.array([g.active for g in self.gates])
        self.count=np.where(self.on,self.count+1,0)
        if self.mode in ('EXP15A','EXP15B'):
            self.alpha=np.full(len(self.gates),float(self.mode=='EXP15B'))
            a=(self.base if self.mode=='EXP15A' else self.hurdle)(obs)
        else:
            self.alpha=np.minimum(self.count/self.steps,1.)
            x=self.base(obs)
            y=self.hurdle(obs)
            w=torch.as_tensor(self.alpha,device=x.device,dtype=x.dtype)[:,None]
            a=torch.lerp(x,y,w)
        self.jump=torch.zeros_like(a[:,0]) if self.prev is None else (a-self.prev).square().mean(1).sqrt()
        self.prev=a.clone()
        return a
class ViewerGate(Gate):
    def on_respawn(self):
        self.driver.on_respawn()

def make_policy(env,device):
    gates.clear()
    gates.extend([None]*env.unwrapped.num_envs)
    base=k.load_checkpoint_policy(env,HERE/'base.pt',device)
    hurdle=k.load_checkpoint_policy(env,HERE/'hurdle.pt',device)
    return Mixer(base,hurdle,gates,'EXP15F',env.unwrapped.step_dt)

def make_driver(course,env_id):
    assert env_id<len(gates)
    gate=ViewerGate(Flat(course,'EXP14D'),course)
    gates[env_id]=gate
    return gate
