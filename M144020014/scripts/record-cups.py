"""Cup Stacking local recording, using the official controller and recorder."""
import argparse, os, runpy, socket, subprocess, sys, signal, time, io, re, math
from datetime import datetime
from pathlib import Path
from PIL import Image

# Preview-only cameras (--views): shown in the window, never written to the dataset.
# (name, label, position, look-at target, up hint), env-local metres.
# +y is a wall right behind the cups, so the side view looks from the +x end of the table.
# Side view lowered towards cup-top height; second view from behind/above the robot base (9.0, 6.0, 0.9).
VIEWS=[('view_side','側視（從 +x 端看向 -x）',(9.65,6.42,1.06),(9.02,6.47,1.00),(0,0,1)),
       ('view_base','基座視角',(9.30,5.70,1.06),(9.00,6.52,1.00),(0,0,1))]  # offset +x (behind the base the arm hides the cups), side-view height

def lookat_opengl(pos,target,up):
    """Quaternion (w,x,y,z) of an OpenGL camera (-z forward, +y up) at pos looking at target."""
    f=[t-p for t,p in zip(target,pos)]; n=math.sqrt(sum(v*v for v in f)); f=[v/n for v in f]
    cross=lambda a,b:[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
    r=cross(f,up); n=math.sqrt(sum(v*v for v in r)); r=[v/n for v in r]; u=cross(r,f)
    m=[[r[i],u[i],-f[i]] for i in range(3)]
    w=math.sqrt(max(0.0,1+m[0][0]+m[1][1]+m[2][2]))/2
    return (w,(m[2][1]-m[1][2])/(4*w),(m[0][2]-m[2][0])/(4*w),(m[1][0]-m[0][1])/(4*w))

def parse_args(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['auto','manual'])
    p.add_argument('--count',type=int)
    p.add_argument('--seed',type=int,default=101)
    p.add_argument('--name',help='New local dataset name, without owner')
    p.add_argument('--sensitivity',type=float,default=0.65)
    p.add_argument('--save-rule',choices=['eval','sm'],default='eval',
                   help='auto mode: eval = state machine check AND evaluation check (|dx|,|dy|<=2 cm, dz 8-10 cm); sm = official state machine check only (|dx|,|dy|<5 cm)')
    p.add_argument('--sm',choices=['official','v2','v3','v4','v5','v6','v7','p5a'],default='official',
                   help='auto mode: official = course state machine; v2 = cup_sm_v2.py; v3 = cup_sm_v3.py; v4 = V4-Simple; v5 = cup_sm_v5.py constant speed; v6 = cup_sm_v6.py state-based phase ends; v7 = cup_sm_v7.py S-curve horizontal moves; p5a = V5 with V7.8-C2 carry only (eval save rule)')
    p.add_argument('--export-mode',choices=['strict','act'],default='strict',
                   help='v7 export decision (P2): strict = existing rule, any phase 1/5 overshoot rejects (default); act = ACT training rule, a pure hand overshoot of phase 1/5 is kept as a diagnostic, everything else as strict plus explicit checks (cup_export_rule.py). Both decisions are logged; control is identical')
    p.add_argument('--cup-range',choices=['default','eval'],default='default',
                   help='cup position range: task default (blue +-5 cm, pink +2..+5 cm) or the eval file '
                        '(both +-10 cm around the eval centres blue (8.90, 6.48), pink (9.10, 6.48))')
    p.add_argument('--light-range',choices=['default','eval'],default='default',
                   help='light range: task default (4500-5500, 5300-5900 K) or the eval file (2500-8000, 3000-6500 K)')
    p.add_argument('--stop-on-fail',action='store_true',
                   help='auto mode: stop recording at the first attempt that is not saved or takes more than 20 s (1200 steps)')
    p.add_argument('--overshoot-frac',type=float,default=0.0,
                   help='v3 only: fraction of episodes that first carry past the pink cup along world +X, then return (0 = off)')
    p.add_argument('--overshoot-range',type=float,nargs=2,default=(0.010,0.020),metavar=('LO','HI'),
                   help='overshoot distance range in metres (default 0.010 0.020)')
    p.add_argument('--v7-p1-dec',type=int,default=45,help='v7: decel steps of phase 1 (above the blue cup); default 45 (V7.0, V7.1)')
    p.add_argument('--v7-carry-dec',type=int,default=45,help='v7: decel steps of the carry; default 45 = V7.0, 150 = V7.1')
    p.add_argument('--v7-lat-fb',action='store_true',help='v7: V7.2 bounded lateral feedback in the carry (off by default; V7.2 = with --v7-carry-dec 150)')
    p.add_argument('--v7-lat-kp',type=float,default=0.5,help='v7 lateral feedback gain (default 0.5)')
    p.add_argument('--v7-lat-limit-mm',type=float,default=2.0,help='v7 lateral feedback limit in mm (default 2.0)')
    p.add_argument('--v7-lat-rate-mm',type=float,default=0.05,help='v7 lateral feedback change per step in mm (default 0.05)')
    p.add_argument('--v7-lat-ramp',type=int,default=20,help='v7 lateral feedback ramp-in over the first decel steps (default 20)')
    p.add_argument('--v7-cmd-check',choices=['legacy','strict','fix'],default='legacy',help='v7 command check: legacy = V7.2 as recorded; strict = exact check of the command sent to the IK (commands unchanged); fix = V7.3-A, exact check + command built at the goal and float representation corrected')
    p.add_argument('--v7-prog-limit',action='store_true',help='v7: V7.3-B carry progress limiter (needs --v7-cmd-check fix)')
    p.add_argument('--v7-prog-lookahead',type=float,default=12,help='V7.3-B look-ahead in steps (default 12)')
    p.add_argument('--v7-prog-recover',type=float,default=12,help='V7.3-B recovery of the multiplier, steps from 0 to 1 (default 12)')
    p.add_argument('--v7-along-fb',action='store_true',help='v7: V7.4 bounded integral feedback along the carry (needs --v7-lat-fb and --v7-cmd-check fix, not --v7-prog-limit)')
    p.add_argument('--v7-along-ki',type=float,default=0.2,help='V7.4 integral gain per step (default 0.2)')
    p.add_argument('--v7-along-rate-mm',type=float,default=0.05,help='V7.4 change of the pull-back per step in mm (default 0.05)')
    p.add_argument('--v7-along-max-mm',type=float,default=1.0,help='V7.4 largest pull-back in mm (default 1.0)')
    p.add_argument('--v7-hold-retreat',action='store_true',help='v7: V7.5-A, on a carry guard hold the along pull-back may grow by at most 0.2 mm above its value when the hold began (needs --v7-along-fb)')
    p.add_argument('--v7-along-damp',action='store_true',help='v7: V7.7-A, after the first carry guard hold the along pull-back gets a speed term D = clip(Kv w (e_k - e_k-1)), a = I + D (needs --v7-along-fb)')
    p.add_argument('--v7-along-kv',type=float,default=0.5,help='v7: V7.7-A damping gain in steps (default 0.5)')
    p.add_argument('--v7-along-damp-max-mm',type=float,default=0.08,help='v7: V7.7-A |D| limit in mm (default 0.08)')
    p.add_argument('--v7-along-aw',action='store_true',help='v7: V7.7-B, after the first carry guard hold a shrinking lead is integrated as max(0, e + 4u) (needs --v7-along-fb)')
    p.add_argument('--v7-settle',choices=['b','c1','c2'],default='b',help='v7: carry changeover rule: b = position + 3-D step (default, V7.7-B), c1 = b + |hand speed along the carry| <= 0.02 mm/step, c2 = c1 + |change of the along pull-back| <= 0.01 mm/step (V7.7-C)')
    p.add_argument('--v7-along-tail',action='store_true',help='v7: V7.8, after the first carry guard hold the along integral gain drops to 0.03 once 12 or fewer nominal steps are left (needs --v7-along-fb)')
    p.add_argument('--v7-carry-first-brake-steps',type=int,default=None,help='v7: V7.9, look-ahead steps of the first carry guard hold window that starts in the decel (default: same as the guard, 4); later windows and phase 1 keep 4')
    p.add_argument('--recover-frac',type=float,default=0.0,
                   help='v6: fraction of episodes with recovery excursions (blue and pink drawn independently; default 0 = off)')
    p.add_argument('--p5a-tail-guard',action='store_true',help='P5-A revision 1: allow slow motion through the final 0.05 mm under pullback')
    p.add_argument('--views',action='store_true',help='also show side and top preview cameras (not recorded)')
    p.add_argument('--diag',help='Diagnostics JSONL path (default: diagnostics/<name>.jsonl beside this script)')
    a=p.parse_args(argv)
    manual=a.mode=='manual'
    if a.sm=='p5a' and (manual or a.save_rule!='eval'): p.error('--sm p5a needs auto mode and --save-rule eval')
    if a.p5a_tail_guard and a.sm!='p5a': p.error('--p5a-tail-guard needs --sm p5a')
    count=a.count if a.count is not None else (1 if manual else 3)
    if count<1 or not 0<a.sensitivity<=2: p.error('Invalid count or sensitivity')
    if not 0<=a.overshoot_frac<=1 or not 0<=a.overshoot_range[0]<=a.overshoot_range[1]<=0.05: p.error('Invalid overshoot settings')
    if a.overshoot_frac>0 and (manual or a.sm!='v3'): p.error('--overshoot-frac needs auto mode with --sm v3')
    if not 0<=a.recover_frac<=1: p.error('Invalid --recover-frac')
    if a.export_mode=='act' and (manual or a.sm!='v7' or a.save_rule!='eval'): p.error('--export-mode act needs auto mode with --sm v7 and --save-rule eval')
    if a.recover_frac>0 and (manual or a.sm!='v6'): p.error('--recover-frac needs auto mode with --sm v6')
    if (a.v7_p1_dec,a.v7_carry_dec)!=(45,45) and (manual or a.sm!='v7'): p.error('--v7-p1-dec/--v7-carry-dec need auto mode with --sm v7')
    if not 2<=a.v7_p1_dec<=400 or not 2<=a.v7_carry_dec<=400: p.error('v7 decel steps must be 2..400')
    lat_set=(a.v7_lat_kp,a.v7_lat_limit_mm,a.v7_lat_rate_mm,a.v7_lat_ramp)!=(0.5,2.0,0.05,20)
    if (a.v7_lat_fb or lat_set) and (manual or a.sm!='v7'): p.error('--v7-lat-* need auto mode with --sm v7')
    if lat_set and not a.v7_lat_fb: p.error('--v7-lat-kp/-limit-mm/-rate-mm/-ramp need --v7-lat-fb')
    prog_set=(a.v7_prog_lookahead,a.v7_prog_recover)!=(12,12)
    if (a.v7_cmd_check!='legacy' or a.v7_prog_limit or prog_set) and (manual or a.sm!='v7'): p.error('--v7-cmd-check/--v7-prog-* need auto mode with --sm v7')
    if a.v7_prog_limit and a.v7_cmd_check!='fix': p.error('--v7-prog-limit needs --v7-cmd-check fix')
    if prog_set and not a.v7_prog_limit: p.error('--v7-prog-lookahead/-recover need --v7-prog-limit')
    if not (1<=a.v7_prog_lookahead<=100 and 1<=a.v7_prog_recover<=100): p.error('Invalid v7 progress limiter settings')
    along_set=(a.v7_along_ki,a.v7_along_rate_mm,a.v7_along_max_mm)!=(0.2,0.05,1.0)
    if (a.v7_along_fb or along_set) and (manual or a.sm!='v7'): p.error('--v7-along-* need auto mode with --sm v7')
    if along_set and not a.v7_along_fb: p.error('--v7-along-ki/-rate-mm/-max-mm need --v7-along-fb')
    if a.v7_along_fb and (not a.v7_lat_fb or a.v7_cmd_check!='fix' or a.v7_prog_limit): p.error('--v7-along-fb needs --v7-lat-fb and --v7-cmd-check fix, without --v7-prog-limit')
    if a.v7_settle!='b' and (manual or a.sm!='v7'): p.error('--v7-settle needs auto mode with --sm v7')
    if a.v7_carry_first_brake_steps is not None and (manual or a.sm!='v7' or a.v7_carry_first_brake_steps<1): p.error('--v7-carry-first-brake-steps needs auto mode with --sm v7 and a value >= 1')
    if a.v7_along_tail and (manual or a.sm!='v7' or not a.v7_along_fb): p.error('--v7-along-tail needs auto mode with --sm v7 and --v7-along-fb')
    if a.v7_along_aw and (manual or a.sm!='v7' or not a.v7_along_fb): p.error('--v7-along-aw needs auto mode with --sm v7 and --v7-along-fb')
    if a.v7_along_damp and (manual or a.sm!='v7' or not a.v7_along_fb): p.error('--v7-along-damp needs auto mode with --sm v7 and --v7-along-fb')
    if not (0<a.v7_along_kv<=5 and 0<a.v7_along_damp_max_mm<=1): p.error('--v7-along-kv must be in (0,5], --v7-along-damp-max-mm in (0,1]')
    if a.v7_hold_retreat and (manual or a.sm!='v7' or not a.v7_along_fb): p.error('--v7-hold-retreat needs auto mode with --sm v7 and --v7-along-fb')
    if not (0<a.v7_along_ki<=1 and 0<a.v7_along_rate_mm<=0.5 and 0<a.v7_along_max_mm<=5): p.error('Invalid v7 along feedback settings')
    if not (0<a.v7_lat_kp<=1 and 0<a.v7_lat_limit_mm<=5 and 0<a.v7_lat_rate_mm<=0.5 and 1<=a.v7_lat_ramp<=150): p.error('Invalid v7 lateral feedback settings')
    name=a.name or 'cup_'+a.mode+'_'+datetime.now().strftime('%Y%m%d_%H%M%S')
    if not re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_-]{0,75}',name): p.error('Invalid name')
    return p,a,manual,count,name

def main():
    p,a,manual,count,name=parse_args()
    repo='local/'+name
    root=Path(os.environ['HF_LEROBOT_HOME'])/repo
    if root.exists(): p.error('請更換名稱，保留現有資料：'+str(root))
    print('DATASET',root,flush=True)
    sock,child=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
    sock.setblocking(False)
    window=subprocess.Popen([sys.executable,str(Path(__file__).with_name('cup-window.py')),str(child.fileno()),a.mode]+(['views'] if a.views else []),pass_fds=(child.fileno(),))
    child.close()
    stop=False
    def halt(*_):
        nonlocal stop
        stop=True
    def send(data):
        try: sock.send(data)
        except BlockingIOError: pass
        except (BrokenPipeError,ConnectionResetError): halt()
    def show(msg):
        nonlocal last
        send(msg.encode())
        now=time.monotonic()
        if now-last<1/24: return
        last=now
        if a.views:
            img=grid()
            nonlocal snap
            if not snap:
                img.save(diag_path.with_suffix('.views.png')); snap=True
        else:
            img=Image.fromarray(torch.cat([env.scene[k].data.output['rgb'][0] for k in ('front','wrist')],dim=1).cpu().numpy())
        buffer=io.BytesIO()
        img.save(buffer,format='JPEG',quality=80 if a.views else 85)
        if buffer.tell()<185000: send(buffer.getvalue())
    def grid():
        tiles=[Image.fromarray(env.scene[k].data.output['rgb'][0].cpu().numpy()).resize((480,360)) for k in ('front','wrist')+tuple(v[0] for v in VIEWS)]
        img=Image.new('RGB',(960,720))
        for i,t in enumerate(tiles): img.paste(t,((i%2)*480,(i//2)*360))
        return img
    def aligned():
        delta=env.scene['blue_cup'].data.root_pos_w[0]-env.scene['pink_cup'].data.root_pos_w[0]
        x,y,z=delta.tolist()
        return abs(x)<=0.02 and abs(y)<=0.02 and 0.08<=z<=0.10
    last=0
    snap=False
    env=app=rec=diag=None
    diag_path=Path(a.diag) if a.diag else Path(__file__).with_name('diagnostics')/(name+'.jsonl')
    try:
        task='HCIS-CupStacking-SingleArm-v0'
        sys.argv=['scripts/datagen/generate.py','--task',task,'--num_envs','1','--num_demos',str(count),'--seed',str(a.seed),'--device','cuda:0','--enable_cameras','--headless','--record','--use_lerobot_recorder','--lerobot_dataset_repo_id',repo]
        g=runpy.run_path(sys.argv[0],run_name='cup_course_helpers')
        app=g['simulation_app']
        import torch, gymnasium as gym
        cfg=g['parse_env_cfg'](task,device='cuda:0',num_envs=1)
        cfg.use_teleop_device('keyboard')
        cfg.seed=a.seed
        opts=g['args_cli']
        g['_configure_env_cfg'](cfg,opts,False,'./datasets','dataset.hdf5')
        # Collection ranges (assignment 2.1 / 5.4.3 allow changing them): the task's events are
        # domain_randomize_0 (cups apart) and domain_randomize_1 (rect light); the package is not edited.
        ev=cfg.events
        if a.cup_range=='eval':
            # the eval file also moves the centres (task: blue (8.95, 6.52), pink (9.07, 6.43));
            # cup_v3_wide was recorded before this fix, around the task centres
            ev.domain_randomize_0.params['pose_ranges']={c:{'x':(-0.1,0.1),'y':(-0.1,0.1),'z':(0.0,0.0)} for c in ('blue_cup','pink_cup')}
            cfg.scene.blue_cup.init_state.pos=(8.90,6.48,1.0)
            cfg.scene.pink_cup.init_state.pos=(9.10,6.48,1.0)
        if a.light_range=='eval':
            ev.domain_randomize_1.params['intensity_range']=(2500.0,8000.0)
            ev.domain_randomize_1.params['color_temperature_range']=(3000.0,6500.0)
        print('RANGES centres blue',cfg.scene.blue_cup.init_state.pos,'pink',cfg.scene.pink_cup.init_state.pos,'| cups',ev.domain_randomize_0.params['pose_ranges'],'min_distance',ev.domain_randomize_0.params['min_distance'],
              '| light',ev.domain_randomize_1.params['intensity_range'],ev.domain_randomize_1.params['color_temperature_range'],flush=True)
        if a.views:
            # Extra scene cameras for the preview only: not observation terms, and dropped
            # from the dataset features below (leisaac adds every scene camera by default).
            from isaaclab.sensors import TiledCameraCfg
            base=cfg.scene.front
            for name,_,pos,tgt,up in VIEWS:
                setattr(cfg.scene,name,base.replace(prim_path='{ENV_REGEX_NS}/'+name,width=480,height=360,
                    offset=TiledCameraCfg.OffsetCfg(pos=pos,rot=lookat_opengl(pos,tgt,up),convention='opengl'),
                    spawn=base.spawn.replace(focal_length=24.0)))
        env=gym.make(task,cfg=cfg).unwrapped
        import leisaac.enhance.managers.lerobot_recorder_manager as leisaac_rec
        build_features=leisaac_rec.build_feature_from_env
        def recorded_cameras_only(env_,dataset_cfg):
            features=build_features(env_,dataset_cfg)
            for name,*_ in VIEWS: features.pop('observation.images.'+name,None)
            return features
        leisaac_rec.build_feature_from_env=recorded_cameras_only
        try: g['_replace_recorder_manager'](env,cfg,opts)
        finally: leisaac_rec.build_feature_from_env=build_features
        try: cams=sorted(k for k in rec_features(env) if k.startswith('observation.images.'))
        except Exception as e: cams=None; print('RECORDED CAMERAS unreadable',repr(e),flush=True)
        print('RECORDED CAMERAS',cams,flush=True)
        if a.views and cams!=['observation.images.front','observation.images.wrist']: raise SystemExit('只允許錄製 front 與 wrist：'+str(cams))
        rec=env.recorder_manager
        if manual:
            from simulator.devices import FrankaKeyboard
            from leisaac.devices.device_base import Device
            from unittest.mock import patch
            # Only replace the Kit window subscription with focused SDL input.
            def init_input(self,env,device_type):
                self.env,self.device_type=env,device_type
            with patch.object(Device,'__init__',init_input):
                kb=FrankaKeyboard(env,sensitivity=a.sensitivity,frame='base')
        else:
            if a.sm=='v2':
                from cup_sm_v2 import CupStackingStateMachineV2, PHASE_NAMES
                sm=CupStackingStateMachineV2()
            elif a.sm=='v4':
                from cup_sm_v4 import CupStackingStateMachineV4, PHASE_NAMES
                sm=CupStackingStateMachineV4()
            elif a.sm=='v5':
                from cup_sm_v5 import CupStackingStateMachineV5, PHASE_NAMES
                sm=CupStackingStateMachineV5()
            elif a.sm=='p5a':
                from cup_sm_p5a import CupStackingStateMachineP5A, PHASE_NAMES
                sm=CupStackingStateMachineP5A(tail_guard=a.p5a_tail_guard)
                print('P5-A config',sm.config_summary(),flush=True)
            elif a.sm=='v7':
                from cup_sm_v7 import CupStackingStateMachineV7, PHASE_NAMES
                sm=CupStackingStateMachineV7()
                sm.configure(p1_dec=a.v7_p1_dec,carry_dec=a.v7_carry_dec,lat_fb=a.v7_lat_fb,lat_kp=a.v7_lat_kp,
                             lat_limit=a.v7_lat_limit_mm/1000,lat_rate=a.v7_lat_rate_mm/1000,lat_ramp=a.v7_lat_ramp,
                             cmd_check=a.v7_cmd_check,prog_limit=a.v7_prog_limit,prog_lookahead=a.v7_prog_lookahead,prog_recover=a.v7_prog_recover,
                             along_fb=a.v7_along_fb,along_ki=a.v7_along_ki,along_rate=a.v7_along_rate_mm/1000,along_max=a.v7_along_max_mm/1000,
                             hold_retreat=a.v7_hold_retreat,along_damp=a.v7_along_damp,along_kv=a.v7_along_kv,
                             along_dlim=a.v7_along_damp_max_mm/1000,along_aw=a.v7_along_aw,
                             settle_mode=a.v7_settle,along_tail=a.v7_along_tail,carry_first_brake=a.v7_carry_first_brake_steps)
                print('V7 config',sm.config_summary(),flush=True)
            elif a.sm=='v6':
                from cup_sm_v6 import CupStackingStateMachineV6, PHASE_NAMES
                sm=CupStackingStateMachineV6()
                if a.recover_frac>0:
                    # own generator (seed + 7919): the env's random sequence stays as without excursions
                    sm.configure_recovery(a.recover_frac,seed=a.seed+7919)
                    print('RECOVERY frac',a.recover_frac,flush=True)
            elif a.sm=='v3':
                from cup_sm_v3 import CupStackingStateMachineV3, PHASE_NAMES
                sm=CupStackingStateMachineV3()
                if a.overshoot_frac>0:
                    # own generator (seed + 7919): the env's random sequence stays as without overshoot
                    sm.configure_overshoot(a.overshoot_frac,*a.overshoot_range,seed=a.seed+7919)
                    print('OVERSHOOT frac',a.overshoot_frac,'range',a.overshoot_range,'phase 5 max',sm._events_dt[5],flush=True)
            else:
                sm=g['CupStackingStateMachine']()
            sm.setup(env)
        from cup_diag import CupDiag
        import cup_export_rule as export_rule
        v7_export=not manual and a.sm=='v7'
        trace=(1,2) if (not manual and a.sm=='v4') else (2,3) if (not manual and a.sm=='v3') else ()
        diag=CupDiag(env,diag_path,trace_phases=trace,header=dict(mode=a.mode,dataset=str(root),seed=a.seed,count=count,cup_range=a.cup_range,light_range=a.light_range,save_rule='manual_N' if manual else a.save_rule,sm=None if manual else a.sm,
                                                        overshoot_frac=a.overshoot_frac,overshoot_range=list(a.overshoot_range),recover_frac=a.recover_frac,
                                                        v7=sm.config_summary() if (not manual and a.sm=='v7') else None,
                                                        **({'p5a':sm.config_summary()} if a.sm=='p5a' else {}),
                                                        export_mode=a.export_mode if v7_export else None,
                                                        export_rule=export_rule.VERSION if v7_export else None))
        print('DIAG file',diag_path,flush=True)
        signal.signal(signal.SIGINT,halt)
        phases=['移到藍杯上方','下降','夾取','提起','移到粉紅杯上方','放置','鬆開並抬起']
        if not manual and a.sm in ('v2','v3','v4','v5','v6','v7','p5a'): phases=PHASE_NAMES
        attempt=saved=0
        held=set()
        env.reset()
        if not manual: sm.reset()
        with torch.inference_mode():
            while not stop and app.is_running():
                attempt+=1
                active=not manual
                held.clear()
                if manual:
                    kb.reset()
                    kb._delta_action[6]=1
                step=0
                success=sm_ok=False
                hint='按 B 開始'
                print('READY',a.mode,attempt,flush=True)
                t_attempt=time.monotonic()
                diag.start(attempt)
                fell=discarded=False
                prev_grip=None
                while not stop and app.is_running():
                    end=False
                    tapped=set()
                    while True:
                        try: event=sock.recv(64).decode()
                        except BlockingIOError: break
                        except ConnectionResetError: event='exit'
                        if not event or event=='exit': halt(); break
                        if not manual: continue
                        if event=='pause':
                            active=False; held.clear(); tapped.clear(); hint='暫停中，按 B 繼續'
                        elif event=='+B': active=True
                        elif event=='+R': end=discarded=True; break
                        elif event=='+N' and active and step>5 and kb._delta_action[6]>0 and aligned():
                            success=True; end=True; break
                        elif event[0]=='-': held.discard(event[1:])
                        elif active and event[0]=='+':
                            key=event[1:]
                            if key in 'CM': kb._delta_action[6]=1 if key=='C' else -1
                            elif key in kb._POSE_KEY_DELTAS: held.add(key); tapped.add(key)
                    if stop or end: break
                    if not active:
                        show(f'手動  /  已存 {saved} 筆    ·    {hint}')
                        time.sleep(.03)
                        continue
                    then=time.monotonic()
                    if manual:
                        kb._delta_action[:6]=0
                        for key in held|tapped:
                            # Robot base is rotated +90 degrees about the world z axis.
                            kb._delta_action[:6]+=kb._POSE_KEY_DELTAS[{'A':'D','D':'A'}.get(key,key)]
                        action=torch.as_tensor(kb.get_device_state(),device=env.device,dtype=torch.float32).unsqueeze(0)
                        label='手動    '+('夾緊' if kb._delta_action[6]<0 else ('已對位，可按 N' if aligned() else '張開，待對位'))
                    else:
                        label='自動    '+phases[sm._event]
                        sm.pre_step(env)
                        action=sm.get_action(env)
                    env.step(action)
                    if not manual and hasattr(sm,'after_step'): sm.after_step(env)
                    step+=1
                    diag.update(step,action,None if manual else sm._event)
                    grip_now=float(action[0,7])<0
                    if a.views and prev_grip is not None and grip_now!=prev_grip:
                        grid().save(diag_path.with_name(f'{diag_path.stem}.a{attempt}.{"close" if grip_now else "open"}.png'))
                    prev_grip=grip_now
                    show(f'錄製中   /   第 {attempt} 回合    ·    {label}    ·    {step/60:.1f} 秒    ·    已存 {saved} 筆')
                    if not manual:
                        sm.advance()
                        fell=g['_any_object_fell'](env,('blue_cup','pink_cup'),0.0)
                        if sm.is_episode_done or fell:
                            sm_ok=sm.check_success(env)
                            success=sm_ok and (a.save_rule=='sm' or aligned()); break
                    time.sleep(max(0,1/60-(time.monotonic()-then)))
                eval_ok=success   # state machine + eval check, before the V7 quality checks (P2 export rule input)
                reject=None
                if not manual and a.sm=='v7':
                    # V7 quality checks before the export: overshoot, capped phases, 20 s limit
                    reject=sm.finish_checks()
                    if step>1200: reject.append(f'over 1200 steps ({step})')
                    if reject: success=False
                yaw=None
                if not manual and sm._gripper_down_yaw_offset_w is not None: yaw=float(sm._gripper_down_yaw_offset_w[0])
                status='interrupted' if stop or not app.is_running() else ('discarded' if discarded else 'done')
                record=diag.finish(step,sm_ok if not manual else success,fell,status,yaw)
                if record is not None:
                    record['saved_this'],record['save_rule'],record['sm']=bool(success),('manual_N' if manual else a.save_rule),(None if manual else a.sm)
                    if not manual and getattr(sm,'grip_dz',None) is not None: record['grip_dz']=round(sm.grip_dz,4)
                    if not manual and hasattr(sm,'contact_dz'):
                        record['contact_dz']=None if sm.contact_dz is None else round(sm.contact_dz,4)
                        record['contact_step']=sm.contact_step
                    if not manual and hasattr(sm,'set_down_step'): record['set_down_step']=sm.set_down_step
                    if not manual and hasattr(sm,'phase_steps'): record['phase_steps']=list(sm.phase_steps)
                    if not manual and hasattr(sm,'reach_steps'): record['reach_steps'],record['capped']=list(sm.reach_steps),list(sm.capped)
                    if not manual and hasattr(sm,'log'): record['sm_log']=list(sm.log)
                    if not manual and hasattr(sm,'perturb'): record['perturb']=dict(sm.perturb)
                    if not manual and hasattr(sm,'moves'): record['moves']=dict(sm.moves)
                    if a.sm=='p5a':
                        record.update(sm.diagnostics())
                        record.update(task=env.cfg.task_text(env,0),eval_rule_ok=bool(eval_ok),
                                      wall_seconds=time.monotonic()-t_attempt,
                                      save_reason=status if status!='done' else 'saved' if success else
                                      'fell' if fell else 'sm_failed' if not sm_ok else 'eval_failed')
                    if not manual and hasattr(sm,'config_summary'):
                        record[a.sm]=sm.config_summary(); record['end_reasons']=list(sm.end_reasons); record['capped_v70']=list(sm.capped_v70)
                        record['segments']=dict(sm.segments); record['jac_check']=sm.jac_check; record['sm_post_log']=list(sm.post_log); record['light']=sm.light
                        record['lateral']=sm.lateral; record['lat_log']=list(sm.lat_log)
                        record['cmd_check']=sm.cmd_check_summary; record['cmd_log']=[] if sm._strict is None else list(sm._strict.rows)
                        record['prog']=sm.prog; record['prog_log']=list(sm.prog_log); record['late']=sm.late; record['late_log']=list(sm.late_log)
                        record['along']=sm.along; record['along_log']=list(sm.along_log); record['settle_log']=list(sm.settle_log); record['guard_log']=list(sm.guard_log)
                    if reject is not None: record['reject_reasons']=list(reject)
                export=None
                if v7_export:
                    # P2: both export decisions from the same attempt; only the selected one is applied (control unchanged)
                    export=export_rule.decide(record,eval_ok,reject,step)
                    if export['strict_save']!=bool(success): raise RuntimeError(f'strict export decision {export["strict_save"]} != recorder rule {success}')
                    export['mode']=a.export_mode
                    if a.export_mode=='act': success=export['act_save']
                    export['applied_save']=bool(success)
                    if record is not None: record['eval_rule_ok']=bool(eval_ok); record['export']=export; record['saved_this']=bool(success)
                    if not manual and hasattr(sm,'overshoot_dx'):
                        record['overshoot_dx']=round(float(sm.overshoot_dx),4); record['overshoot_turn_step']=sm.overshoot_turn_step
                if stop or not app.is_running():
                    diag.write(record,saved); break
                show('寫入資料中，請稍候…' if success else '捨棄本回合，正在重置…')
                g['auto_terminate'](env,success)
                env.reset()
                g['auto_terminate'](env,False)
                saved=int(rec.exported_successful_episode_count)
                print('RESULT',attempt,success,'frames before skip',step,'saved',saved,'rule',a.save_rule if not manual else 'manual_N','sm',None if manual else a.sm,'wall',f'{time.monotonic()-t_attempt:.1f}s',
                      'overshoot',None if manual else round(float(getattr(sm,'overshoot_dx',0.0)),4),'turn',None if manual else getattr(sm,'overshoot_turn_step',None),'perturb',None if manual else getattr(sm,'perturb',None),'reject',reject,flush=True)
                if export is not None:
                    print('EXPORT',attempt,'mode',export['mode'],'strict',export['strict_save'],'act',export['act_save'],'applied',export['applied_save'],
                          'act_reasons',export['act_reasons'],'waived',[(w['phase'],w['max_hand_mm']) for w in export['waived']],'place_xy_mm',export['place_start_xy_mm'],flush=True)
                diag.write(record,saved)
                if not manual: sm.reset()
                if a.stop_on_fail and not manual and (not success or step>1200):
                    print('STOP ON FAIL attempt',attempt,'success',success,'steps',step,f'({step/60:.1f} s)','label',record.get('label') if record else None,flush=True)
                    break
                if (saved if manual else attempt)>=count: break
        print('FINISHING',root,'saved',saved,flush=True)
    finally:
        try:
            if rec is not None: rec.finalize()
            if (root/'meta/info.json').exists(): print('FINALIZED',root,flush=True)
        finally:
            if diag is not None: diag.close()
            sock.close()
            window.wait(timeout=8)
            if env is not None: env.close()
            if app is not None: app.close()
def rec_features(env):
    return env.recorder_manager._dataset_file_handler._lerobot_dataset.features

if __name__=='__main__': main()
