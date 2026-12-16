"""Shared cabinet preview, physical smoke, policy play and deterministic grid evaluation."""
import argparse
import _bootstrap

def run(mode):
    from isaaclab.app import AppLauncher
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',default='TacEx-Paper-Cabinet-VTPConcat-Full-Cuboid-v1')
    p.add_argument('--num_envs',type=int,default=1)
    p.add_argument('--steps',type=int,default=310 if mode=='smoke' else 0)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--rounds',type=int,default=1)
    p.add_argument('--checkpoint')
    p.add_argument('--scripted',action='store_true',help='Privileged diagnostic motion, never a learned policy')
    p.add_argument('--gui',action='store_true')
    p.add_argument('--output',help='New evaluation directory (default: timestamped log directory)')
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    if args.num_envs<1 or args.steps<0 or args.rounds<1:
        p.error('Invalid envs/steps/rounds')
    if mode in ('play','evaluate') and not args.checkpoint:
        p.error('--checkpoint is required')
    if mode=='preview' and not args.headless:
        args.gui=True
    _bootstrap.configure_launcher(args)
    app=AppLauncher(args).app
    try:
        main(mode,args,app)
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close()

def main(mode,args,app):
    import csv
    import math
    import torch
    import gymnasium as gym
    from pathlib import Path
    import tacex_tasks
    from isaaclab_rl.skrl import SkrlVecEnvWrapper
    from skrl.utils.spaces.torch import flatten_tensorized_space, tensorize_space
    from tacex_tasks.paper_cabinet_grasping.runtime import (
        fresh_cfg,restored_cfg,seed_everything,build_agent,assert_scene,warmup,new_output)
    from tacex_tasks.paper_cabinet_grasping.artifacts import write_json,file_hash,code_identity
    from tacex_tasks.paper_cabinet_grasping.protocol import INITIAL_TCP,schedule
    import isaaclab.utils.math as math_utils
    seed_everything(args.seed)
    manifest=configuration=None
    if args.checkpoint:
        cfg,configuration,manifest=restored_cfg(args.task,args.checkpoint,evaluation=True,
            num_envs=args.num_envs,device=args.device,rounds=args.rounds,eval_seed=args.seed)
        cfg.evaluation=mode=='evaluate'
    else:
        cfg=fresh_cfg(args.task,seed=args.seed,num_envs=args.num_envs,device=args.device)
    cfg.seed=args.seed
    cfg.collect_episodes=True
    raw=gym.make(args.task,cfg=cfg)
    try:
        base=raw.unwrapped
        wrapped=SkrlVecEnvWrapper(raw,ml_framework='torch')
        agent=None
        if manifest:
            assert_scene(base,manifest)
            agent=build_agent(wrapped,configuration,training=False,manifest=manifest)
            agent.init(trainer_cfg={'timesteps':args.steps or 1})
            agent.load(args.checkpoint)
            agent.set_running_mode('eval');agent.set_mode('eval')
        wrapped.reset()
        obs=warmup(raw)['policy']
        states=flatten_tensorized_space(tensorize_space(wrapped.observation_space,obs,device=base.device))
        if mode=='smoke':
            pos,quat=base._compute_frame_pose()
            error=(pos-pos.new_tensor(INITIAL_TCP)).norm(dim=-1)
            target=quat.new_tensor([0.,math.sqrt(.5),0.,math.sqrt(.5)])
            angle=2*torch.acos((quat*target).sum(-1).abs().clamp(0,1))
            assert error.max()<=.005, f'USD initial TCP error {error.tolist()}'
            assert angle.max()<=math.radians(3),f'USD initial orientation error {angle.tolist()}'
            assert states.shape==(args.num_envs,1328) and torch.isfinite(states).all()
            # Check partial reset without changing another lane's joint/hold state.
            if args.num_envs>1:
                before=base._robot.data.joint_pos[1:].clone()
                base._reset_idx(torch.tensor([0],device=base.device))
                assert torch.equal(before,base._robot.data.joint_pos[1:])
            print('Initial USD pose/dimensions/local reset passed; testing physical frames.',flush=True)
        camera_window = provider = None
        if mode=='preview' and not args.headless:
            import omni.ui as ui
            provider=ui.ByteImageProvider()
            camera_window=ui.Window('Cabinet policy camera — actual 224x224 RGB',width=360,height=390)
            with camera_window.frame:
                ui.ImageWithProvider(provider)
        stage=torch.zeros(args.num_envs,dtype=torch.long,device=base.device)
        ticks=torch.zeros_like(stage)
        rows=[]; expected=schedule(args.rounds,args.seed) if mode=='evaluate' else []
        step=0
        success_count=0
        smoke_timeout=False
        output=None
        if mode=='evaluate':
            output=Path(args.output) if args.output else new_output('evaluation',args.task)
            if args.output: output.mkdir(parents=True,exist_ok=False)
        while app.is_running() and (not args.steps or step<args.steps):
            with torch.inference_mode():
                if agent:
                    _,_,extra=agent.act(states,timestep=step,timesteps=args.steps or 1)
                    actions=extra['mean_actions']
                else:
                    actions=torch.zeros((args.num_envs,5),device=base.device)
                    if args.scripted:
                        # Truth-assisted staged reach/close/lift/extract/hold diagnostic.
                        obj=base._can.data.root_pos_w-base.scene.env_origins
                        tcp=base._tcp_world()-base.scene.env_origins
                        goal=obj.clone()
                        goal[:,2]=cfg.can.init_state.pos[2]
                        goal[stage==0,0]=.44
                        lifting=stage>=3
                        goal[lifting,2]=cfg.can.init_state.pos[2]+.05
                        goal[stage>=4,0]=.40
                        goal[stage>=4,1]=0
                        actions[:,:3]=((goal-tcp)/cfg.translation_step).clamp(-1,1)
                        actions[:,4]=torch.where(stage>=2,-1.,1.)
                        actions[stage==2,:3]=0
                        near=(goal-tcp).norm(dim=-1)<.008
                        advance=((stage<2)&near)|((stage==2)&(ticks>=30))|((stage==3)&near)|((stage==4)&near)
                        stage[advance]+=1; ticks[advance]=0; ticks+=1
                states,_,terminated,truncated,_=wrapped.step(actions)
            if not torch.isfinite(states).all() or states.shape[-1]!=1328:
                raise RuntimeError('Invalid cabinet observation')
            if provider is not None and step%5==0:
                image=base.third_person_camera.data.output['rgb'][0].detach().cpu()
                if image.dtype != torch.uint8:
                    image=(image.clamp(0,1)*255).to(torch.uint8)
                rgba=torch.cat((image[:,:,:3],torch.full_like(image[:,:,:1],255)),-1).contiguous()
                provider.set_bytes_data(rgba.flatten().tolist(),[224,224])
            completed=base.pop_completed()
            rows.extend(completed)
            success_count+=sum(r['success'] for r in completed)
            smoke_timeout |= any(r['termination_reason']=='timeout' for r in completed)
            if mode=='preview' and completed:
                print('Diagnostic episodes:',completed,flush=True)
            done=(terminated|truncated).flatten()
            stage[done]=0;ticks[done]=0
            step+=1
            if mode=='smoke':
                pos,quat=base._compute_frame_pose()
                direction=math_utils.quat_apply(
                    quat,quat.new_tensor([0.,0.,1.]).expand(base.num_envs,-1))
                assert direction[:,2].abs().max()<math.sin(math.radians(3)),'Horizontal tracking drift'
                for sensor in base._panel_contacts:
                    assert sensor.data.force_matrix_w is not None
                    assert sensor.data.force_matrix_w.norm(dim=-1).max()<1.,'Initial/idle cabinet contact'
            if mode=='evaluate' and len(rows)==len(expected):
                break
        if mode=='smoke':
            assert args.steps>=300 and smoke_timeout,'Run at least 300 steps to exercise timeout'
            print('smoke passed: USD pose, horizontal tracking, contact matrices, finite dimensions, timeout; grasp success requires scripted preview')
        if mode=='preview' and args.scripted:
            print(f'Truth-assisted diagnostic successes: {success_count}; success requires actual target contacts.')
        if mode=='evaluate':
            from tacex_tasks.paper_grasping.evaluation import validate_trials
            complete=len(rows)==len(expected)
            if complete: validate_trials(rows,expected)
            if rows:
                with (output/'trials.csv').open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            write_json(output/'summary.json',{'complete':complete,'trials':len(rows),'expected':len(expected),
                'successes':success_count,'success_rate':success_count/len(rows) if rows else None,
                'checkpoint':str(Path(args.checkpoint).resolve()),'checkpoint_sha256':file_hash(args.checkpoint),
                'scene_hash':base.scene_hash,'seed':args.seed,'rounds':args.rounds,'num_envs':args.num_envs,
                'code':code_identity()})
            print(f'Evaluation {len(rows)}/{len(expected)}, complete={complete}, output={output}')
            if not complete: raise RuntimeError('Evaluation interrupted/incomplete')
    finally:
        raw.close()
