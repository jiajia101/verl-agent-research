"""ALFWorld smoke test for langfengQ/verl-agent. Run from repo root.
python ~/gigpo_first_run.py --env-only
python ~/gigpo_first_run.py --model /path/to/Qwen2.5-1.5B-Instruct
python ~/gigpo_first_run.py --train --model /path/to/Qwen2.5-1.5B-Instruct
No edits to the training code or existing experiment files.
"""
import argparse, json, os, random, subprocess, sys, tempfile
from pathlib import Path
from collections import Counter, defaultdict
from importlib.metadata import version, PackageNotFoundError

def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    m = p.add_mutually_exclusive_group()
    m.add_argument('--env-only',action='store_true',help='one legal-command probe, no model')
    m.add_argument('--train',action='store_true',help='one official trainer iteration, uses vLLM')
    p.add_argument('--model',default=os.getenv('MODEL_PATH','Qwen/Qwen2.5-1.5B-Instruct'))
    p.add_argument('--group',type=int,default=4)
    p.add_argument('--steps',type=int,default=8)
    p.add_argument('--tokens',type=int,default=256)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--out',type=Path,default=Path.home()/'gigpo_runs')
    a=p.parse_args()
    if min(a.group,a.steps,a.tokens)<1: p.error('group, steps, tokens must be positive')
    if a.group<2 and not a.env_only: p.error('GiGPO needs comparison samples. Use --group 2 or more.')
    if Path(a.model).expanduser().is_dir(): a.model=str(Path(a.model).expanduser().resolve())
    return a

def serial(x):
    if hasattr(x,'tolist'): return x.tolist()
    return str(x)

def write(name,obj,append=False):
    with (out/name).open('a' if append else 'w',encoding='utf8') as f:
        f.write(json.dumps(obj,ensure_ascii=False,default=serial,allow_nan=False)+'\n')

def run_logged(cmd, env=None):
    with (out/'train.log').open('a',encoding='utf8') as f:
        p=subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                           text=True,encoding='utf8',errors='replace')
        try:
            for line in p.stdout:
                print(line,end='',flush=True)
                f.write(line)
                f.flush()
            if p.wait(): raise SystemExit('训练或数据准备未完成，请看 '+str(out/'train.log'))
        except KeyboardInterrupt:
            p.terminate()
            raise

def train(a):
    # Only the prepare subprocess uses a fresh HOME to protect ~/data/verl-agent.
    home=out/'prep'
    home.mkdir()
    env=dict(os.environ,HOME=str(home))
    run_logged([sys.executable,'-u','-m','examples.data_preprocess.prepare','--mode','text',
                '--train_data_size','1','--val_data_size','1'],env)
    d=home/'data/verl-agent/text'
    if not all((d/n).is_file() for n in ['train.parquet','test.parquet']):
        raise SystemExit('请核对本地 prepare.py 的输出路径。未找到 '+str(d))
    flags=[
      'algorithm.adv_estimator=gigpo','algorithm.gamma=0.95','algorithm.gigpo.mode=mean_std_norm',
      'algorithm.gigpo.step_advantage_w=1.0','algorithm.filter_groups.enable=False',
      'data.train_files='+str(d/'train.parquet'),'data.val_files='+str(d/'test.parquet'),
      'data.train_batch_size=1','data.val_batch_size=1','data.max_prompt_length=2048',
      'data.max_response_length='+str(a.tokens),'data.return_raw_chat=True','data.truncation=error',
      'actor_rollout_ref.model.path='+a.model,'actor_rollout_ref.model.enable_gradient_checkpointing=True',
      'actor_rollout_ref.model.use_remove_padding=False','actor_rollout_ref.actor.optim.lr=1e-6',
      'actor_rollout_ref.actor.ppo_mini_batch_size=1','actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1',
      'actor_rollout_ref.actor.use_kl_loss=True','actor_rollout_ref.actor.kl_loss_coef=0.01',
      'actor_rollout_ref.actor.kl_loss_type=low_var_kl','actor_rollout_ref.actor.use_invalid_action_penalty=True',
      'actor_rollout_ref.actor.invalid_action_penalty_coef=0.1','actor_rollout_ref.ref.fsdp_config.param_offload=True',
      'actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1',
      'actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1',
      'actor_rollout_ref.rollout.name=vllm','actor_rollout_ref.rollout.tensor_model_parallel_size=1',
      'actor_rollout_ref.rollout.gpu_memory_utilization=0.4','actor_rollout_ref.rollout.enforce_eager=True',
      'actor_rollout_ref.rollout.free_cache_engine=True','actor_rollout_ref.rollout.max_num_seqs='+str(a.group),
      'env.env_name=alfworld/AlfredTWEnv','env.history_length=2','env.seed='+str(a.seed),
      'env.max_steps='+str(a.steps),'env.rollout.n='+str(a.group),'trainer.n_gpus_per_node=1',
      'trainer.nnodes=1','trainer.total_training_steps=1','trainer.total_epochs=1',
      'trainer.val_before_train=False','trainer.test_freq=-1','trainer.save_freq=-1',
      'trainer.critic_warmup=0','trainer.resume_mode=disable','trainer.logger=[console]',
      'trainer.default_local_dir='+str(out/'checkpoints'),'trainer.rollout_data_dir='+str(out/'native_rollouts'),
      'hydra.run.dir='+str(out/'hydra')]
    cmd=[sys.executable,'-u','-m','verl.trainer.main_ppo',*flags]
    write('command.json',cmd)
    run_logged(cmd)
    print('训练进程正常退出。检查 train.log 的 actor、reward、grad_norm 和 step 指标。')

def stats(rows):
    sets=defaultdict(list)
    for r in rows: sets[r['anchor_group']].append(r)
    groups=[]
    for k,rs in sets.items():
        groups.append(dict(group=k,anchor=rs[0]['anchor'],visits=len(rs),
          trajectories=len({r['traj_uid'] for r in rs}),actions=dict(Counter(str(r['action']) for r in rs)),
          returns=[r['G'] for r in rs],steps=[[r['slot'],r['step']] for r in rs]))
    last={r['traj_uid']:r for r in rows}
    return dict(valid_steps=len(rows),trajectories=len(last),anchor_groups=len(groups),
      singletons=sum(g['visits']==1 for g in groups),cross_trajectory_groups=sum(g['trajectories']>1 for g in groups),
      different_return_groups=sum(len(set(g['returns']))>1 for g in groups),
      invalid_actions=sum(not r['valid'] for r in rows),won=sum(r['won'] for r in last.values()),
      stopped_at_limit=sum(not r['done'] for r in last.values()),
      nonzero_step_adv=sum(abs(r['A_step'])>1e-6 for r in rows)),groups

def diagnostic(batch, records):
    # Evaluate env-only return signals. Deliberately omit trainer-side penalties and KL.
    import numpy as np
    import torch
    from gigpo import core_gigpo as core
    nt=batch.non_tensor_batch
    idx,tr,an=nt['uid'],nt['traj_uid'],nt['anchor_obs']
    G=core.compute_step_discounted_returns(batch,0.95).cpu()
    R=torch.tensor(np.asarray(nt['episode_rewards'],dtype='float32').reshape(-1,1))
    mask=torch.ones_like(R)
    group=core.build_step_group(an,idx,enable_similarity=False)
    ep=core.episode_norm_reward(R.clone(),mask,idx,tr,remove_std=False)
    st=core.step_norm_reward(G.clone(),mask,group,remove_std=False)
    joint,_=core.compute_gigpo_outcome_advantage(R.clone(),G.clone(),mask,an,idx,tr,
                                                 step_advantage_w=1.0,mode='mean_std_norm')
    if not torch.isfinite(joint).all(): raise RuntimeError('non-finite advantages')
    if not torch.allclose(ep+st,joint): raise RuntimeError('joint advantage mismatch')
    rows=[r for slot in records for r in slot]
    if len(rows)!=len(idx): raise RuntimeError('step count mismatch, check steps.jsonl')
    for i,r in enumerate(rows):
        if str(an[i])!=r['anchor'] or ('index' in nt and int(nt['index'][i])!=r['slot']):
            raise RuntimeError('row order differs from expected collector output')
        r.update(uid=str(idx[i]),traj_uid=str(tr[i]),anchor_group=str(group[i]),G=float(G[i]),
                 episode_reward=float(R[i,0]),A_episode=float(ep[i,0]),A_step=float(st[i,0]),
                 A_total=float(joint[i,0]))
        write('credits.jsonl',r,True)
    summary,groups=stats(rows)
    write('groups.json',groups)
    write('summary.json',summary)
    print('环境奖励诊断，不含训练器的额外惩罚:',summary)
    if not summary['nonzero_step_adv']:
        print('步骤优势全零。检查奖励是否全零、组内 G 是否相同、单例组数量。')

def sample(a):
    import numpy as np
    import torch, ray
    from omegaconf import OmegaConf
    from agent_system.environments.env_manager import AlfWorldEnvironmentManager
    from agent_system.environments.env_package.alfworld import build_alfworld_envs,alfworld_projection
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    cfg=OmegaConf.load('verl/trainer/config/ppo_trainer.yaml')
    cfg.env.history_length=2
    cfg.env.rollout.n=a.group
    cfg.env.max_steps=a.steps
    cfg.data.train_batch_size=1
    cfg.data.max_prompt_length=2048
    cfg.data.max_response_length=a.tokens
    cfg.data.return_raw_chat=True
    cfg.data.truncation='error'
    cfg.algorithm.filter_groups.enable=False
    path=Path('agent_system/environments/env_package/alfworld/configs/config_tw.yaml').resolve()
    print('初始化 ALFWorld 和本地 Ray ...',flush=True)
    ray.init(address='local',include_dashboard=False)
    base=None
    try:
        base=build_alfworld_envs(str(path),a.seed,1,a.group,
             resources_per_worker={'num_cpus':0.1,'num_gpus':0},is_train=True,
             env_kwargs={'eval_dataset':cfg.env.alfworld.eval_dataset})
        env=AlfWorldEnvironmentManager(base,alfworld_projection,cfg)
        obs,infos=env.reset(kwargs=None)
        write('reset.json',dict(obs=obs,commands=base.get_admissible_commands,
              gamefiles=[i.get('extra.gamefile') for i in infos]))
        if len(set(obs['anchor']))!=1: print('警告：组内初始观测不一致，请检查 reset.json 和种子，勿直接比较优势。')
        print('reset OK. 初始观测种类:',len(set(obs['anchor'])), '轨迹数:',len(obs['anchor']),flush=True)
        print(obs['text'][0],flush=True)
        if a.env_only:
            actions=[next((c for c in cs if c.startswith('go to ')),cs[0]) for cs in base.get_admissible_commands]
            nxt,rewards,dones,info=env.step(['<think>Probe</think><action>'+x+'</action>' for x in actions])
            write('probe.json',dict(requested=actions,executed=[env.memory[i][-1]['action'] for i in range(a.group)],
                 next_obs=nxt,rewards=rewards,dones=dones,valid=[i.get('is_action_valid') for i in info]))
            print('env.step OK，未加载模型。下一步 prompt:',nxt['text'][0])
            return
        if not torch.cuda.is_available(): raise RuntimeError('没有可用 CUDA，请检查 CUDA_VISIBLE_DEVICES 和 PyTorch')
        from transformers import AutoModelForCausalLM,AutoTokenizer
        from verl import DataProto
        from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
        print('加载模型',a.model,'GPU:',torch.cuda.get_device_name(0),flush=True)
        tok=AutoTokenizer.from_pretrained(a.model,padding_side='left')
        if tok.pad_token_id is None: tok.pad_token=tok.eos_token
        model=AutoModelForCausalLM.from_pretrained(a.model,torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
                                                   attn_implementation='sdpa').to('cuda').eval()
        class HF:
            world_size=1
            @torch.inference_mode()
            def generate_sequences(self,data):
                ids=data.batch['input_ids']
                att=data.batch['attention_mask']
                start=ids.shape[1]-int(att.sum(1).max())
                x=ids[:,start:].cuda()
                y=model.generate(input_ids=x,attention_mask=att[:,start:].cuda(),do_sample=True,
                       temperature=1.0,top_p=1.0,top_k=0,max_new_tokens=a.tokens,pad_token_id=tok.pad_token_id)
                resp=y[:,x.shape[1]:].cpu()
                resp=torch.nn.functional.pad(resp,(0,a.tokens-resp.shape[1]),value=tok.pad_token_id)
                return DataProto.from_single_dict(data={'input_ids':torch.cat([ids,resp],1),'responses':resp})
        records=[[] for _ in range(a.group)]
        class TraceEnv:
            def __init__(self):
                self.current=obs
                self.active=[True]*a.group
                self.success_evaluator=env.success_evaluator
            def reset(self,kwargs=None): return obs,infos
            def step(self,responses):
                allowed=[list(v) for v in base.get_admissible_commands]
                nxt,r,d,info=env.step(responses)
                for i in range(a.group):
                    if not self.active[i]: continue
                    done=bool(np.asarray(d[i]).item())
                    hist=env.memory[i]
                    row=dict(slot=i,step=len(hist),task=env.tasks[i],anchor=str(self.current['anchor'][i]),
                        prompt=self.current['text'][i],history=hist[:-1],history_in_prompt=hist[:-1][-2:],
                        allowed=allowed[i],response=responses[i],action=hist[-1]['action'],
                        valid=bool(info[i]['is_action_valid']),reward=float(np.asarray(r[i]).item()),
                        next_anchor=nxt['anchor'][i],done=done,won=bool(info[i].get('won',False)))
                    records[i].append(row)
                    write('steps.jsonl',row,True)
                    print('轨迹',i,'步',len(hist),repr(row['action']),'valid',row['valid'],'r',row['reward'],'done',done,flush=True)
                    self.active[i]=not done
                self.current=nxt
                return nxt,r,d,info
        raw=np.empty(1,dtype=object)
        raw[0]=[dict(role='user',content='')]
        init=DataProto.from_single_dict(data=dict(input_ids=torch.zeros((1,1),dtype=torch.long),
                     raw_prompt=raw,data_source=np.array(['alfworld'],dtype=object)))
        collector=TrajectoryCollector(cfg,tok)
        batch=collector.multi_turn_loop(init,HF(),TraceEnv(),is_train=True)
        diagnostic(batch,records)
    finally:
        if base is not None: base.close()
        ray.shutdown()

if __name__=='__main__':
    a=parse()
    if not Path('gigpo/core_gigpo.py').is_file(): sys.exit('请先 cd ~/verl-agent，再从仓库根目录运行脚本。')
    sys.path.insert(0,str(Path.cwd()))
    os.environ['PYTHONPATH']=str(Path.cwd())+os.pathsep+os.getenv('PYTHONPATH','')
    os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
    a.out.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix=('train-' if a.train else 'env-' if a.env_only else 'trace-'),dir=a.out.resolve()))
    print('本次输出:',out,flush=True)
    deps={}
    for key in ['torch','ray','transformers','vllm','omegaconf','textworld','alfworld','tensordict']:
        try: deps[key]=version(key)
        except PackageNotFoundError: deps[key]='not installed as distribution'
    sha=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True).stdout.strip()
    write('config.json',dict(args=vars(a),git=sha,python=sys.executable,packages=deps,gpu=os.getenv('CUDA_VISIBLE_DEVICES')))
    print('Git:',sha[:10],deps,flush=True)
    try:
        if a.train: train(a)
        else: sample(a)
    except Exception:
        import traceback
        (out/'error.log').write_text(traceback.format_exc(),encoding='utf8')
        raise
    print('完成，输出目录:',out)
