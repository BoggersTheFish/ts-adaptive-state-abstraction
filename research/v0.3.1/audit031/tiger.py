"""Full-action PPO validation on the unmodified pinned POBAX Tiger model.

The only task override is a declared64-step time limit. The counter sees public
observations, never latent state. No complementary-action score is used here.
"""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/tsasa-matplotlib')
os.environ.setdefault('XDG_CACHE_HOME','/tmp/tsasa-cache')
from functools import partial
from time import perf_counter
import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from gymnax.environments import spaces
from tsasa.ppo_runner import PPOBudget,_args,_hparams

METHODS=('memoryless','counter','gru','oracle')


def update_counter(previous, observation, done):
    obs=jnp.asarray(observation)
    return jnp.where(done,0,jnp.clip(previous+obs[1]-obs[2],-4,4)).astype(jnp.int32)


@struct.dataclass
class CounterState:
    raw:object
    counter:jax.Array


class TigerObservation:
    def __init__(self,raw,method):self._env=raw;self.method=method
    def __getattr__(self,name):return getattr(self._env,name)
    def observation_space(self,params):return spaces.Box(-1,1,(8,),dtype=jnp.float32)
    def output(self,obs,counter):
        padded=jnp.pad(obs.astype(jnp.float32),(0,8-obs.shape[0]))
        return padded.at[7].set(counter/4.) if self.method=='counter' else padded
    @partial(jax.jit,static_argnums=(0,-1))
    def reset(self,key,params):
        obs,state=self._env.reset(key,params)
        return self.output(obs,0),CounterState(state,jnp.array(0,jnp.int32))
    @partial(jax.jit,static_argnums=(0,-1))
    def step(self,key,state,action,params):
        obs,raw,reward,done,info=self._env.step(key,state.raw,action,params)
        count=update_counter(state.counter,obs,done) if self.method=='counter' else jnp.array(0,jnp.int32)
        return self.output(obs,count),CounterState(raw,count),reward,done,info


def build_env(method):
    from pobax.envs.classic import load_spec
    from pobax.envs.classic.pomdp import POMDP
    if method not in METHODS:raise ValueError('unknown policy method')
    class ExecutablePOMDP(POMDP):
        def step_env(self,key,state,action,params):
            # Native function; remove only the upstream static-action JIT annotation.
            return POMDP.step_env.__wrapped__(self,key,state,action,params)
    spec=load_spec('tiger-alt-start')
    raw=ExecutablePOMDP(spec['T'],spec['R'],spec['p0'],spec['gamma'],spec['phi'],fully_observable=method=='oracle')
    params=raw.default_params.replace(max_steps_in_episode=64)
    return TigerObservation(raw,method),params


def scale_training_reward(reward,scale):
    return reward*scale


class RewardScale:
    def __init__(self,env,scale):self._env=env;self.scale=scale
    def __getattr__(self,name):return getattr(self._env,name)
    def reset(self,key,params):return self._env.reset(key,params)
    def step(self,key,state,action,params):
        obs,state,reward,done,info=self._env.step(key,state,action,params)
        return obs,state,scale_training_reward(reward,self.scale),done,info


def wrapped_env(method,reward_scale=1.,**kwargs):
    from pobax.envs.wrappers.gymnax import ActionConcatWrapper,TimeLimitWrapper,LogWrapper,VecEnv
    from pobax.envs.wrappers.observation import NamedObservationWrapper
    env,params=build_env(method)
    if reward_scale!=1.:env=RewardScale(env,reward_scale)
    env=ActionConcatWrapper(env)
    env=TimeLimitWrapper(env)
    env=LogWrapper(env,gamma=.95)
    env=NamedObservationWrapper(env)
    return VecEnv(env),params


def policy_evaluation(train_state,network,method,*,seed,episodes):
    from pobax.algos.ppo import PPO
    from pobax.models import ScannedRNN
    env,params=wrapped_env(method)
    key=jax.random.PRNGKey(seed)
    key,reset_key=jax.random.split(key)
    obs,state=env.reset(jax.random.split(reset_key,episodes),params)
    hidden=ScannedRNN.initialize_carry(episodes,32)
    agent=PPO(network)
    def step(carry,_):
        key,state,obs,hidden,done,total,active=carry
        key,action_key,step_key=jax.random.split(key,3)
        _,action,_,hidden=agent.act(action_key,train_state,hidden,obs,done)
        obs,state,reward,done,_=env.step(jax.random.split(step_key,episodes),state,action,params)
        total=total+jnp.where(active,reward,0.)
        active=active & ~done
        return (key,state,obs,hidden,done,total,active),None
    carry=(key,state,obs,hidden,jnp.zeros(episodes,bool),jnp.zeros(episodes),jnp.ones(episodes,bool))
    final,_=jax.jit(lambda c:jax.lax.scan(step,c,None,64))(carry)
    if bool(np.asarray(final[-1]).any()):raise RuntimeError('evaluation episode did not terminate within64')
    return np.asarray(final[-2],float)


def train(method,*,seed,steps,evaluation_episodes=2048):
    from pobax.algos import ppo
    from pobax.models import get_network_fn
    budget=PPOBudget(total_steps=steps,num_envs=16,num_steps=64,hidden_size=32,learning_rate=2.5e-4,gae_lambda=.95,entropy_coefficient=.01,gamma=.95)
    args=_args('tiger-alt-start',budget,recurrent=method=='gru')
    original=ppo.get_env
    ppo.get_env=lambda *a,**kw:wrapped_env(method,reward_scale=.01,**kw)
    started=perf_counter()
    try:
        function=ppo.make_train(args,jax.random.PRNGKey(seed^0x54494745))
        output=jax.jit(function)(_hparams(budget),jax.random.PRNGKey(seed))
        jax.block_until_ready(output['runner_state'][0].params)
    finally:ppo.get_env=original
    env,params=wrapped_env(method)
    network_fn,actions,is_image,is_discrete=get_network_fn(env,params)
    network=network_fn(args.env,actions,double_critic=False,hidden_size=32,memoryless=method!='gru',is_discrete=is_discrete,is_image=is_image)
    train_state=output['runner_state'][0]
    returns=policy_evaluation(train_state,network,method,seed=seed^0x4556414C,episodes=evaluation_episodes)
    return {'method':method,'seed':seed,'nominal_steps':steps,'actual_steps':steps//1024*1024,
            'evaluation_seed':seed^0x4556414C,'evaluation_episodes':evaluation_episodes,
            'returns':returns.tolist(),'mean_return':float(returns.mean()),
            'seed_episode_se':float(returns.std(ddof=1)/np.sqrt(len(returns))),
            'parameter_count':sum(int(np.asarray(p).size) for p in jax.tree.leaves(train_state.params)),
            'wall_seconds':perf_counter()-started,'training_reward_scale':.01,'budget':budget.as_dict()}


def reference(method,*,seed,episodes=2048):
    """Known-model diagnostics, not equal-budget learned competitors."""
    if method not in ('reactive','bayes','oracle'):raise ValueError('unknown reference')
    env,params=wrapped_env('oracle' if method=='oracle' else 'counter')
    key=jax.random.PRNGKey(seed)
    key,reset=jax.random.split(key)
    obs,state=env.reset(jax.random.split(reset,episodes),params)
    def step(carry,_):
        key,state,obs,total,active=carry
        values=obs.obs
        if method=='oracle':
            latent=jnp.argmax(values[:,:5],axis=1)
            action=jnp.where((latent==0)|(latent==2),2,1)
        elif method=='reactive':action=jnp.where(values[:,0]>.5,0,jnp.where(values[:,1]>.5,2,1))
        else:action=jnp.where(jnp.abs(values[:,7])>=.75,jnp.where(values[:,7]>0,2,1),0)
        key,sub=jax.random.split(key)
        obs,state,reward,done,_=env.step(jax.random.split(sub,episodes),state,action,params)
        return (key,state,obs,total+jnp.where(active,reward,0.),active&~done),None
    final,_=jax.jit(lambda c:jax.lax.scan(step,c,None,64))((key,state,obs,jnp.zeros(episodes),jnp.ones(episodes,bool)))
    if bool(np.asarray(final[-1]).any()):raise RuntimeError('reference did not terminate')
    returns=np.asarray(final[-2],float)
    return {'reference':method,'seed':seed,'episodes':episodes,'returns':returns.tolist(),'mean_return':float(returns.mean()),'known_model':True}
