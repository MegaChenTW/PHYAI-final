"""Record only simulator cameras, without reading the desktop or changing policy inputs."""
import runpy
import sys
from pathlib import Path
import gymnasium as gym

shots = Path(sys.argv[sys.argv.index('--diag-out') + 1]).parent / 'shots'
make_env = gym.make

def with_frames(*args, **kwargs):
    wrapped = make_env(*args, **kwargs)
    env = wrapped.unwrapped
    reset, step = env.reset, env.step
    episode, tick = -1, 0

    def reset_frames(*a, **k):
        nonlocal episode, tick
        result = reset(*a, **k)
        episode += 1
        tick = 0
        return result

    def step_frames(action):
        nonlocal tick
        result = step(action)
        tick += 1
        if tick % 100 == 1 and not (bool(result[2][0]) or bool(result[3][0])):
            try:
                from PIL import Image
                import numpy as np
                obs = result[0]['policy']
                frames = [obs[key][0].detach().cpu().numpy() for key in ('front','wrist')]
                image = Image.fromarray(np.concatenate(frames, axis=1).astype('uint8'))
                image.save(shots / f'ep{episode:02d}_{tick:04d}.jpg', quality=90)
            except Exception as exc:
                if tick == 1:
                    print('[frames] capture failed', repr(exc), flush=True)
        return result

    env.reset, env.step = reset_frames, step_frames
    return wrapped

gym.make = with_frames
runpy.run_path(str(Path(__file__).with_name('rollout-diag.py')), run_name='__main__')
