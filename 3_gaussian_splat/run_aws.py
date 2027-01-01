"""Train a Gaussian splat on your AWS GPU workstation (the team's gpu-compute setup), like run_pod.py.

Usage:  python run_aws.py data.tgz out_dir [steps] [--features features.json] [--fixed-colours] [--dense dmap|mapanything dense_out_dir [--guided]]
  --dense also measures a distance map per photo in the same session (run_dense.py), after the training. With --guided it
  comes first (or dense_out_dir/results.tgz is reused) and the training uses the distances (distances_for_training.py).
  Same arguments and the same results as run_pod.py (results.tgz + gpu_run.json), so the rest of
  the pipeline does not care which one ran.
Needs the `gpu` command from gpu-compute, set up once (`gpu setup`), and a login from the last 12 h:
run `gpu login` (asks for your MFA code) before starting. Nothing is stored or sent by this script
except the job files, which go over the workstation's SSH-over-Session-Manager link (`ssh gpu`).

What it does:
  1. starts the workstation (`gpu up`) unless it is already running
  2. copies data.tgz, the helper scripts and train_job.sh to ~/v2d on it and runs the job in the
     background (it survives a dropped connection), printing progress
  3. downloads results.tgz
  4. stops the workstation again (`gpu down`) if this script started it; if it was already running
     (someone is using it), it is left running. Its own idle auto-stop is a backup either way.
The job runs in RunPod's Docker image (the workstation has no CUDA compiler for gsplat). The first run
on a workstation downloads that image (~10 GB) and installs gsplat; later runs reuse both.
"""
import json, os, re, shutil, signal, subprocess, sys, time

signal.signal(signal.SIGTERM, lambda *a: sys.exit(143))  # cancel -> still stop the machine (finally block)

HERE = os.path.dirname(os.path.abspath(__file__))
WIN_SSH = r'C:\Windows\System32\OpenSSH'  # `gpu setup` writes ~/.ssh/config for Windows' own OpenSSH
SSH = os.path.join(WIN_SSH, 'ssh.exe') if os.path.exists(os.path.join(WIN_SSH, 'ssh.exe')) else 'ssh'
SCP = os.path.join(WIN_SSH, 'scp.exe') if os.path.exists(os.path.join(WIN_SSH, 'scp.exe')) else 'scp'
HOST, REMOTE = 'gpu', 'v2d'  # ssh host from `gpu setup`; job folder ~/v2d on the workstation
IMAGE = 'runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04'  # same as run_pod.py
CONTAINER = 'v2d-job'
USD_PER_HOUR = {'g6.xlarge': 0.80, 'g6.2xlarge': 0.98, 'g5.xlarge': 1.01, 'g4dn.xlarge': 0.53, 'g6e.xlarge': 1.86}


def gpu_cmd(*a, stream=False):
    exe = shutil.which('gpu')
    if not exe:
        raise SystemExit('The `gpu` command (gpu-compute) is not installed. See ONBOARDING.md in the gpu-compute repo.')
    if stream:
        return subprocess.call([exe, *a])
    r = subprocess.run([exe, *a], capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=600)
    return r.returncode, r.stdout + r.stderr


def ssh(cmd, timeout=120, tries=3):
    for k in range(tries):  # the Session Manager link sometimes needs a second try
        try:
            r = subprocess.run([SSH, '-o', 'ConnectTimeout=60', HOST, cmd], capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=timeout)
        except subprocess.TimeoutExpired:  # a busy machine (compiling) can answer slowly; same as a failed connect
            r = subprocess.CompletedProcess(cmd, 255, '', 'ssh timed out')
        if r.returncode != 255 or k == tries - 1:  # 255 = ssh itself failed to connect
            return r
        time.sleep(10)


def scp(src, dst, timeout=3600):
    for k in range(3):
        r = subprocess.run([SCP, '-q', *src, dst] if isinstance(src, list) else [SCP, '-q', src, dst], capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=timeout)
        if r.returncode == 0: return
        if k == 2: raise RuntimeError(f'copy failed: {r.stderr.strip()[-300:]}')
        time.sleep(10)


def status():
    rc, txt = gpu_cmd('status')
    if 'gpu login' in txt or 'expired' in txt.lower() or 'not logged in' in txt.lower():
        raise SystemExit('Your AWS GPU login has expired. Run `gpu login` (it asks for your MFA code), then start again.')
    if rc != 0:
        raise RuntimeError('gpu status failed: ' + txt.strip()[-300:])
    state = re.search(r'state\s*:\s*(\S+)', txt); itype = re.search(r'instance\s*:\s*(\S+)\s*\(([^,]+),', txt)
    return (state.group(1) if state else '?'), (itype.group(2) if itype else '?'), (itype.group(1) if itype else '?')


def main(data_tgz, out_dir, steps=15000, features=None, fixed=False, dense=None, guided=False):
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    state, itype, iid = status()
    started = state != 'running'
    rate = USD_PER_HOUR.get(itype, 0.0)
    print(f'AWS workstation {iid} ({itype}, ~${rate:.2f}/h) is {state}', flush=True)
    ok, gpu_name, t_run, guide_ok = False, itype, None, False
    try:
        if started:
            print('starting it (gpu up, 1-2 min)…', flush=True)
            if gpu_cmd('up', stream=True) != 0:
                raise RuntimeError('`gpu up` failed (see above). If AWS has no capacity right now, try again in a few minutes.')
        t_run = time.time()
        # keep the idle auto-stop away during setup (no GPU use yet); cleared at the end
        r = ssh(f'mkdir -p ~/{REMOTE} && cd ~/{REMOTE} && docker rm -f {CONTAINER} >/dev/null 2>&1; rm -f job.log job.exit results.tgz detect.py features.json splat_view.json dense.tgz'
                f' && sudo touch -d @{int(time.time()) + 4 * 3600} /run/gpu-keepalive && nvidia-smi --query-gpu=name --format=csv,noheader')
        if r.returncode != 0:
            raise RuntimeError(f'cannot reach the workstation over ssh: {(r.stderr or r.stdout).strip()[-300:]}')
        gpu_name = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else itype
        guide = None
        if dense and guided:
            guide = os.path.join(dense[1], 'results.tgz')
            try:
                import run_dense
                if not os.path.exists(guide): run_dense.job(dense[0], data_tgz, dense[1])
            except Exception as e:
                print(f'DENSE_FAILED ({dense[0]}): {e}\ntraining without the distances', flush=True); guide = None
            # the distance job set its own, shorter keep-alive
            ssh(f'sudo touch -d @{int(time.time()) + 4 * 3600} /run/gpu-keepalive')
        print(f'GPU: {gpu_name}. Uploading data', flush=True)
        if guide:
            scp(guide, f'{HOST}:{REMOTE}/dense.tgz'); scp(os.path.join(HERE, 'distances_for_training.py'), f'{HOST}:{REMOTE}/')
        files = [data_tgz] + [os.path.join(HERE, n) for n in ('ckpt_to_web.py', 'ckpt_to_splat.py', 'train_job.sh')]
        scp(files, f'{HOST}:{REMOTE}/')
        if features:  # the job runs the detector when detect.py is there
            for dst, src in (('splat_view.json', os.path.join(os.path.dirname(os.path.abspath(data_tgz)), 'splat_view.json')),
                             ('features.json', features), ('detect.py', os.path.join(HERE, '..', '6_features', 'detect.py'))):
                scp(src, f'{HOST}:{REMOTE}/{dst}')
        # non-interactive ssh does not activate the PyTorch environment, so put it on PATH ourselves
        # The workstation has no CUDA compiler, and its own Python is the user's. So the job runs in the
        # same Docker image as on RunPod (prebuilt gsplat, tested), as the ubuntu user, with ~/v2d as its
        # /workspace. pip --user installs and the model cache live in ~/v2d, so later runs reuse them.
        # --cpus leaves half a core free, so ssh still answers while gsplat compiles on all the others
        docker = (f'docker run --rm --name {CONTAINER} --gpus all --ipc=host --cpus=$(awk "BEGIN {{print $(nproc) - 0.5}}") --user $(id -u):$(id -g) -v $HOME/{REMOTE}:/workspace -w /workspace'
                  ' -e HOME=/workspace/.home -e PIP_USER=1 -e PYTHONUSERBASE=/workspace/.pyuser -e HF_HOME=/workspace/.hf'
                  f' -e STEPS={int(steps)} -e FIXED_COLOURS={int(fixed)} {IMAGE} bash train_job.sh')
        job = f'cd ~/{REMOTE} && mkdir -p .home && {docker} >> job.log 2>&1; echo $? > job.exit'
        r = ssh(f"nohup bash -c '{job}' > /dev/null 2>&1 < /dev/null &")
        if r.returncode != 0:
            raise RuntimeError(f'could not start the job: {r.stderr.strip()[-300:]}')
        last = ''
        while True:
            time.sleep(20)
            r = ssh(f'cd ~/{REMOTE} && tail -n 3 job.log; echo "@@EXIT $(cat job.exit 2>/dev/null)"', timeout=90)
            if r.returncode != 0:
                print('(connection hiccup, retrying)', flush=True); continue
            body, _, code = r.stdout.rpartition('@@EXIT')
            tail = body.strip()
            if tail and tail != last:
                print(tail.splitlines()[-1][-200:].encode('ascii', 'replace').decode(), flush=True); last = tail  # progress bars: plain ASCII for the Windows console
            if code.strip():
                break
        full = ssh(f'tail -n 250 ~/{REMOTE}/job.log').stdout
        if code.strip() != '0' or 'ALL_DONE' not in full:
            raise RuntimeError('GPU job failed. Last log lines:\n' + full[-3000:])
        if guide:
            guide_ok = 'GUIDE_FAILED' not in ssh(f'grep -a GUIDE_FAILED ~/{REMOTE}/job.log').stdout
            print('training used the measured distances' if guide_ok else 'the distances could not be used; trained the normal way', flush=True)
        if features:
            print('features: ' + ('found on the GPU' if 'FEATURES_FAILED' not in full and '== stage: features' in full
                                  else 'GPU detection failed, the pipeline will run it on the CPU'), flush=True)
        print('downloading results', flush=True)
        scp(f'{HOST}:{REMOTE}/results.tgz', os.path.join(out_dir, 'results.tgz'))
        ok = True
        if dense and not guided:  # (method, folder), while the machine is on; the trained model is already safe, so a failure here is only reported
            try:
                import run_dense
                run_dense.job(dense[0], data_tgz, dense[1])
            except Exception as e:
                print(f'DENSE_FAILED ({dense[0]}): {e}', flush=True)
    finally:
        if not ok and t_run:  # cancelled or failed: do not leave a job running on the GPU
            try: ssh(f'docker rm -f {CONTAINER}', timeout=60, tries=1)
            except Exception: pass
        try:
            ssh('sudo rm -f /run/gpu-keepalive', timeout=60, tries=1)
        except Exception:
            pass
        if started:
            rc, txt = gpu_cmd('down')
            print('workstation stopped' if rc == 0 else f'WARNING: could not stop the workstation; run `gpu down`. ({txt.strip()[-200:]})', flush=True)
        else:
            print('workstation was already running before, so it is left running (it stops itself when idle)', flush=True)
        mins = (time.time() - (t_run or t0)) / 60
        json.dump({'gpu': gpu_name, 'backend': 'aws', 'instance': iid, 'instance_type': itype, 'usd_per_hour': rate,
                   'minutes': round(mins, 1), 'est_cost_usd': round(rate * mins / 60, 2), 'steps': int(steps), 'fixed_colours': fixed, 'guided': guide_ok, 'ok': ok},
                  open(os.path.join(out_dir, 'gpu_run.json'), 'w'), indent=1)


if __name__ == '__main__':
    a = sys.argv[1:]; feat = None
    fixed = '--fixed-colours' in a  # one colour per splat, whatever the viewing angle
    if fixed: a.remove('--fixed-colours')
    guided = '--guided' in a
    if guided: a.remove('--guided')
    dense = None
    if '--dense' in a:
        k = a.index('--dense'); dense = a[k + 1], a[k + 2]; del a[k:k + 3]
    if '--features' in a:
        k = a.index('--features'); feat = a[k + 1]; del a[k:k + 2]
    main(a[0], a[1], int(a[2]) if len(a) > 2 else 15000, feat, fixed, dense, guided)
