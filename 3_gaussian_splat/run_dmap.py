"""Run DMap (dense matching, https://github.com/cvg/dmap) on the AWS GPU workstation: a distance map for every photo.

Usage:  python run_dmap.py data.tgz out_dir      -> out_dir/results.tgz (input of 4_surface/dmap_to_mesh.py)
Starts the workstation and stops it again, like run_aws.py. `run_aws.py --dmap out_dir` runs it straight after the
training instead, in the same session. About 11 min the first time (it installs DMap), about 5 min after that.
Non-commercial use only: see the licence note in dmap_job.sh.
"""
import json, os, sys, time
import run_aws as A

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER, CONTAINER, LIMIT_MIN = f'{A.REMOTE}/dmap_test', 'v2d-dmap', 60  # the folder keeps DMap's install between runs


def job(data_tgz, out_dir):
    """The remote part; the workstation must be running."""
    os.makedirs(out_dir, exist_ok=True); t0 = time.time(); ok = False
    try:
        r = A.ssh(f'mkdir -p ~/{FOLDER} && cd ~/{FOLDER} && rm -f job.log job.exit results.tgz; docker rm -f {CONTAINER} >/dev/null 2>&1; '
                  f'sudo touch -d @{int(time.time()) + (LIMIT_MIN + 30) * 60} /run/gpu-keepalive')
        if r.returncode != 0: raise RuntimeError(f'cannot reach the workstation over ssh: {(r.stderr or r.stdout).strip()[-300:]}')
        print('DMap: uploading data', flush=True)
        A.scp([data_tgz, os.path.join(HERE, 'dmap_job.sh')], f'{A.HOST}:{FOLDER}/')
        docker = (f'docker run --rm --name {CONTAINER} --gpus all --ipc=host --user $(id -u):$(id -g) -v $HOME/{A.REMOTE}:/workspace'
                  f' -w /workspace/dmap_test -e HOME=/workspace/dmap_test {A.IMAGE} bash dmap_job.sh')
        r = A.ssh(f"nohup bash -c 'cd ~/{FOLDER} && {docker} >> job.log 2>&1; echo $? > job.exit' > /dev/null 2>&1 < /dev/null &")
        if r.returncode != 0: raise RuntimeError(f'could not start DMap: {r.stderr.strip()[-300:]}')
        last = ''
        while True:
            time.sleep(20)
            r = A.ssh(f'cd ~/{FOLDER} && tail -n 2 job.log; echo "@@EXIT $(cat job.exit 2>/dev/null)"', timeout=90)
            if r.returncode == 0:
                body, _, code = r.stdout.rpartition('@@EXIT'); body = body.strip()
                if body and body != last: print(body.splitlines()[-1][-200:].encode('ascii', 'replace').decode(), flush=True); last = body
                if code.strip(): break
            if time.time() - t0 > LIMIT_MIN * 60: raise RuntimeError(f'DMap took longer than {LIMIT_MIN} min')
        full = A.ssh(f'tail -c 20000 ~/{FOLDER}/job.log').stdout
        if code.strip() != '0' or 'ALL_DONE' not in full: raise RuntimeError('DMap failed. Last log lines:\n' + full[-2500:])
        tmp = os.path.join(out_dir, 'results.part')
        A.scp(f'{A.HOST}:{FOLDER}/results.tgz', tmp); os.replace(tmp, os.path.join(out_dir, 'results.tgz')); ok = True
    finally:
        if not ok:
            try: A.ssh(f'docker rm -f {CONTAINER}', timeout=60, tries=1)
            except Exception: pass
    json.dump({'minutes': round((time.time() - t0) / 60, 1)}, open(os.path.join(out_dir, 'dmap_run.json'), 'w'))


def main(data_tgz, out_dir):
    state, itype, iid = A.status(); started = state != 'running'; t0 = None
    print(f'AWS workstation {iid} ({itype}) is {state}', flush=True)
    try:
        if started and A.gpu_cmd('up', stream=True) != 0:
            raise RuntimeError('`gpu up` failed (see above). If AWS has no capacity right now, try again in a few minutes.')
        t0 = time.time(); job(data_tgz, out_dir)
    finally:
        if t0:
            try: A.ssh('sudo rm -f /run/gpu-keepalive', timeout=60, tries=1)
            except Exception: pass
        if started:
            rc, txt = A.gpu_cmd('down')
            print('workstation stopped' if rc == 0 else f'WARNING: could not stop the workstation; run `gpu down`. ({txt.strip()[-200:]})', flush=True)
        if t0: print(f'about ${(time.time() - t0) / 3600 * A.USD_PER_HOUR.get(itype, 0):.2f}', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
