"""Private, checksum-verified bootstrap artifacts within Nebius's 32 KiB cloud-init user data."""

import base64
import hashlib
import json
import logging

from flash.artifacts.config import open_container
from flash.artifacts.manifest import repo_prefix
from flash.artifacts.storage import BlobArtifacts
from flash.providers.artifacts.channel import artifact_call


def _publish(payload, data, suffix, *, deadline_at):
    token = payload.get("env", {}).get("FLASH_ARTIFACT_BLOB_SAS_URL")
    if not token:
        raise ValueError("Nebius worker requires private Azure artifact credentials")
    digest = hashlib.sha256(data).hexdigest()
    blob = f"{repo_prefix(payload['hf_repo'])}/capsules/{digest}.{suffix}"

    def publish():
        with open_container() as container:
            if container.get_container_properties().public_access:
                raise ValueError("Nebius capsule container must be private")
        with open_container(token) as container:
            BlobArtifacts(container).immutable(blob, data)

    artifact_call(
        publish,
        "publish Nebius bootstrap",
        deadline_at=deadline_at,
        logger=logging.getLogger(__name__),
    )
    return {"blob": blob, "sha256": digest}


def publish_capsule(payload, capsule, *, deadline_at):
    return _publish(payload, capsule, "pyz", deadline_at=deadline_at)


def boot_progress_blob(hf_repo, phase, run_id, attempt):
    """Where the host launcher reports its pre-worker progress (image pull) for one attempt."""
    return f"{repo_prefix(hf_repo)}/{phase}/{run_id}/nebius_boot_{attempt}.json"


def weight_cache_source():
    """The stdlib-only host module the launcher runs to stage base weights (``weight_cache_host``)."""
    import inspect

    from flash.engine.support.model_snapshot import snapshot_has_weights
    from flash.providers.nebius import weight_cache_host

    lines = inspect.getsource(weight_cache_host).splitlines()
    host = "\n".join(line for line in lines if not line.endswith("# flash-only"))
    return inspect.getsource(snapshot_has_weights) + "\n\n" + host + "\n"


def startup_script(payload, capsule, image, *, deadline_at, weight_cache=None):
    """``weight_cache``: {"model", "revision", "mount_tag"} when the VM has the cache attached."""
    capsule_ref = publish_capsule(payload, capsule, deadline_at=deadline_at)
    bundle = {
        "weight_cache": weight_cache,
        "payload": payload,
        "capsule": capsule_ref,
        "image": image,
        "deadline_at": deadline_at,
        "claim_blob": f"{repo_prefix(payload['hf_repo'])}/{payload['phase']}/{payload['run_id']}/nebius_claim_{payload['attempt']}",
        "boot_blob": boot_progress_blob(
            payload["hf_repo"], payload["phase"], payload["run_id"], payload["attempt"]
        ),
    }
    # Large source descriptors and runtime secrets stay in private storage, not the API's script.
    source = (
        "BUNDLE = "
        + repr(bundle)
        + "\nWEIGHT_CACHE_SOURCE = "
        + repr(weight_cache_source())
        + "\n"
        + WORKER
    )
    ref = _publish(payload, source.encode(), "py", deadline_at=deadline_at)
    ref["sas"] = payload["env"]["FLASH_ARTIFACT_BLOB_SAS_URL"]
    encoded = base64.b64encode(json.dumps(ref).encode()).decode()
    script = (
        "#!/bin/bash\nset -eu\numask 077\npython3 - <<'FLASH_BOOTSTRAP'\n"
        "import base64,json\nREF=json.loads(base64.b64decode("
        + repr(encoded)
        + "))\n"
        + DOWNLOAD
        + "\nFLASH_BOOTSTRAP\n"
    )
    # Nebius validates user data as YAML, so a bare shell script is refused (InvalidArgument):
    # ship it as cloud-config (JSON is YAML) that writes the script root-only and runs it.
    user_data = "#cloud-config\n" + json.dumps(
        {
            "write_files": [{"path": BOOT_SCRIPT, "permissions": "0700", "content": script}],
            "runcmd": [["bash", BOOT_SCRIPT]],
        }
    )
    if len(user_data.encode()) > 32_768:
        raise ValueError("Nebius cloud-init user data exceeds 32 KiB")
    return user_data


BOOT_SCRIPT = "/opt/flash/boot.sh"


# Runs as root on the host. No shell tracing, credentials in argv, or public blob access.
DOWNLOAD = """import hashlib,os,pathlib,subprocess,urllib.request,urllib.parse
os.umask(0o077)
root=pathlib.Path('/opt/flash')
root.mkdir(parents=True,exist_ok=True)
sas=urllib.parse.urlsplit(REF['sas'])
url=urllib.parse.urlunsplit((sas.scheme,sas.netloc,sas.path+'/'+urllib.parse.quote(REF['blob'],safe='/'),sas.query,''))
try:
    with urllib.request.urlopen(url,timeout=60) as response:
        data=response.read(8*1024*1024)
    if hashlib.sha256(data).hexdigest()!=REF['sha256']:
        raise RuntimeError('checksum mismatch')
    path=root/'launch.py'
    path.write_bytes(data)
    path.chmod(0o600)
except Exception:
    raise SystemExit('Flash bootstrap download failed') from None
subprocess.run(['python3',str(path)],check=True)
"""

# The worker image is ~16 GiB compressed and every Spot VM pulls it cold. Until the worker starts,
# the control plane sees nothing from the box, so the launcher reports its own progress to a small
# per-attempt blob: the stage, and the bytes on the image disk while the pull runs. The poller keeps
# a VM whose pull is still moving and fails fast on a reported launcher failure. Reasons are fixed
# strings, never exception text (URLs carry SAS credentials).
WORKER = """import hashlib,json,os,pathlib,shutil,subprocess,threading,time,urllib.request,urllib.parse
os.umask(0o077)
root=pathlib.Path('/opt/flash')
payload=BUNDLE['payload']
sas=urllib.parse.urlsplit(payload['env']['FLASH_ARTIFACT_BLOB_SAS_URL'])
def blob_url(blob):
    return urllib.parse.urlunsplit((sas.scheme,sas.netloc,sas.path+'/'+urllib.parse.quote(blob,safe='/'),sas.query,''))
boot={'stage':'unclaimed','reason':''}
def report():
    try:
        used=shutil.disk_usage('/var/lib/docker' if os.path.isdir('/var/lib/docker') else '/').used
    except OSError:
        used=None
    if boot['stage']=='staging_weights':
        used=boot.get('staged',0)
    body=json.dumps({'stage':boot['stage'],'reason':boot['reason'],'disk_used':used}).encode()
    try:
        put=urllib.request.Request(blob_url(BUNDLE['boot_blob']),data=body,method='PUT',
            headers={'x-ms-blob-type':'BlockBlob','x-ms-version':'2023-11-03'})
        with urllib.request.urlopen(put,timeout=30):
            pass
    except Exception:
        pass
def stage(name,reason=''):
    boot['stage'],boot['reason']=name,reason
    report()
def pull(image):
    # Report the image disk while the pull runs; retry a failed pull (registry blips) a few times.
    # Each pull is bounded by the run deadline so a hung pull cannot keep the VM past its budget
    # when the control plane is not supervising it.
    done=threading.Event()
    def beat():
        while not done.wait(60):
            report()
    threading.Thread(target=beat,daemon=True).start()
    try:
        for tries in range(3):
            remaining=BUNDLE['deadline_at']-time.time()
            if remaining<=0:
                break
            try:
                code=subprocess.run(['docker','pull','--quiet',image],stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,check=False,timeout=remaining).returncode
            except subprocess.TimeoutExpired:
                break
            if code==0:
                return
            time.sleep(max(0,min(15*(tries+1),BUNDLE['deadline_at']-time.time())))
    finally:
        done.set()
    stage('failed','worker image pull failed')
    raise RuntimeError('worker image pull failed')
def weight_stager():
    # The base-weight cache is an optimization: any failure here means the worker downloads them.
    try:
        ns={'__name__':'flash_weight_cache'}
        exec(compile(WEIGHT_CACHE_SOURCE,'weight_cache_host','exec'),ns)
        stager=ns['Stager'](BUNDLE.get('weight_cache'),payload['env'].get('HF_TOKEN',''))
        stager.start()
        return stager
    except Exception:
        return None
def staged_weights(stager):
    if stager is None:
        payload['env'].pop('FLASH_WEIGHT_CACHE_DIR',None)
        return []
    try:
        if BUNDLE.get('weight_cache'):
            stage('staging_weights')
        def progress(staged):
            boot['staged']=staged
            report()
        entry=stager.finish(deadline_at=BUNDLE['deadline_at'],report=progress)
        return stager.apply(payload['env'],entry)
    except Exception:
        payload['env'].pop('FLASH_WEIGHT_CACHE_DIR',None)
        return []
def run():
    if time.time() >= BUNDLE['deadline_at']:
        raise RuntimeError('deadline reached')
    # Atomically claim this attempt, even if a duplicate create or a restarted VM starts it.
    claim=urllib.request.Request(blob_url(BUNDLE['claim_blob']),data=b'claimed',method='PUT',
        headers={'x-ms-blob-type':'BlockBlob','If-None-Match':'*','x-ms-version':'2023-11-03'})
    with urllib.request.urlopen(claim,timeout=60):
        pass
    stage('claimed')
    with urllib.request.urlopen(blob_url(BUNDLE['capsule']['blob']),timeout=60) as response:
        data=response.read(8*1024*1024)
    if hashlib.sha256(data).hexdigest()!=BUNDLE['capsule']['sha256']:
        raise RuntimeError('Flash capsule checksum mismatch')
    (root/'capsule.pyz').write_bytes(data)
    # stage the base weights onto the shared cache while the image pulls
    stager=weight_stager()
    stage('pulling_image')
    pull(BUNDLE['image'])
    cache_args=staged_weights(stager)
    (root/'payload.env').write_text('FLASH_BOOTSTRAP_PAYLOAD='+json.dumps(payload,separators=(',',':'))+'\\n')
    stage('starting_worker')
    custom=json.loads(payload['job_spec_json']).get('algorithm')=='custom'
    seconds=int(BUNDLE['deadline_at']-time.time())
    if seconds<=0:
        raise RuntimeError('deadline reached')
    # Nebius SIGTERMs a preemptible VM 60 s before stopping it; Docker's default 10 s stop timeout
    # would SIGKILL the worker before its emergency checkpoint, so let the VM's own clock decide.
    command=['timeout','--signal=TERM','--kill-after=30',str(seconds),
        'docker','run','--rm','--stop-timeout','60','--gpus','all','--ipc=host',
        '--env-file',str(root/'payload.env'),
        '-v','/opt/flash/capsule.pyz:/opt/flash/capsule.pyz:ro',*cache_args,
        '--workdir','/root/flash']
    if custom:
        command+=['-p','8000:8000']
    command += [BUNDLE['image'],'sh','-c',
        "python -m pip install --disable-pip-version-check --no-input "
        "'azure-storage-blob>=12.24,<13' 'azure-identity>=1.19,<2' "
        "&& exec python -u /opt/flash/capsule.pyz bootstrap"]
    subprocess.run(command,check=True)
try:
    run()
except Exception:
    # URLs can contain SAS credentials: never print a host traceback.
    print('Flash worker bootstrap failed',flush=True)
    # Only the VM that owns the claim reports; once the worker runs, its own markers speak.
    if boot['stage'] in ('claimed','pulling_image','staging_weights'):
        stage('failed','host launcher failed at '+boot['stage'])
finally:
    subprocess.run(['shutdown','-h','now'],check=False)
"""
