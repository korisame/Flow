"""Flow's on-demand, offline Whisper ASR protocol. No text-generation model."""
import contextlib,gc,json,os,pathlib,sys,threading,time,traceback
import psutil

os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
config=json.loads(pathlib.Path(sys.argv[1]).read_text())

def watch_resources():
    expected=int(os.environ.get('FLOW_SPEECH_PARENT_PID',os.getppid()))
    if os.getppid()!=expected:os._exit(0)
    try:
        parent=psutil.Process(expected);created=parent.create_time()
    except psutil.Error:os._exit(0)
    swap=psutil.swap_memory().used;low=0
    while True:
        time.sleep(1)
        try:
            if not parent.is_running()or parent.create_time()!=created:os._exit(0)
            low=low+1 if psutil.virtual_memory().available<1024**3 else 0
            if low>=3 or psutil.swap_memory().used-swap>3*1024**3:
                print('Flow speech resource limit reached; releasing worker',file=sys.stderr,flush=True)
                os._exit(73)
        except psutil.Error:os._exit(0)

threading.Thread(target=watch_resources,daemon=True,name='Flow speech resource guard').start()
try:
    start=time.perf_counter()
    if psutil.virtual_memory().available<1024**3:raise RuntimeError('Available memory below1GiB')
    if not pathlib.Path(config['model_path']).is_dir():raise ValueError('Local ASR weights missing')
    with contextlib.redirect_stdout(sys.stderr):
        import mlx.core as mx
        from mlx_audio.stt.utils import load_model
        mx.random.seed(20261021);mx.set_cache_limit(128*1024**2);mx.set_wired_limit(2*1024**3)
        model=load_model(config['model_path'],strict=True);mx.synchronize()
    print(json.dumps(dict(ready=True,load_s=time.perf_counter()-start)),flush=True)
except Exception:
    traceback.print_exc(file=sys.stderr)
    print(json.dumps(dict(ready=False,error='Flow speech model could not load')),flush=True);sys.exit(1)

for line in sys.stdin:
    try:
        request=json.loads(line)
        if request.get('operation')=='unload':
            mx.synchronize();model=None;gc.collect();mx.clear_cache();mx.synchronize()
            print(json.dumps(dict(unloaded=True,active_mlx_bytes=mx.get_active_memory())),flush=True);continue
        if model is None:raise RuntimeError('Model unloaded')
        start=time.perf_counter();options=dict(config.get('generate_options',{}))
        if 'hotwords'in request:options['hotwords']=request['hotwords']
        if request.get('language'):options['language']=request['language']
        with contextlib.redirect_stdout(sys.stderr):
            result=model.generate(request['audio_path'],**options);mx.synchronize();text=result.text
            del result;gc.collect();mx.clear_cache()
        print(json.dumps(dict(text=text,wall_s=time.perf_counter()-start),ensure_ascii=False),flush=True)
    except Exception:
        traceback.print_exc(file=sys.stderr)
        print(json.dumps(dict(error='Flow speech transcription failed')),flush=True)
