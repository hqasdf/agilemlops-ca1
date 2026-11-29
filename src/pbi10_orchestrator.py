"""Coordinate batch stages and report each member's retraining outcome."""
import os
import time
import sys
import traceback
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from urllib.parse import urlparse

MEMBERS = ('han_qian', 'nithish', 'ephraim')


def _failure(exc):
    return {'status':'failed','error_type':type(exc).__name__,'error':' '.join(str(exc).split())[:300]}


def train_one(train, member, tables, batch_id, tracking_uri):
    """Run one member's routine and describe the outcome with plain values."""
    try:
        print(f'PBI 10: retraining {member}', file=sys.stderr, flush=True)
        runs = train(member, tables, batch_id, tracking_uri)
        if not runs or any(not item.get('run_id') or not item.get('model_uri') for item in runs):
            raise ValueError('A run ID and model URI are required for each model')
        print(f'PBI 10: finished {member}', file=sys.stderr, flush=True)
        return {'status':'success','runs':runs}
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        return _failure(exc)


def train_in_parallel(train, tables, batch_id, tracking_uri):
    """Train every member at the same time, each in its own process.

    A separate process per member keeps MLflow's current experiment and run apart, and
    a process that dies (for example out of memory) only fails its own member.
    ``train`` must be a module-level function so the new process can import it.
    """
    # Charts are only saved to MLflow. A window toolkit crashes the training processes
    # on Windows, so the new processes inherit the file-only drawing backend.
    os.environ['MPLBACKEND'] = 'Agg'
    context = multiprocessing.get_context('spawn')
    pools = {member: ProcessPoolExecutor(max_workers=1, mp_context=context) for member in MEMBERS}
    try:
        jobs = {}
        for member, pool in pools.items():
            jobs[member] = pool.submit(train_one, train, member, tables, batch_id, tracking_uri)
        outcomes = {}
        for member, job in jobs.items():
            try:
                outcomes[member] = job.result()
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                outcomes[member] = _failure(exc)
        return outcomes
    finally:
        for pool in pools.values():
            pool.shutdown()


def run_batch(batch_id, tracking_uri, prepare, load, read_updated, train, parallel=False):
    if not batch_id or urlparse(tracking_uri).scheme not in ('http','https') or not urlparse(tracking_uri).hostname:
        raise ValueError('A batch ID and shared HTTP(S) MLflow URL are required')
    start=time.perf_counter()
    summary={'batch_id':batch_id,'status':'failed','models':{}}
    stage='prepare'
    try:
        print('PBI 10: downloading and validating the batch', file=sys.stderr, flush=True)
        prepared=prepare()
        stage='load'
        print('PBI 10: loading accepted records into the database', file=sys.stderr, flush=True)
        summary['database']=load(prepared)
        stage='read_and_prepare_training'
        print('PBI 10: preparing historical and new data for training', file=sys.stderr, flush=True)
        tables=read_updated()
    except Exception as exc:
        summary['failed_stage']=stage
        summary['stage_error']=type(exc).__name__
        if isinstance(exc,ValueError):
            # Raised by our own download, validation and load checks: say what was wrong.
            summary['stage_error_message']=' '.join(str(exc).split())[:300]
        if type(exc).__name__ in ('OperationalError','IntegrityError','DataError','ProgrammingError'):
            summary['database_error_code']=exc.args[0] if exc.args and isinstance(exc.args[0],int) else None
            summary['database_error_message']=str(exc.args[1]) if len(exc.args)>1 else ''
        summary['elapsed_seconds']=round(time.perf_counter()-start,3)
        return summary
    if parallel:
        print('PBI 10: training all members at the same time', file=sys.stderr, flush=True)
        summary['models']=train_in_parallel(train,tables,batch_id,tracking_uri)
    else:
        for member in MEMBERS:
            summary['models'][member]=train_one(train,member,tables,batch_id,tracking_uri)
    summary['status']='success' if all(v['status']=='success' for v in summary['models'].values()) else 'failed'
    summary['elapsed_seconds']=round(time.perf_counter()-start,3)
    return summary

