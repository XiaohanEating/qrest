"""Run upstream circuit, matrix extraction and BP-OSD, retaining every prediction."""
import study as s
import qecc_routing_dependency as upstream
import numpy as np
from time import perf_counter

def main():
    ns = upstream.execute_original_module_prefix()
    text = upstream.SOURCE.read_text(encoding='utf8')
    import textwrap
    setup = textwrap.dedent(text[text.index('            dem = c.detector_error_model()',text.index('num_iters =')):text.index('        detection_events, observable_flips')])
    for rounds in upstream.ROUNDS:
        for noise in upstream.IDLE_ERROR_LEVELS:
            target = s.OUT/'routing'/f'{rounds}-{noise}.json'
            if target.exists():
                continue
            start = perf_counter()
            np.random.seed(upstream.SEED)
            ns['idle_error'] = noise
            sim = ns['Simulation'](rounds,upstream.ROUTING_INTERVAL)
            sim.simulate()
            ns['c'] = c = sim.c
            exec(compile(setup.replace('bposd_dec =', 'pcm = pcm.tocsr().astype(np.uint8)\nbposd_dec ='),str(upstream.SOURCE),'exec'),ns)
            sampler = c.compile_detector_sampler(seed=upstream.SEED)
            det,obs = sampler.sample(upstream.SHOTS,separate_observables=True)
            predictions = []
            for row in det:
                guess = ns['bposd_dec'].decode(row)
                predictions.append((ns['lcm']@guess)%2)
            y = np.asarray(predictions,dtype=np.uint8)
            assert y.shape==obs.shape
            failures = np.any(y!=obs,axis=1)
            s.write(target,dict(source=s.digest(upstream.SOURCE),rounds=rounds,idle_error=noise,
                seed=upstream.SEED,shots=len(y),errors=int(failures.sum()),circuit=s.artifact_digest(c),
                dem=s.artifact_digest(ns['dem']),detectors=s.artifact_digest(det),observables=obs.tolist(),
                predictions=y.tolist(),failures=failures.tolist(),seconds=perf_counter()-start))
            print(target,failures.sum(),perf_counter()-start,flush=True)

if __name__=='__main__':
    main()


