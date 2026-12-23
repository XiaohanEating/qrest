"""Smoke test native Mandala cache on an actual Stim Circuit artifact."""
from mandala.imports import Storage, op
import stim
@op
def circuit(distance, rounds, p):
    return stim.Circuit.generated("surface_code:rotated_memory_z", distance=distance, rounds=rounds, after_clifford_depolarization=p)

def main():
    with Storage(db_path="mandala-smoke.sqlite", deps_path=None) as s:
        with s:
            a=circuit(3,3,.001)
            b=circuit(3,3,.001)
        print(type(a), type(b), a==b, s.cache_info())
if __name__=="__main__": main()
