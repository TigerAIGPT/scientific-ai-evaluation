import importlib.util, json, os, sys
seed = int(sys.argv[1])
spec = importlib.util.spec_from_file_location("run_experiment", os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_experiment.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.SEED = seed
mod.main()
src = os.path.join(mod.ROOT, "results.json")
dst = os.path.join(mod.ROOT, f"results_seed{seed}.json")
os.replace(src, dst)
print("saved", dst)
