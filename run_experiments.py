"""Runs all experiments and writes the raw results to results/."""

import json, os, sys

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(H, "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
R = os.path.join(H, "results")
os.makedirs(R, exist_ok=True)
p = lambda f: os.path.join(R, f)
import exp_additional_learners, exp_comparison, exp_images, exp_map, exp_response, exp_scaling, exp_variants


def images():
    exp_images.main(p("images.json"), threads=1)
    a, b = p("inputs_a.json"), p("inputs_b.json")
    exp_images.comparison_on_same_inputs(a)
    exp_images.comparison_on_same_inputs(b, seeds=(4, 5, 6), every=True)
    d = json.load(open(p("images.json")))
    d["inputs"] = json.load(open(a))["inputs"] + json.load(open(b))["inputs"]
    json.dump(d, open(p("images.json"), "w"))
    os.remove(a)
    os.remove(b)


STEPS = {
    "map": lambda: exp_map.main(p("map.npz")),
    "response": lambda: exp_response.main(p("response.json")),
    "scaling": lambda: exp_scaling.main(p("scaling.json")),
    "comparison": lambda: exp_comparison.main([11, 12, 13], p("comparison.json")),
    "variants": lambda: (
        exp_variants.main(p("variants.json")),
        exp_variants.further_repetitions(p("variants_repetitions.json")),
    ),
    "additional_learners": lambda: exp_additional_learners.main([11, 12, 13], p("additional_learners.json")),
    "images": images,
}

if __name__ == "__main__":
    for name in sys.argv[1:] or STEPS:
        STEPS[name]()
