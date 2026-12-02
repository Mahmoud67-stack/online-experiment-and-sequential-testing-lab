# Online Experiment and Sequential Testing Lab

Simulate binary conversions and continuous outcomes under no effect and a specified
treatment effect. Compare one final look, Bonferroni-adjusted sequential looks, and
unadjusted peeking on the same simulated outcomes.

```powershell
python -m pip install -r requirements.txt
python -m unittest -v
python experiment.py --replicates 250 --seed 42 --output report
```

The JSON report includes false-positive rates, power, mean and median stopping sample
sizes, and the sample-ratio mismatch flag rate. The plot compares rejection by scenario.
The simulation compares nominal 50/50 assignment against 60/40 assignment while the
diagnostic still expects 50/50. It uses an exact binomial SRM test at the final sample.
The reported rejection rates are unconditional on that diagnostic.

The outcome tests are approximate two-sided pooled normal tests for conversion and
Welch t-tests for continuous outcomes. Five look times are chosen in advance. The
Bonferroni boundary is conservative. Results are Monte Carlo estimates on independent
synthetic observations. They do not imply the same sensitivity for live experiments
with interference, delayed outcomes, or unstable assignment.
