# Application-level Allgatherv ring comparison (Experiment 4)

**Question:** Does the fast MPI internal `tuned_ring` Allgatherv found in Experiment 3 improve the **full N-body application**, relative to the original default collective?

**Settings:** N=5000, P=32, two dedicated 24-core nodes with 48 LSF slots reserved; rank splits 24+8 and 16+16; 100 timesteps; 4 repetitions for every condition. 2 placements × 3 MPI configurations × 4 repetitions = **24 application runs**. The order alternates forward/reverse between repetitions.

MPI configurations:
- `system_default`: standard `mpirun`, no collective overrides.
- `tuned_auto`: forces the Open MPI tuned collective component but lets it pick its default Allgatherv algorithm; this is a control for changing collective components.
- `tuned_ring`: the **same component configuration as tuned_auto**, except it uses `coll_tuned_use_dynamic_rules=1` and `coll_tuned_allgatherv_algorithm=3` to select internal ring Allgatherv. Includes `libnbc` to avoid initialization failure seen in the earlier standalone algorithm study.

**This is NOT the group's custom ring decomposition.** The N-body program is always run with `--decomposition allgather`, unchanged. Only the Open MPI library's collective selection changes.

## Safety

- Extract this ZIP into the existing HPC `~/courses/02616_LSM/gaia/` directory. It only adds `chapters/3.2.5-waiting-and-balancing/allgather-node-balance/application_algorithm_study/`.
- Imports the existing `chapters/3.2.5-waiting-and-balancing/allgather-node-balance/run_experiment.py` to reuse rankfile creation, binding probes, MPI execution, and the complete-run validation.
- Uses `chapters/3.2.5-waiting-and-balancing/allgather-node-balance/reference_code/ParallelImplementation.py` and `SerialImplementation.py` **unchanged**. Your HPC root old source, the group's shared source, and earlier experiments remain untouched.
- Saves unique per-job-id CSVs and logs *inside the new subdirectory*.
- Requires 2 allocated 24-slot hosts and tests rank-to-host and CPU binding before timing. Aborts on any failed run, instead of giving a misleading success message.

## Install and run

Windows PowerShell (from Downloads, or replace local path):

```powershell
scp "C:\Users\rasmu\Downloads\LSM_Allgatherv_Application_Algorithm_Study.zip" s225141@login1.hpc.dtu.dk:~/courses/02616_LSM/gaia/
```

HPC terminal:

```bash
cd ~/courses/02616_LSM/gaia
unzip LSM_Allgatherv_Application_Algorithm_Study.zip
python3 chapters/3.2.5-waiting-and-balancing/allgather-node-balance/application_algorithm_study/run.py --dry-run | tail -3
bsub < chapters/3.2.5-waiting-and-balancing/allgather-node-balance/application_algorithm_study/jobs/compare_application.lsf
bjobs
```

After job completion, replace `<JOBID>` with the new job ID:

```bash
grep -E '^VERIFIED|^COMPLETE|^RING vs DEFAULT|^FINISHED|^Summary:|^ERROR' \
  chapters/3.2.5-waiting-and-balancing/allgather-node-balance/application_algorithm_study/logs/app_algo_<JOBID>.out
cat chapters/3.2.5-waiting-and-balancing/allgather-node-balance/application_algorithm_study/out/application_summary_<JOBID>.csv
```

Expected: **2 VERIFIED** placements and **24 COMPLETE** application runs, then `FINISHED: 24/24 completed app runs`. LSF marks failed cases EXIT because the launcher stops on errors.

## How to interpret

- **Most informative comparison:** `tuned_ring` vs `tuned_auto` at each placement, since both use the same set of collective components. (This still cannot guarantee identical algorithms for every other MPI collective: dynamic rules may influence other collectives.)
- Also compare `tuned_ring` vs `system_default` to see the practical change from stock MPI settings.
- `communication_time_mean_s / 100` is the *mean across ranks* per step; may include waiting for late arrivals. `forces_time_s / 100` is slowest-rank force time; `simulation_time_s / 100` gives the full timestep.
- Standalone collective speedups may **not** translate to similar application speedups because the full N-body step is dominated by forces and synchronization.
- This is an application-level performance study, not rigorous instrumentation of network traffic or internal algorithm selection. A negative/zero full-timestep difference may be within run-to-run noise, so inspect min/max ranges.

Optional figure (after the job completes):

```bash
python3 chapters/3.2.5-waiting-and-balancing/allgather-node-balance/application_algorithm_study/plot.py <JOBID>
```

This produces `plots/application_algorithms_<JOBID>.png` with application MPI, full timestep and force time (median and min-max range across repeats).
