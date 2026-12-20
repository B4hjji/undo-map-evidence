# Extension protocol, frozen before the new evaluations

## Mathematical checks

Use an independent finite probability calculation with rational numbers for all 256 training strings. Check both candidate orientations, the policy loss under the actual reset law and the exact worst-case testing error. Verify the Gram and optimal values without importing the initial binary experiment. Check balanced probes and an unbalanced comparison. Fit the projection independently using the known temporal basis. Compare block lengths 1, 2, 4, 8 and 16 at horizon 16, eight episodes and bias 0.25. Also study an unobserved random refresh with probability 0, 1/16, 1/4, 1/2 and 1. Compare exact likelihood, majority and simulated decisions. Keep 100,000 draws per cell. Derive a sufficient bound that permits dependence within the trajectory. Report any failed prediction.

## Pendulum

Use new open-loop probe seeds 100–104 and fresh fit and validation seeds. Keep the original rule, threshold grid and eight-episode cap. Use 1,024 independent bundles per schedule per condition. Compare the original differencing controller with a causal filtered version on identical observations until actions diverge, then common external shocks. Evaluate six episodes per bundle for matched white noise, stronger white noise and a nonlinear warp. Report angular error separately. Restrict costly return evaluation to the first 256 bundles per schedule. Use a paired bootstrap of bundles within each fixed schedule.

Train a detector from relative paths only. Use matched white noise 0.03, a clean condition, correlated noise, and strong noise 0.10 and warps of both signs at magnitude 0.25 as training examples. Test new white-noise scales 0.04, 0.06 and 0.08 and warp amplitudes ±0.10 and ±0.20. Include matched and previously seen levels as controls. Freeze a threshold using the 90th percentile of scores on separate matched bundles. Reserve four calibration episodes for detection and use the same first four episodes for the fixed estimator. Count additional episodes if the adaptive rule stops later. Compare unrestricted adaptive, unrestricted fixed four, gated adaptive and gated fixed four. Do not use test rewards to select a threshold.

Success requires at least 80% deployment and no more than 5% angle errors above 0.1 rad among deployments in each tested condition. Report failures among all trials, among accepted cases and rejection rates. This is a descriptive stress test. No assurance transfers to unknown corruption.

## Acrobot

Test a new two-link environment using Gymnasium Acrobot-v1. Hide both velocities and rotate each angular channel by an independent unknown offset. Fit a joint neural relative-path estimator from source simulations. Use a common torque probe, 16 observed frames per reset, and 1, 2, 4 and 8 resets. Compare with direct initial-angle averaging and per-time mean alignment using the same observations. Include unchanged and offset oracle controls. Use 1,024 independent target bundles for clean and 0.03 rad white noise and a held-out nonlinear warp. Report the maximum of the two absolute wrapped errors, failure at 0.1 rad, and task returns on at least 128 independent starts per condition and budget. Run a full-state policy reference and verify simulator transitions. Treat this as an external environment check. No claim that the one-angle risk bounds hold here.

## Review

Use an independently written calculation for the main bound table and a clean checkout for reproduction. These are computational checks by the same assistant. No external review, posting, messages or uploads.
