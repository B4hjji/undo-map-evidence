# Follow-up to the experimental review

The reviewer tried an exploratory physical fit using duplicated inputs and suggested a cheaper baseline. That pilot informed this design and is excluded from the analysis. Freeze this comparison before generating the fresh test bundles.

Reuse the five fitted settings from replicate.py, including the threshold tuning data. Draw 4,096 new matched bundles per schedule with seeds 910000 through 910004 and a fixed 0.73 rad offset. Compare on the same prefixes. Adapt the offset-only simulator fit to one and two actual paths, without duplication. Average its failure indicators with weights 0.35 and 0.65, the exact expectation over an advance budget coin. This costs 1.65 episodes in expectation. Compare with the adaptive neural rule using absolute circular error above 0.1 rad and mean episode count. Report all schedules and equally weighted pooled differences, physical minus neural. Use pointwise paired normal intervals based on independent bundles stratified by fixed schedule. No claim about other probes, equal computation, or all estimators.

This additional comparison is exploratory. It uses known dynamics, a stronger assumption than the trained vote rule needs at deployment. It does not replace the previously frozen same-estimator comparison.
