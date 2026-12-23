#!/bin/bash
# Rebuild the tables and figures from the deposited data and fronts.
# No search is repeated: the scripts reuse the fronts in results/.
# Outputs overwrite the deposited ones in place; logs go to logs/.
# The field step needs the MASCDB parquet files in MASCDB/; without
# them it is skipped and the deposited field results are kept.
set -u -o pipefail
cd "$(dirname "$0")"
export P1_TAG=_v5 MPLBACKEND=Agg
PY=${PY:-python3}
mkdir -p logs

run () {
  local name=$1; shift
  echo "== $name"
  if ! "$PY" "$@" > "logs/$name.log" 2>&1; then
    echo "!! $name failed, see logs/$name.log"; exit 1; fi
}

# Part 1: selection from the 21 deposited fronts
for k in $(seq 0 19); do
  run p1_hs_rep$k     src/p1_hs.py --proj --rep $k
done
run p1_hs_all         src/p1_hs.py --proj --rep all
run p1_hs_summary     src/p1_hs.py --proj --summary
run p1_final          src/p1_final.py
run p1_structures     src/p1_structures.py
run p1_reference      src/p1_reference.py
run p1_perfamily      src/p1_perfamily.py
run p1_features       src/p1_features.py
run p1_unsteady       src/p1_unsteady.py
run p1_bootstrap      src/p1_bootstrap.py
run p1_phi_cv         src/p1_phi_cv.py
run p1_tables         src/p1_tables.py
run p1_pysr_settings  src/p1_pysr_settings.py

# Part 1: tests of the published correlation
run p6_basis          src/revision/p6_basis.py
run heldout_errors    src/revision/p6_heldout_errors.py
run p1_heldout        src/revision/p1_heldout.py
run p1_numbers        src/revision/p1_numbers.py
run p1_phi_exponent   src/revision/p1_phi_exponent.py
run p1_phi_nocorr     src/revision/p1_phi_nocorr.py
run p1_followup       src/revision/p1_followup.py
run p1_perp_term_pos  src/revision/p1_perp_term_pos.py
run p1_group_holdout  src/revision/p1_group_holdout.py
run p1_sphere_tol     src/revision/p1_sphere_tol.py
run p1_slot_1800      src/revision/p1_slot_1800.py  # about 75 min

# Part 2: laboratory particles, silhouette inputs
run p2_merged_frame   src_2D/revision/p2_merged_frame.py
run p2_campaign       src_2D/revision/p2_campaign.py
run p2_story_tables   src_2D/revision/p2_story_tables.py
run p2_family_tier2   src_2D/revision/p2_family_tier2.py
run p2_anisotropy     src_2D/revision/p2_anisotropy.py
run p2_closure        src_2D/revision/p2_closure.py
run p2_mw_split       src_2D/revision/p2_mw_split.py
run p2_bias_scatter   src_2D/revision/p2_bias_scatter.py
run p2_tilt_habit     src_2D/revision/p2_tilt_habit.py
run p2_csf_transfer   src/revision/p2_csf_transfer.py
run p2_search_eval    src_2D/revision/p2_search_eval.py 1800

# Part 2: field deployment (needs MASCDB/)
if [ -f MASCDB/MASCdb_triplet.parquet ]; then
  run p2_task2        src_2D/revision/p2_task2.py
  run p2_deploy_final src_2D/revision/p2_deploy_final.py
  run p2_rees         src_2D/revision/p2_rees.py
  run mascdb_export   src_2D/revision/p2_mascdb_export.py
else
  echo "-- MASCDB/ not found: field deployment skipped, deposited results used"
fi

# Exports and figures
run p6_exports        src/revision/p6_exports.py
run p6_main_figs      src/revision/p6_main_figs.py
run p1_fig_family     src/revision/p1_fig_family_merged.py
run make_fig          paper/make_fig.py
if [ -f MASCDB/MASCdb_triplet.parquet ]; then
  run p6_part2_figs   src_2D/revision/p6_part2_figs.py
else
  # the laboratory figure is drawn first; the field figure needs MASCDB
  "$PY" src_2D/revision/p6_part2_figs.py > logs/p6_part2_figs.log 2>&1 \
    || echo "-- field figure skipped (needs MASCDB/); laboratory figure written"
fi
echo "done"
