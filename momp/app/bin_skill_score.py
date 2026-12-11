from dataclasses import asdict
from itertools import product
import copy

from momp.metrics.skill import create_score_results, prepare_score_cache
from momp.graphics.heatmap import create_heatmap
from momp.graphics.reliability import plot_reliability_diagram
from momp.graphics.panel_portrait_skill import panel_portrait_bss_auc
from momp.graphics.panel_bar_skill import panel_bar_bss_rpss_auc
from momp.io.output import (
    format_score_results,
    save_reliability_results,
    save_run_metadata,
    save_score_results,
)
from momp.lib.control import iter_list, make_case
from momp.lib.convention import Case
from momp.stats.climatology import climatological_onset_doy_from_dataset
from momp.stats.onset_rule import resolve_rule
from momp.stats.score import compute_reliability_table
#from momp.lib.loader import cfg, setting
from momp.lib.loader import get_cfg, get_setting
#from momp.io.output import set_nested
from momp.app.ens_spatial_far_mr_mae import (
    compute_climatology_forecast_by_year,
    compute_spatial_metrics_from_onset_dfs,
    ens_spatial_far_mr_mae_map,
    save_climatology_onset_netcdf,
    save_spatial_metrics_netcdf,
)
from momp.utils.printing import tuple_to_str
from momp.io.dict import select_key_at_level
from momp.lib.control import filter_bins_in_window
from collections import defaultdict


#def bin_skill_score(BSS, RPS, AUC, skill_score, ref_model, ref_model_dir,
#                         years, years_clim, model, model_forecast_dir, obs_dir, thres_file
#                         members, max_forecast_day, day_bins, date_filter_year,
#                         file_pattern, mok, save_csv_score, plot_heatmap, **kwargs):

def skill_score_in_bins(cfg=None, setting=None):

    if cfg is None:
        cfg = get_cfg()
    if setting is None:
        setting = get_setting()

    # only execute for ensemble forecasts
    #if not cfg.get('probabilistic'):
    #if not getattr(cfg, "probabilistic", False):
    if not cfg.probabilistic:
        return

    #result_overall = {}
    #result_binned = {}
    result_overall = defaultdict(dict)
    result_binned = defaultdict(dict)
    score_input_cache = {}
    clim_doy_cache = {}
    clim_forecast_cache = {}
    saved_clim_doy_keys = set()
    saved_clim_spatial_keys = set()
    written_metadata_models = set()

    layout_pool = iter_list(vars(cfg))

    for combi in product(*layout_pool):
        case = make_case(Case, combi, vars(cfg))

        print(f"{'='*50}")
        print(f"processing {case.model} onset evaluation for verification window "
                f"{case.verification_window}, case: {case.case_name}")
        #print(f"processing bin skill score for {case.case_name}")

        full_day_bins = cfg.day_bins
        day_bins_filtered = filter_bins_in_window(case.day_bins, case.verification_window)
        rule_cache_key = resolve_rule(
            case.onset_rule,
            case.onset_rule_params,
            wet_init=case.wet_init,
            wet_spell=case.wet_spell,
            dry_spell=case.dry_spell,
            dry_extent=case.dry_extent,
        ).cache_key()
        members_cache_key = (
            case.members
            if isinstance(case.members, int)
            else (tuple(case.members) if case.members else None)
        )

        cache_key = (
            case.model,
            tuple(case.years) if case.years else None,
            tuple(case.years_clim) if case.years_clim else None,
            case.obs_dir if hasattr(case, "obs_dir") else setting.obs_dir,
            setting.obs_file_pattern,
            case.obs_var,
            case.thresh_file,
            case.thresh_var,
            case.wet_threshold,
            setting.date_filter_year,
            tuple(setting.init_days) if setting.init_days else None,
            tuple(setting.start_date) if setting.start_date else None,
            tuple(setting.end_date) if setting.end_date else None,
            case.model_dir,
            case.model_var,
            case.file_pattern,
            case.unit_cvt,
            tuple(sorted(case.model_dims.items())) if case.model_dims else None,
            members_cache_key,
            case.wet_init,
            case.wet_spell,
            case.dry_spell,
            case.dry_threshold,
            case.dry_extent,
            rule_cache_key,
            setting.fallback_date,
            case.mok,
            case.onset_percentage_threshold,
            case.max_forecast_day,
            tuple(full_day_bins),
            case.ref_model,
            setting.ref_model_dir,
            case.ref_model_var,
            setting.ref_model_file_pattern,
            setting.ref_model_unit_cvt,
            tuple(sorted(setting.ref_model_dims.items())) if setting.ref_model_dims else None,
            setting.parallel,
        )

        if cache_key not in score_input_cache:
            prep_case = copy.copy(case)
            prep_case.day_bins = full_day_bins
            prep_cfg = {**asdict(setting), **asdict(prep_case)}
            score_input_cache[cache_key] = prepare_score_cache(**prep_cfg)

        case.day_bins = day_bins_filtered
        case_cfg = {**asdict(setting), **asdict(case)}
        case_cfg.update(score_input_cache[cache_key])
#        print("\n\n\n members = ", case_cfg['members'])
#        print("\n\n\n max_forecast_day = ", case_cfg['max_forecast_day'])
#        print("\n\n\n cfg.max_forecast_day = ", cfg.max_forecast_day)
#        print("\n\n\n case.max_forecast_day = ", case.max_forecast_day)

#        from pprint import pprint
#        pprint(case_cfg)

        import time
        start = time.perf_counter()

        # Create bin skill score metrics
        score_results = create_score_results(**case_cfg)

        end = time.perf_counter()
        print(f"\n\n\n skill score Execution time: {end - start:.4f} seconds\n\n\n")
        
        # save score results as csv file (always compute formatted dicts so downstream plotting works)
        if case_cfg['save_csv_score']:
            binned_data, overall_scores = save_score_results(score_results, **case_cfg)
        else:
            binned_data, overall_scores = format_score_results(score_results)

        window_str = tuple_to_str(case.verification_window)
        result_binned[case.model][window_str] = binned_data
        result_overall[case.model][window_str] = overall_scores

        # save reliability calibration table as csv file
        if case_cfg.get('Reliability', True) and case_cfg['save_csv_score']:
            reliability_df = compute_reliability_table(
                score_results["forecast_obs_df"],
                day_bins=case.day_bins,
                extract_bins=False,
            )
            save_reliability_results(
                reliability_df,
                model=case.model,
                verification_window=case.verification_window,
                dir_out=case_cfg["dir_out"],
            )

        # single-pass ensemble-consensus spatial metrics from cached onsets
        if case_cfg.get('save_nc_spatial_far_mr_mae', False):
            consensus_by_year = case_cfg.get("_consensus_onset_by_year")
            obs_by_year = case_cfg.get("_obs_onset_by_year")
            if consensus_by_year is not None and obs_by_year is not None:
                spatial_metrics = compute_spatial_metrics_from_onset_dfs(
                    consensus_by_year,
                    obs_by_year,
                    tolerance_days=case.tolerance_days,
                    verification_window=case.verification_window,
                )
                save_spatial_metrics_netcdf(spatial_metrics, case_cfg)

                clim_onset = case_cfg.get("_clim_onset")
                if case.ref_model == "climatology" and clim_onset is not None:
                    clim_cache_key = (
                        tuple(case.years_clim) if case.years_clim else None,
                        case.obs_dir if hasattr(case, "obs_dir") else setting.obs_dir,
                        setting.obs_file_pattern,
                        case.obs_var,
                        case.thresh_file,
                        case.thresh_var,
                        case.wet_threshold,
                        rule_cache_key,
                        setting.fallback_date,
                        case.mok,
                    )
                    if clim_cache_key not in clim_doy_cache:
                        clim_doy_cache[clim_cache_key] = climatological_onset_doy_from_dataset(clim_onset)
                    clim_doy = clim_doy_cache[clim_cache_key]

                    if case_cfg.get("save_nc_climatology", False) and clim_cache_key not in saved_clim_doy_keys:
                        save_climatology_onset_netcdf(
                            clim_doy,
                            years_clim=case.years_clim,
                            dir_out=case_cfg["dir_out"],
                        )
                        saved_clim_doy_keys.add(clim_cache_key)

                    clim_spatial_key = (
                        clim_cache_key,
                        tuple(obs_by_year.keys()),
                        case.verification_window,
                        case.tolerance_days,
                        case.max_forecast_day,
                        setting.date_filter_year,
                        tuple(setting.init_days) if setting.init_days else None,
                        tuple(setting.start_date) if setting.start_date else None,
                        tuple(setting.end_date) if setting.end_date else None,
                    )
                    if clim_spatial_key not in saved_clim_spatial_keys:
                        clim_fcst_key = (
                            clim_cache_key,
                            tuple(obs_by_year.keys()),
                            case.max_forecast_day,
                            setting.date_filter_year,
                            tuple(setting.init_days) if setting.init_days else None,
                            tuple(setting.start_date) if setting.start_date else None,
                            tuple(setting.end_date) if setting.end_date else None,
                        )
                        if clim_fcst_key not in clim_forecast_cache:
                            clim_forecast_cache[clim_fcst_key] = compute_climatology_forecast_by_year(
                                clim_doy,
                                obs_by_year,
                                max_forecast_day=case.max_forecast_day,
                                mok=case.mok,
                                date_filter_year=setting.date_filter_year,
                                init_days=setting.init_days,
                                start_date=setting.start_date,
                                end_date=setting.end_date,
                            )
                        clim_spatial_metrics = compute_spatial_metrics_from_onset_dfs(
                            clim_forecast_cache[clim_fcst_key],
                            {year: clim_doy for year in obs_by_year},
                            tolerance_days=case.tolerance_days,
                            verification_window=case.verification_window,
                        )
                        case_ref = copy.copy(case)
                        case_ref.update({
                            "model": "climatology",
                            "case_name": f"climatology_{window_str}",
                            "model_dir": case_cfg.get("ref_model_dir"),
                            "model_var": case_cfg.get("ref_model_var"),
                            "file_pattern": case_cfg.get("ref_model_file_pattern"),
                            "unit_cvt": case_cfg.get("ref_model_unit_cvt"),
                        })
                        case_cfg_ref = {**asdict(setting), **asdict(case_ref)}
                        save_spatial_metrics_netcdf(clim_spatial_metrics, case_cfg_ref)
                        saved_clim_spatial_keys.add(clim_spatial_key)

        # save run provenance metadata once per model when saving outputs
        if (
            (case_cfg['save_csv_score'] or case_cfg.get('save_nc_spatial_far_mr_mae', False))
            and case.model not in written_metadata_models
        ):
            save_run_metadata(case_cfg, dir_out=case_cfg["dir_out"])
            written_metadata_models.add(case.model)
        

        # heatmap plot
        if case_cfg['plot_heatmap_bss_auc']:
            create_heatmap(score_results, **case_cfg)

        # reliability plot
        if case_cfg['plot_reliability']:
            plot_reliability_diagram(score_results["forecast_obs_df"], **case_cfg)

#    print("\n score_results \n ", score_results['skill_results']['bin_fair_brier_skill_scores'])
#    print("\n binned_data \n", binned_data['Fair_Brier_Skill_Score'])


    max_forecast_day = cfg.max_forecast_day

    if 2 > 3:
        import pickle
        import os
        fout = os.path.join(cfg.dir_out,f"combi_binned_skill_scores_{max_forecast_day}day.pkl")
        with open(fout, "wb") as f:
            pickle.dump(result_binned, f)

        fout = os.path.join(cfg.dir_out,f"combi_overall_skill_scores_{max_forecast_day}day.pkl")
        with open(fout, "wb") as f:
            pickle.dump(result_overall, f)

    from pprint import pprint

    # panel heatmap plot for binned BSS and AUC
    if case_cfg['plot_panel_heatmap_skill']:
        #panel_portrait_bss_auc(result_binned, **case_cfg)
        for verification_window in cfg.verification_window_list:
            window_str = tuple_to_str(verification_window)
            # extract dict for specific window only
            result_binned_window = select_key_at_level(result_binned, 2, window_str)
            print("\n\n\n result_binned_window = ", result_binned_window)
            pprint(result_binned_window)
            panel_portrait_bss_auc(result_binned_window, verification_window, **vars(cfg))

    # bar plot for BSS, RPSS, AUC in window
    if case_cfg['plot_bar_bss_rpss_auc']:
        #panel_bar_bss_rpss_auc(result_overall, **case_cfg)
        #panel_bar_bss_rpss_auc(result_overall, **vars(cfg))
        for verification_window in cfg.verification_window_list:
            #if verification_window[0] != 1: # RPSS requires integration from 1 to end of window
            #    continue
            window_str = tuple_to_str(verification_window)
            result_overall_window = select_key_at_level(result_overall, 2, window_str)
            print("\n\n\n result_overall_window = ", result_overall_window)
            #pprint(result_overall_window)
            panel_bar_bss_rpss_auc(result_overall_window, verification_window, **vars(cfg))

#    # make spatial metrics plot --note it works only for whole country region, not subregion
#    if case_cfg['plot_spatial_far_mr_mae']:
#        ens_spatial_far_mr_mae_map()

# ------------------------------------------------------------------------------
if __name__ == "__main__":
    skill_score_in_bins()
