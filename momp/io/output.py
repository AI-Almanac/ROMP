import json
import os
from importlib.metadata import version
import numpy as np
import pandas as pd
import xarray as xr
import pickle
from momp.stats.bins import get_target_bins
from momp.utils.printing import tuple_to_str
from momp.stats.onset_rule import resolve_rule

#def file_path(directory, filename):
#    """Join directory and filename into a full path."""
#    return Path(directory) / filename


def format_score_results(score_results):
    """Build overall and binned skill score dicts without writing files."""
    bs = score_results.get('BS') or {}
    bs_ref = score_results.get('BS_ref') or {}
    rps = score_results.get('RPS') or {}
    rps_ref = score_results.get('RPS_ref') or {}
    auc = score_results.get('AUC') or {}
    auc_ref = score_results.get('AUC_ref') or {}
    skill = score_results.get('skill_results') or {}

    overall_scores_nested = {
        'Fair_Brier_Score': bs.get('fair_brier_score', np.nan),
        'Fair_Brier_Skill_Score': skill.get('fair_brier_skill_score', np.nan),
        'Fair_RPS': rps.get('fair_rps', np.nan),
        'Fair_RPS_Skill_Score': skill.get('fair_rps_skill_score', np.nan),
        'AUC': auc.get('auc', np.nan),
        'AUC_ref': auc_ref.get('auc', np.nan),
        'Fair_Brier_Score_Climatology': bs_ref.get('fair_brier_score', np.nan),
        'Fair_RPS_Climatology': rps_ref.get('fair_rps', np.nan),
    }

    if bs and bs_ref:
        target_bins = get_target_bins(bs, bs_ref)
    elif bs:
        target_bins = get_target_bins(bs, bs)
    else:
        target_bins = []
    clean_bins = [b.replace("Days ", "") for b in target_bins]

    bin_bss = skill.get('bin_fair_brier_skill_scores') or {}
    bin_auc = auc.get('bin_auc_scores') or {}
    bin_auc_ref = auc_ref.get('bin_auc_scores') or {}
    bin_bs = bs.get('bin_fair_brier_scores') or {}
    bin_bs_ref = bs_ref.get('bin_fair_brier_scores') or {}

    binned_data = {
        'Bin': target_bins,
        'clean_bins': clean_bins,
        'Fair_Brier_Skill_Score': [bin_bss.get(bin_name, np.nan) for bin_name in target_bins],
        'AUC': [bin_auc.get(bin_name, np.nan) for bin_name in target_bins],
        'AUC_ref': [bin_auc_ref.get(bin_name, np.nan) for bin_name in target_bins],
        'Fair_Brier_Score_Forecast': [bin_bs.get(bin_name, np.nan) for bin_name in target_bins],
        'Fair_Brier_Score_Climatology': [bin_bs_ref.get(bin_name, np.nan) for bin_name in target_bins],
    }

    return binned_data, overall_scores_nested


def save_score_results(score_results, *, model, verification_window, dir_out, **kwargs):
    """Save overall and binned skill scores to CSV files."""
    binned_data, overall_scores_nested = format_score_results(score_results)

    os.makedirs(dir_out, exist_ok=True)
    overall_df = pd.DataFrame([overall_scores_nested])

    window_str = tuple_to_str(verification_window)
    overall_filename = os.path.join(dir_out, f'overall_skill_scores_{model}_{window_str}.csv')
    overall_df.to_csv(overall_filename, index=False)
    print(f"Saved overall scores to '{overall_filename}'")
    print(overall_df)

    binned_df = pd.DataFrame(binned_data)
    binned_filename = os.path.join(dir_out, f'binned_skill_scores_{model}_{window_str}.csv')
    binned_df.to_csv(binned_filename, index=False)
    print(f"Saved binned scores to '{binned_filename}'")
    print(binned_df)

    return binned_data, overall_scores_nested


def save_reliability_results(reliability_df, *, model, verification_window, dir_out, **kwargs):
    """Save reliability calibration table to CSV."""
    os.makedirs(dir_out, exist_ok=True)
    window_str = tuple_to_str(verification_window)
    reliability_filename = os.path.join(dir_out, f'reliability_{model}_{window_str}.csv')
    reliability_df.to_csv(reliability_filename, index=False)
    print(f"Saved reliability table to '{reliability_filename}'")
    return reliability_filename


def save_run_metadata(cfg_dict, *, dir_out, **kwargs):
    """Write run provenance metadata JSON for a model evaluation."""
    os.makedirs(dir_out, exist_ok=True)
    model = cfg_dict["model"]
    probabilistic = bool(cfg_dict.get("probabilistic", False))
    rule = resolve_rule(
        cfg_dict.get("onset_rule"),
        cfg_dict.get("onset_rule_params"),
        **{k: cfg_dict.get(k) for k in ("wet_init", "wet_spell", "dry_spell", "dry_extent")},
    )
    metadata = {
        "model": model,
        "probabilistic": probabilistic,
        "onset_rule": rule.name,
        "onset_rule_params": rule.params(),
        "onset_rule_fingerprint": rule.fingerprint(),
        "momp_version": version("momp"),
        "onset_percentage_threshold": (
            cfg_dict.get("onset_percentage_threshold") if probabilistic else None
        ),
    }
    out_path = os.path.join(dir_out, f"run_metadata_{model}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, sort_keys=True, default=str)
    print(f"Saved run metadata to '{out_path}'")
    return out_path



def save_ref_score_results(results, filename):
                           #*, model, verification_window, max_forecast_day, dir_out, **kwargs):

    to_save = {
    "climatology_obs_df": results["climatology_obs_df"],
    "brier_ref": results["BS_ref"],
    "rps_ref": results["RPS_ref"],
    "auc_ref": results["AUC_ref"],
    }
    
    #filename = f'ref_scores_{model}_{tuple_to_str(verification_window)}window_{max_forecast_day}day.csv'
    #filename = os.path.join(dir_out, filename)

    with open(f"{filename}.pkl", "wb") as f:
        pickle.dump(to_save, f)
    


def load_ref_score_results(ref_score_file, results_dict):

#if ref_score_file.exists():
    with ref_score_file.open("rb") as f:
        loaded_results = pickle.load(f)

    results_dict.update(loaded_results)

    return results_dict
    


def save_metrics_to_netcdf(spatial_metrics, attrs_dict, desc_dict=None, fname='spatial_metrics',
                           allowed_attrs=None):
    """
    Create an xarray Dataset from spatial_metrics, attach global attributes,
    and save to a NetCDF file.

    Parameters
    ----------
    spatial_metrics : dict
        Dictionary of data variables for xr.Dataset
    attrs_dict : dict
        Global attributes (values may be str, int, float, bool, list, tuple)
    fout : str
        Output NetCDF file path
    """
    if allowed_attrs is None:
        allowed_attrs = ['model', 'years', 'tolerance_days', 'verification_window',
                         'max_forecast_day', 'mok']
        if attrs_dict.get('probabilistic'):
            allowed_attrs.append('onset_percentage_threshold')

    ds = xr.Dataset(spatial_metrics)

    os.makedirs(attrs_dict['dir_out'], exist_ok=True)
    fout = os.path.join(attrs_dict['dir_out'], "{}_{}.nc")
    fout = fout.format(fname, attrs_dict.get('case_name', 'missing_case_name'))

    #allowed_attrs = ['model', 'years', 'tolerance_days', 'verification_window', 'max_forecast_day', 'mok']

    # Normalize attributes for NetCDF compatibility
    clean_attrs = {}

    #for key, val in attrs_dict.items():
    for key in allowed_attrs:

        try:
            val = attrs_dict.get(key, None)
        except:
            val = attrs_dict.get(key, "")

        if isinstance(val, (list, tuple)):
            clean_attrs[key] = ','.join(map(str, val))
        elif isinstance(val, bool):
            clean_attrs[key] = int(val)
        elif val is None:
            clean_attrs[key] = str(val)
        else:
            clean_attrs[key] = val

    ds.attrs.update(clean_attrs)
    ds.attrs.update(onset_rule_attrs(attrs_dict))

    if desc_dict is not None:
        ds.attrs.update(desc_dict)

    ds.to_netcdf(fout)

    print(f"{fname} saved to: {fout}")



def onset_rule_attrs(cfg):
    """Identify the onset definition that produced a result, so it can be checked downstream."""
    rule = resolve_rule(
        cfg.get("onset_rule"),
        cfg.get("onset_rule_params"),
        **{k: cfg.get(k) for k in ("wet_init", "wet_spell", "dry_spell", "dry_extent")},
    )
    return {
        "onset_rule": rule.name,
        "onset_rule_params": json.dumps(rule.params(), sort_keys=True, default=str),
        "onset_rule_fingerprint": rule.fingerprint(),
        "momp_version": version("momp"),
    }



def set_nested(result_dict, keys, value):
    """build nested dictionaries on the fly based on combi, dynamic-nesting"""
    d = result_dict
    for key in keys[:-1]:
        d = d.setdefault(key, {})
    d[keys[-1]] = value
    return result_dict



def analyze_nested_dict(d):
    """ inquire number of dimension and dimension names of a nested dict"""
    depth = dict_depth(d)
    dims = dict_dims(d)
    return depth, dims


def nested_dict_to_array(nested_dict, metric_key):
    """
    Convert a 2-level nested dict to a 2D NumPy array based on the first two levels.

    Parameters
    ----------
    nested_dict : dict
        Nested dictionary with at least two levels.
        Example: results[model][window]['mae']
    metric_key : str
        The key at the leaf level to extract (e.g., 'mae').

    Returns
    -------
    arr : np.ndarray
        2D array with shape (num_top_keys, num_second_keys)
    row_labels : list
        List of top-level keys (rows)
    col_labels : list
        List of second-level keys (columns)
    """
    # Top-level keys → rows
    row_labels = list(nested_dict.keys())

    # Second-level keys → columns (assume all rows share same keys)
    first_row = nested_dict[row_labels[0]]
    col_labels = list(first_row.keys())

    # Initialize array
    arr = np.full((len(row_labels), len(col_labels)), np.nan)

    # Fill array with metric values
    for i, rkey in enumerate(row_labels):
        for j, ckey in enumerate(col_labels):
            # Safely get the value (default to np.nan if missing)
            #arr[i, j] = nested_dict.get(rkey, {}).get(ckey, {}).get(metric_key, np.nan)
            da = nested_dict.get(rkey, {}).get(ckey, {}).get(metric_key, np.nan)
            arr[i,j] = da.mean()

    return arr, row_labels, col_labels

