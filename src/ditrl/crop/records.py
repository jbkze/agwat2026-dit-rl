"""The records of a batch of seasons, read from started models of the fork.

    site     one record for every season of a batch: the soil profile (one value per compartment),
             the soil, the curve numbers of the field, irrigation and the sub-steps of evaporation
    crop     one record per season: the crop parameters of the daily step, by their AquaCrop names,
             and values the processes would otherwise compute every day from them
    state    one record per season: the model state, by the fork's names
    scratch  one record per season: the root zone kept from one day to the next, and a buffer

`season_arrays` adds what else differs between the seasons of a batch: the weather, the calendar,
the CO2 concentrations and the output tables. Besides ditrl.crop.fork, this is the only module
that reads the fork's objects, and it reads only a started model. `check` refuses a model outside
the setup that the daily step supports.
"""

from __future__ import annotations

import numpy as np

from ditrl.crop.processes.roots import root_constants
from ditrl.crop.processes.root_zone import root_zone_fields
from ditrl.crop.processes.runoff import compartment_weights, curve_number
from ditrl.crop.processes.water_stress import stress_constants

F8, I8, B1 = np.float64, np.int64, np.bool_
DEPTH_SET_BY_CALLER = 5  # the only irrigation method supported
NO_WATER_TABLE = 0

# The crop parameters the processes read, with the types they compute with.
CROP_FIELDS = (
    # development, in calendar days after planting
    ("Emergence", F8), ("Canopy10Pct", F8), ("MaxCanopy", F8), ("CanopyDevEnd", F8),
    ("Senescence", F8), ("Maturity", F8), ("MaxRooting", F8), ("MaxCanopyCD", I8),
    ("CanopyDevEndCD", I8), ("HIstartCD", F8), ("FloweringCD", F8), ("YldFormCD", F8),
    ("HIendCD", F8),
    # temperature: growing degree days, and the stress on pollination and transpiration
    ("GDDmethod", I8), ("Tbase", F8), ("Tupp", F8), ("PolHeatStress", I8), ("Tmax_lo", F8),
    ("Tmax_up", F8), ("PolColdStress", I8), ("Tmin_lo", F8), ("Tmin_up", F8), ("fshape_b", F8),
    ("TrColdStress", I8), ("GDD_lo", F8), ("GDD_up", F8),
    # germination and roots
    ("GermThr", F8), ("PlantMethod", F8), ("Zmin", F8), ("Zmax", F8), ("fshape_ex", F8),
    ("SxTop", F8), ("SxBot", F8),
    # canopy
    ("CC0", F8), ("CCx", F8), ("CGC", F8), ("CDC", F8), ("CCmin", F8),
    # water stress on expansion, stomata, senescence and pollination; aeration stress
    ("p_up", F8, (4,)), ("p_lo", F8, (4,)), ("fshape_w", F8, (4,)), ("beta", F8), ("Aer", F8),
    ("LagAer", I8),
    # transpiration, biomass and yield
    ("Kcb", F8), ("fage", F8), ("a_Tr", F8), ("WP", F8), ("WPy", F8), ("fCO2", F8),
    ("Determinant", F8), ("HIini", F8), ("HI0", F8), ("HIGC", F8), ("tLinSwitch", I8),
    ("dHILinear", F8), ("dHI_pre", F8), ("dHI0", F8), ("a_HI", F8), ("b_HI", F8), ("exc", F8),
    ("YldWC", F8),
)
# Values computed once from crop and profile parameters (stress_constants, root_constants).
DERIVED_FIELDS = (
    ("log_p_up", F8, (4,)), ("log_p_lo", F8, (4,)), ("exp_fshape_w", F8, (4,)),
    ("root_z_ini", F8), ("root_t0", F8), ("root_exponent", F8), ("root_exp_fshape_ex", F8),
    ("root_n_layer", I8), ("root_layer", I8), ("root_z_soil", F8), ("root_comp", I8),
)

# Fields of the site record: (name, name in the fork, type), from the soil profile (one value per
# compartment), the soil and the irrigation management.
PROFILE_FIELDS = (("dz", "dz", F8), ("layer", "Layer", I8), ("th_fc", "th_fc", F8),
                  ("th_s", "th_s", F8), ("th_wp", "th_wp", F8), ("th_dry", "th_dry", F8),
                  ("ksat", "Ksat", F8), ("tau", "tau", F8), ("penetrability", "Penetrability", F8))
SOIL_FIELDS = (("z_top", "z_top", F8), ("n_comp", "nComp", I8), ("z_cn", "z_cn", F8),
               ("z_germ", "z_germ", F8), ("evap_z_min", "evap_z_min", F8),
               ("evap_z_max", "evap_z_max", F8), ("rew", "rew", F8), ("kex", "kex", F8),
               ("fwcc", "fwcc", F8), ("f_wrel_exp", "f_wrel_exp", F8), ("f_evap", "f_evap", F8))
IRRIGATION_FIELDS = (("app_eff", "AppEff", F8), ("max_irr", "MaxIrr", F8),
                     ("max_irr_season", "MaxIrrSeason", F8), ("wet_surf", "WetSurf", F8))

# State fields that hold flags, and fields the processes need as integers. Every other number of
# the state is a float, also where the fork starts it as the integer 0.
BOOL_FIELDS = ("crop_dead", "crop_mature", "germination", "growing_season", "harvest_flag",
               "pre_adj", "premat_senes", "protected_seed", "stage2", "yield_form")
INT_FIELDS = ("dap", "delayed_cds", "day_submerged", "age_days", "age_days_ns", "aer_days",
              "growth_stage", "time_step_counter")
EXTRA_FIELDS = ("dzsum",)  # the season's cumulative depths of the profile (processes.runoff)


def _exact_copy(record, key, value) -> None:
    """Store `value` in the record field and refuse a value the field type would change."""
    record[key] = value
    if not np.array_equal(np.asarray(record[key], np.float64), np.asarray(value, np.float64)):
        raise ValueError(f"field {key}: {value!r} does not fit its type {record[key].dtype}")


def _record(fields: list, values: dict) -> np.ndarray:
    """A record (in an array of length 1) with the given fields, each set exactly to its value."""
    record = np.zeros(1, fields)
    for field in fields:
        _exact_copy(record[0], field[0], values[field[0]])
    return record


def site_record(model) -> np.ndarray:
    """The site of a started model as one record (in an array of length 1).

    The compiled code passes arrays from Python with reference counting each time they are passed
    on, while views of a record's fields need none, so the profile is one record with the site's
    numbers. The curve numbers of the field in the season and in the fallow period and the
    weighting factor of each compartment replace the soil's curve number and the field's change
    of it."""
    p = model._param_struct
    soil, prof, irr = p.Soil, p.Soil.Profile, p.IrrMngt
    n = len(prof.dz)
    fields = [(name, dtype, (n,)) for name, _, dtype in PROFILE_FIELDS]
    values = {name: getattr(prof, fork) for name, fork, _ in PROFILE_FIELDS}
    fields += [("cn_weights", F8, (n,))]
    values["cn_weights"] = compartment_weights(prof.dzsum, float(soil.z_cn))
    fields += [(name, dtype) for name, _, dtype in SOIL_FIELDS]
    values.update({name: getattr(soil, fork) for name, fork, _ in SOIL_FIELDS})
    fields += [("adj_cn", B1)]
    values["adj_cn"] = soil.adj_cn == 1
    for prefix, fm in (("", p.FieldMngt), ("fallow_", p.FallowFieldMngt)):
        cn, cn_bot, cn_top = curve_number(float(soil.cn), float(fm.curve_number_adj_pct))
        fields += [(prefix + "cn", F8), (prefix + "cn_bot", F8), (prefix + "cn_top", F8)]
        values.update({prefix + "cn": cn, prefix + "cn_bot": cn_bot, prefix + "cn_top": cn_top})
    fields += [(name, dtype) for name, _, dtype in IRRIGATION_FIELDS]
    values.update({name: getattr(irr, fork) for name, fork, _ in IRRIGATION_FIELDS})
    fields += [("evap_time_steps", I8)]
    values["evap_time_steps"] = model._clock_struct.evap_time_steps
    return _record(fields, values)


def crop_record(model) -> np.ndarray:
    """The crop parameters of a started model, with the values computed once from them, as one
    record (in an array of length 1)."""
    crop = model._param_struct.Seasonal_Crop_List[model._clock_struct.season_counter]
    prof = model._param_struct.Soil.Profile
    values = {name: getattr(crop, name) for name, *_ in CROP_FIELDS}
    values["log_p_up"], values["log_p_lo"], values["exp_fshape_w"] = stress_constants(
        np.asarray(crop.p_up, F8), np.asarray(crop.p_lo, F8), np.asarray(crop.fshape_w, F8))
    (values["root_z_ini"], values["root_t0"], values["root_exponent"],
     values["root_exp_fshape_ex"], values["root_n_layer"], values["root_layer"],
     values["root_z_soil"], values["root_comp"]) = root_constants(
        float(crop.Zmin), float(crop.PctZmin), float(crop.Emergence), float(crop.fshape_r),
        float(crop.fshape_ex), prof.Layer, prof.dz)
    return _record(list(CROP_FIELDS + DERIVED_FIELDS), values)


def state_dtype(model) -> np.dtype:
    """The state of a started model as a record type: the fork's fields and EXTRA_FIELDS."""
    fields = []
    for key, value in vars(model._init_cond).items():
        if value is None:
            continue
        if isinstance(value, np.ndarray):
            fields.append((key, F8, value.shape))
        elif key in BOOL_FIELDS:
            fields.append((key, B1))
        elif key in INT_FIELDS:
            fields.append((key, I8))
        else:
            fields.append((key, F8))
    fields.append(("dzsum", F8, model._param_struct.Soil.Profile.dzsum.shape))
    return np.dtype(fields)


def state_record(model, dtype: np.dtype) -> np.ndarray:
    """The state of a started model (in an array of length 1)."""
    state = np.zeros(1, dtype)
    for key, value in vars(model._init_cond).items():
        if value is not None:
            _exact_copy(state[0], key, value)
    state[0]["dzsum"] = model._param_struct.Soil.Profile.dzsum
    return state


def scratch(n_seasons: int, n_comp: int) -> np.ndarray:
    """One scratch record per season: the root zone kept from one day to the next (marked as not
    computed yet), and the buffer of the flux out of each compartment that drainage fills and
    infiltration changes."""
    records = np.zeros(n_seasons, root_zone_fields(n_comp) + [("flux_out", F8, (n_comp,))])
    records["rz_depth"] = -1.0
    return records


def check(model, site: np.ndarray, first_site: np.ndarray, first_steps: int) -> None:
    """Refuse a model outside the supported setup, or one whose site (`site`, from site_record)
    or length of the simulation period differs from the first season's of the batch."""
    p, clock = model._param_struct, model._clock_struct
    crop = p.Seasonal_Crop_List[clock.season_counter]
    refusals = {
        "a water table": p.water_table != NO_WATER_TABLE,
        "an irrigation method other than 5 (depth set by the caller)":
            p.IrrMngt.irrigation_method != DEPTH_SET_BY_CALLER,
        "more than one season, or a season that does not start at planting":
            clock.n_seasons != 1 or clock.sim_off_season or clock.season_counter != 0,
        "bunds, mulches or inhibited runoff": any(
            fm.bunds or fm.mulches or fm.sr_inhb for fm in (p.FieldMngt, p.FallowFieldMngt)),
        "a crop calendar in growing degree days (CalendarType 2)": crop.CalendarType != 1,
        "a crop other than a fruit or grain crop (CropType 3)": crop.CropType != 3,
        "ETadj other than 1": crop.ETadj != 1,
        "temperature stress switches other than 0 or 1": any(
            getattr(crop, name) not in (0, 1)
            for name in ("PolHeatStress", "PolColdStress", "TrColdStress")),
    }
    unsupported = [what for what, refused in refusals.items() if refused]
    if unsupported:
        raise ValueError(f"the compiled crop model does not support {'; '.join(unsupported)}")
    if site.tobytes() != first_site.tobytes():
        raise ValueError("all seasons of a batch need the same site (soil, field, irrigation)")
    if len(clock.time_span) != first_steps:
        raise ValueError("all seasons of a batch need simulation periods of equal length")


OUTPUT_TABLES = ("water_storage", "water_flux", "crop_growth", "water_stress")
OUTPUT_COLUMNS = (15, 16, 17, 8)  # columns of the fork's daily tables, for 12 compartments
FINAL_COLUMNS = ("dry_yield", "fresh_yield", "yield_potential", "irrigation", "harvest_step")


def season_arrays(model, dtype: np.dtype) -> dict[str, np.ndarray]:
    """Everything that differs between seasons, for one started model, each array with a leading
    dimension of 1: state (of record type `dtype`), crop, weather, the calendar of the season, the
    CO2 concentrations and the output rows so far."""
    clock = model._clock_struct
    span = clock.time_span
    steps = len(span) - 1
    planting, harvest = clock.planting_dates[0], clock.harvest_dates[0]
    co2 = model._param_struct.CO2
    arrays = {
        "state": state_record(model, dtype),
        "crop": crop_record(model),
        # all days of the simulation period, so that a forecast may look past the last step
        "weather": np.ascontiguousarray(model._weather[:len(span), :4], dtype=F8)[None],
        "day_of_month": np.asarray(span.day[:steps], F8)[None],
        "month": np.asarray(span.month[:steps], F8)[None],
        "in_window": np.asarray((planting <= span[:-1]) & (span[:-1] <= harvest))[None],
        "harvest_today": np.asarray(span[1:] == harvest)[None],
        "last_day": np.asarray(span[1:] >= clock.simulation_end_date)[None],
        "t_now": np.array([clock.time_step_counter], I8),
        "finished": np.array([clock.model_is_finished]),
        "co2": np.array([[co2.current_concentration, co2.ref_concentration]]),
        "final": np.full((1, len(FINAL_COLUMNS)), np.nan),
    }
    for name in OUTPUT_TABLES:
        arrays[name] = np.asarray(getattr(model._outputs, name), float)[None, :steps]
    # the water fluxes of the last simulated day, which observations and rewards read
    t = clock.time_step_counter
    arrays["last_flux"] = (arrays["water_flux"][:, t - 1].copy() if t > 0
                           else np.zeros_like(arrays["water_flux"][:, 0]))
    return arrays
