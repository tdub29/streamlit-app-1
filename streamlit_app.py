# =========================
#   IMPORTS (FULL SET)
# =========================
import os
import sys
import subprocess
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64tz_dtype
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle, Polygon, Ellipse, Arc  # used in plotting functions
from tqdm import tqdm
import streamlit as st
import joblib

# Ensure scikit-learn available for joblib models that depend on it
try:
    import sklearn  # noqa
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "scikit-learn"])
    import sklearn  # noqa


# =========================
#     DATA SOURCE PATHS
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RAW_BASE_URL = "https://raw.githubusercontent.com/tdub29/streamlit-app-1/refs/heads/main/data/raw"

TRACKMAN_URL = f"{RAW_BASE_URL}/usd_baseball_TM_master_file.csv"
ARM_ANGLE_URL = f"{RAW_BASE_URL}/armangle_final_fall_usd.csv"

WHIFF_MODEL_PATH = os.path.join(MODELS_DIR, "whiff_model_grouped_training.joblib")

# Local copy first (works offline and in tests); PITCHER_APP_DATA overrides; URL last.
LOCAL_TRACKMAN = os.path.join(DATA_DIR, "usd_baseball_TM_master_file.csv")
DATA_PATH = os.environ.get("PITCHER_APP_DATA") or (
    LOCAL_TRACKMAN if os.path.exists(LOCAL_TRACKMAN) else TRACKMAN_URL)
LOCAL_ARM_ANGLE = os.path.join(DATA_DIR, "armangle_final_fall_usd.csv")

import pitch_model  # noqa: E402  (pitch classifier + Stuff+ scoring)
import monitoring  # noqa: E402  (loaded file vs training data)
import candidate_models  # noqa: E402  (xWhiff b2, location b, copy and the switches; SERVING.md)
from pitch_model import MIN_STUFF_N  # noqa: E402
# Display switches (SERVING.md). Off, every live name, value and layout shows as on main 2916c01.
STUFF = candidate_models.stuff_names()  # the grade's names: the live ones, or "Stuff+" (label switch)
BLANK_UNDER_N = MIN_STUFF_N if candidate_models.enabled(candidate_models.BLANK_SWITCH) else 0  # 0 blanks nothing
REVIEW_DISPLAY = candidate_models.enabled(candidate_models.DISPLAY_SWITCH)


# =========================
#    SHARED UTILITIES
# =========================

def normalize_pitch(raw: str) -> str:
    """Map arbitrary pitch labels into canonical buckets used across the app."""
    if not isinstance(raw, str):
        return "undefined"

    token = raw.strip().lower().replace("-", "").replace(" ", "")
    aliases = {
        # Fastballs
        "fourseam": "fastball",
        "fourseamfastball": "fastball",
        "fastball": "fastball",
        "ff": "fastball",
        "fa": "fastball",
        "ridingfastball": "fastball",
        # Sinkers / two-seamers
        "sinker": "sinker",
        "si": "sinker",
        "twoseam": "sinker",
        "2s": "sinker",
        "ts": "sinker",
        # Cutter
        "cutter": "cutter",
        "fc": "cutter",
        # Sliders
        "slider": "slider",
        "sl": "slider",
        "gyroslider": "slider",
        "twoplaneslider": "slider",
        "sweeper": "slider",
        # Curveballs
        "curve": "curveball",
        "curveball": "curveball",
        "cb": "curveball",
        "knucklecurve": "curveball",
        "kc": "curveball",
        "slurve": "curveball",
        "slowcurve": "curveball",
        # Changeups
        "change": "changeup",
        "changeup": "changeup",
        "ch": "changeup",
        "movementbasedchangeup": "changeup",
        "velobasedchangeup": "changeup",
        # Splitters
        "splitter": "splitter",
        "sp": "splitter",
        "splitchange": "splitter",
        # Knuckleball
        "knuckleball": "knuckleball",
        "kn": "knuckleball",
        # Everything else
        "other": "other",
        "unknown": "undefined",
        "undefined": "undefined",
    }
    return aliases.get(token, "undefined")


def process_relheight(df: pd.DataFrame) -> pd.DataFrame:
    """Team-supplied adjustment to smooth TrackMan release height readings."""

    excluded_pitchers = {"Bunnell, Jack"}

    overall = (
        df.groupby("Pitcher")["Relheight"]
        .mean()
        .rename("player_overall_avg_relheight")
        .reset_index()
    )

    df_non_excluded = df[~df["Pitcher"].isin(excluded_pitchers)].copy()
    per_day = (
        df_non_excluded.groupby(["Pitcher", "Date"])["Relheight"]
        .mean()
        .rename("player_date_avg_relheight")
        .reset_index()
    )

    diffs = per_day.merge(overall, on="Pitcher", how="left")
    diffs["diff_relheight"] = (
        diffs["player_overall_avg_relheight"] - diffs["player_date_avg_relheight"]
    )

    avg_diff = (
        diffs.groupby("Date")["diff_relheight"]
        .mean()
        .rename("avg_diff_relheight")
        .reset_index()
    )

    df = df.merge(avg_diff, on="Date", how="left")
    df.rename(columns={"Relheight": "relheight_uncleaned"}, inplace=True)
    df["avg_diff_relheight"] = df["avg_diff_relheight"].fillna(0)
    df["Relheight"] = df["relheight_uncleaned"] + df["avg_diff_relheight"]
    df["Relheight"] = df["Relheight"].fillna(df["relheight_uncleaned"])
    return df


def convert_tilt_to_float(tilt_value: str | float | int) -> float:
    """Convert HH:MM tilt strings into decimal clock values (e.g., 1:45 → 1.75)."""

    if isinstance(tilt_value, (int, float)):
        return float(tilt_value)
    if isinstance(tilt_value, str) and ":" in tilt_value:
        try:
            hours, minutes = tilt_value.split(":")
            return float(hours) + float(minutes) / 60
        except ValueError:
            return np.nan
    return np.nan


@st.cache_resource
def load_models():
    """Load each model once per server process."""
    return {
        "classifier": joblib.load(os.path.join(MODELS_DIR, pitch_model.CLASSIFIER_FILE)),
        "stuff": joblib.load(os.path.join(MODELS_DIR, pitch_model.STUFF_FILE)),
        "whiff": joblib.load(WHIFF_MODEL_PATH),
        "rv": joblib.load(os.path.join(MODELS_DIR, "rv_with_plateloc.joblib")),
        **({"whiff_b2": candidate_models.load("whiff"), "rv_b": candidate_models.load("rv")}
           if candidate_models.enabled() else {}),
    }


@st.cache_data(show_spinner="Loading and scoring TrackMan data")
def build_frame(path: str) -> pd.DataFrame:
    """Read TrackMan, score pitch type + Stuff+, derive flags. Cached per path."""
    # =========================
    #      LOAD BASE DATA
    # =========================
    df = pd.read_csv(path)

    # Tag source and dedupe
    df["Source"] = "Preseason"
    if "Pitchuid" in df.columns:
        df.drop_duplicates(subset=["Pitchuid"], inplace=True)
    elif "PitchUID" in df.columns:
        df.drop_duplicates(subset=["PitchUID"], inplace=True)

    # Normalize headers so downstream code can rely on TitleCase columns like:
    # 'Platelocside','Platelocheight','Relspeed','Spinrate', etc.
    df.columns = [col.strip().capitalize() for col in df.columns]
    df = df.loc[:, ~df.columns.duplicated()].copy()

    # Ensure Pitcherabbrevname exists and is filled
    if "Pitcherabbrevname" not in df.columns:
        df["Pitcherabbrevname"] = df.get("Pitcher", "")
    else:
        df["Pitcherabbrevname"] = df["Pitcherabbrevname"].fillna(df.get("Pitcher", ""))

    # Clean spaces and ensure string type
    df["Pitcherabbrevname"] = df["Pitcherabbrevname"].astype(str).str.strip()

    # Smooth release heights if requested
    if {"Relheight", "Pitcher", "Date"}.issubset(df.columns):
        df = process_relheight(df)

    # Create swing/contact/whiff flags consistent with the historical app logic
    exit_speed = pd.to_numeric(df.get("Exitspeed"), errors="coerce")
    pitch_call = df.get("Pitchcall", pd.Series("", index=df.index)).astype(str)
    df["Swing"] = (
        (exit_speed > 0)
        | pitch_call.str.contains("swing", case=False, na=False)
        | pitch_call.str.contains("foul", case=False, na=False)
    )
    df["Contact"] = np.where(exit_speed > 0, "Yes", "No")
    df["Whiff"] = df["Swing"] & (df["Contact"].str.lower() == "no")

    if {"Balls", "Strikes"}.issubset(df.columns):
        df["Count"] = df["Balls"].astype(str) + "-" + df["Strikes"].astype(str)

    # =========================
    #   ENRICH TRACKMAN DATA
    # =========================
    try:
        armangle_df = pd.read_csv(LOCAL_ARM_ANGLE if os.path.exists(LOCAL_ARM_ANGLE) else ARM_ANGLE_URL)
        if "Pitcher" in df.columns:
            df = df.merge(armangle_df[["Pitcher", "armangle_prediction"]], on="Pitcher", how="left")
    except Exception:  # arm angle is optional enrichment
        df["armangle_prediction"] = np.nan

    if "Date" in df.columns:
        date_series = df["Date"]
        parsed_dates = pd.to_datetime(date_series, format="%Y-%m-%d", errors="coerce")

        # Try additional common formats for entries that did not parse initially
        fallback_formats = ["%m/%d/%Y", "%m-%d-%Y", "%Y/%m/%d"]
        for fmt in fallback_formats:
            mask = parsed_dates.isna() & date_series.notna()
            if not mask.any():
                break
            fallback_parsed = pd.to_datetime(
                date_series.loc[mask], format=fmt, errors="coerce"
            )
            if is_datetime64tz_dtype(fallback_parsed):
                fallback_parsed = fallback_parsed.dt.tz_localize(None)
            parsed_dates.loc[mask] = fallback_parsed

        # Final fallback: let pandas attempt to infer any remaining formats
        mask = parsed_dates.isna() & date_series.notna()
        if mask.any():
            inferred = pd.to_datetime(date_series.loc[mask], errors="coerce", utc=True)
            if is_datetime64tz_dtype(inferred):
                inferred = inferred.dt.tz_localize(None)
            parsed_dates.loc[mask] = inferred

        df["Date"] = parsed_dates.dt.date

    if "Batterside" in df.columns:
        df["Batterside"] = df["Batterside"].replace({"R": "Right", "L": "Left"})

    if "Pitcherthrows" in df.columns:
        df["Pitcherthrows"] = df["Pitcherthrows"].replace({"R": "Right", "L": "Left"})
    elif "Pitcherhand" in df.columns:
        df["Pitcherthrows"] = df["Pitcherhand"].map({"R": "Right", "L": "Left"})

    if "Tilt" in df.columns:
        df["Tilt_float"] = df["Tilt"].apply(convert_tilt_to_float)


    # --- Pitch types come from the pitch classifier (pitch_model), not AutoPitchType ---
    models = load_models()
    if "Pitcherthrows" not in df.columns:
        df["Pitcherthrows"] = np.nan
    # Both models trained on raw release height, so score before the team height adjustment.
    raw_df = df.assign(Relheight=df["relheight_uncleaned"]) if "relheight_uncleaned" in df.columns else df
    cls = pitch_model.classify(raw_df, models["classifier"])
    for col in cls.columns:
        df[col] = cls[col].values
    # Fastball reference from the highest-probability class's shapes; each pitch graded as its shown shape.
    ref = df["Pitch_shape_ref"]
    df["Stuff_plus"] = pitch_model.stuff_plus(raw_df, ref, models["stuff"], df["Pitch_shape"]).values
    df["xRV_100"] = 100 * pitch_model.stuff_runs(raw_df, ref, models["stuff"], df["Pitch_shape"])[0].values
    # Low-confidence pitches are also graded as their runner-up type (second under the decision rule).
    alt = df["Pitch_shape_2"].where(df["Low_confidence"].astype(bool))
    df["Stuff_plus_2"] = pitch_model.stuff_plus(raw_df, ref, models["stuff"], alt).values
    df["xRV_100_2"] = 100 * pitch_model.stuff_runs(raw_df, ref, models["stuff"], alt)[0].values
    try:
        wf = pitch_model.stuff_features(raw_df, ref, df["Pitch_shape"])
        feats = models["stuff"]["features"]
        okw = wf[feats].notna().all(1)
        df["xWhiff"] = np.nan
        df.loc[okw, "xWhiff"] = models["whiff"].predict(wf.loc[okw, feats])
    except Exception:  # xWhiff is optional; never block the page
        df["xWhiff"] = np.nan
    if "whiff_b2" in models:  # b2 on each pitch it can score, the shipped xWhiff on the rest; SERVING.md
        try:
            b2 = candidate_models.xwhiff(raw_df, ref, df["Pitch_shape"], models["whiff_b2"]).to_numpy(float)
            df["xWhiff"] = np.where(np.isfinite(b2), b2, df["xWhiff"].to_numpy(float))
        except Exception as exc:  # the shipped values stay
            warnings.warn(f"b2 xWhiff not served, shipped xWhiff kept: {type(exc).__name__}: {exc}")
    # The operator's tag stays as data for comparison, cleaned to the app vocabulary.
    df["Taggedpitchtype"] = df["Taggedpitchtype"].apply(normalize_pitch) if "Taggedpitchtype" in df.columns else "undefined"

    # =========================
    #  DERIVED FLAG COLUMNS
    # =========================

    # Helper accessors that gracefully handle missing columns
    def _get_numeric(col_name: str) -> pd.Series:
        if col_name not in df.columns:
            return pd.Series(0, index=df.index, dtype="float64")
        return pd.to_numeric(df[col_name], errors="coerce").fillna(0)


    def _get_str_lower(col_name: str) -> pd.Series:
        if col_name not in df.columns:
            return pd.Series("", index=df.index, dtype="object")
        return df[col_name].astype(str).str.lower()


    exit_speed = _get_numeric("Exitspeed")
    pitch_call = _get_str_lower("Pitchcall")
    plate_side = _get_numeric("Platelocside")
    plate_height = _get_numeric("Platelocheight")

    # Swing flag: Exit speed registered OR swing/foul descriptors in PitchCall
    swing_flag = (
        (exit_speed > 0)
        | pitch_call.str.contains("swing", na=False)
        | pitch_call.str.contains("foul", na=False)
    )

    # Contact outcome stored as "Yes"/"No" and reused for Whiff determination
    df["Contact"] = np.where(exit_speed > 0, "Yes", "No")
    existing_swing = df.get("Swing")
    if existing_swing is not None:
        df["Swing"] = existing_swing.fillna(False) | swing_flag
    else:
        df["Swing"] = swing_flag

    whiff_flag = swing_flag & (df["Contact"].str.lower() == "no")
    existing_whiff = df.get("Whiff")
    if existing_whiff is not None:
        df["Whiff"] = existing_whiff.fillna(False) | whiff_flag
    else:
        df["Whiff"] = whiff_flag

    # Strike definitions exclude bunts entirely
    strike_flag = pitch_call.str.contains("strike", na=False) | pitch_call.str.contains("foul", na=False)
    strike_flag &= ~pitch_call.str.contains("bunt", na=False)
    existing_strike = df.get("Strike")
    if existing_strike is not None:
        df["Strike"] = existing_strike.fillna(False) | strike_flag
    else:
        df["Strike"] = strike_flag

    # In-zone and Competitive Location flags
    df["Inzone"] = (
        (plate_side.between(-0.83, 0.83, inclusive="both"))
        & (plate_height.between(1.5, 3.5, inclusive="both"))
    )
    df["Comploc"] = (
        (plate_side.between(-1.15, 1.15, inclusive="both"))
        & (plate_height.between(1.1, 3.9, inclusive="both"))
    )

    # Ensure boolean dtype for downstream calculations
    for col in ["Swing", "Whiff", "Strike", "Inzone", "Comploc"]:
        df[col] = df[col].fillna(False).astype(bool)

    for col, default in (("Date", pd.NaT), ("Source", "Preseason"), ("Pitcherabbrevname", "Unknown")):
        if col not in df.columns:
            df[col] = default
    return df


try:
    df = build_frame(DATA_PATH)
except Exception as exc:  # unreadable or empty file: say so instead of a traceback
    st.error(f"Could not load TrackMan data from {DATA_PATH}: {exc}")
    st.stop()

# =========================
#   SIDEBAR FILTERS
# =========================
st.sidebar.header("Filter Options")

pitchers = df.get("Pitcherabbrevname", pd.Series(dtype="object")).dropna().unique().tolist()
pitchers = [p for p in pitchers if p != "Bunnell, Jack"]
pitchers.insert(0, "All Pitchers")
selected_pitcher = st.sidebar.selectbox("Select Pitcher", pitchers)

sources_available = df.get("Source", pd.Series(dtype="object")).dropna().unique().tolist()
selected_sources = st.sidebar.multiselect("Select Sources", sources_available, default=sources_available)

if selected_pitcher == "All Pitchers":
    dates_available = df[df["Source"].isin(selected_sources)]["Date"].dropna().unique().tolist()
else:
    dates_available = df[
        (df["Pitcherabbrevname"] == selected_pitcher) & (df["Source"].isin(selected_sources))
    ]["Date"].dropna().unique().tolist()

selected_dates = st.sidebar.multiselect("Select Dates", dates_available, default=dates_available)

# ============== FILTER THE MAIN DATAFRAME ACCORDINGLY ==============
filtered_data = df[df["Date"].isin(selected_dates) & df["Source"].isin(selected_sources)]
if selected_pitcher != "All Pitchers":
    filtered_data = filtered_data[filtered_data["Pitcherabbrevname"] == selected_pitcher]
filtered_data = filtered_data.copy()
if filtered_data.empty:
    st.info("No pitches match the selected pitcher, sources and dates.")
    st.stop()

# =========================
# Palette (keys match normalized labels)
# =========================
color_map = {
    "fastball": "#1f77b4",
    "sinker": "#8c564b",
    "cutter": "#9467bd",
    "slider": "#ff7f0e",
    "curveball": "#2ca02c",
    "changeup": "#d62728",
    "splitter": "#e377c2",
    "sweeper": "#ffbb78",
    "unclassified": "#c7c7c7",
    "knuckleball": "#7f7f7f",
    "other": "#bcbd22",
    "undefined": "#17becf"
}
valid_keys = set(color_map.keys())

# Re-normalize + clamp on the filtered slice (defensive and ensures palette alignment)
for col in ["Pitchtype", "Taggedpitchtype"]:
    if col not in filtered_data.columns:
        filtered_data[col] = "undefined"
    filtered_data[col] = filtered_data[col].where(filtered_data[col].isin(valid_keys), "undefined")

# Provide a global list some plots expect (e.g., polar legend code that references `pitch_types`)
pitch_types = sorted([pt for pt in filtered_data["Pitchtype"].dropna().unique() if pt in valid_keys])


# Function to create scatter plot for pitch locations
def plot_pitch_locations():
    # Define the color map for pitch types
    # color_map = {
    #     'fastball': '#1f77b4',   # Blue
    #     'twoseamfastball': '#1f77b4',  # Blue
    #     'slider': '#ff7f0e',     # Orange
    #     'curveball': '#2ca02c',  # Green
    #     'changeup': '#d62728',   # Red
    #     'cutter': '#9467bd',     # Purple
    #     'sinker': '#8c564b',     # Brown
    #     'splitter': '#e377c2',   # Pink
    #     'knuckleball': '#7f7f7f' # Gray
    # }

    # # Normalize pitch types to lowercase for consistency
    # filtered_data['pitch_type'] = filtered_data['pitch_type'].str.strip().str.lower()

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    batter_sides = ['Right', 'Left']
    plate_vertices = [(-0.83, 0.1), (0.83, 0.1), (0.65, 0.25), (0, 0.5), (-0.65, 0.25)]
    
    for i, batter_side in enumerate(batter_sides):
        side_data = filtered_data[filtered_data['Batterside'] == batter_side]
        
        sns.scatterplot(
            data=side_data, 
            x='Platelocside', 
            y='Platelocheight', 
            hue='Pitchtype',
            palette=color_map, 
            s=100, 
            edgecolor='black', 
            ax=axes[i]
        )
        
        # Add the strike zone rectangle
        axes[i].add_patch(Rectangle((-0.83, 1.5), 1.66, 2.1, edgecolor='black', facecolor='none'))
        
        # Add home plate polygon
        plate = Polygon(plate_vertices, closed=True, linewidth=1, edgecolor='k', facecolor='none')
        axes[i].add_patch(plate)
        
        # Set the plot title
        axes[i].set_title(f'{selected_pitcher} vs {batter_side} Handed Batters')
        axes[i].set_xlim(-2.5, 2.5)
        axes[i].set_ylim(0, 5)
    
    st.pyplot(fig)

# Function to create polar plots in Streamlit
def create_polar_plots():
    if 'Tilt_float' not in filtered_data or filtered_data['Tilt_float'].isnull().all():
        st.write("No tilt data available for selected pitcher and dates.")
        return
    
    tilt_radians = np.radians(filtered_data['Tilt_float'] * 30)
    fig, axs = plt.subplots(1, 2, subplot_kw={'projection': 'polar'}, figsize=(12, 6))
    
    # Set the configuration for the first polar plot (Velocity vs. Tilt)
    axs[0].set_theta_zero_location('N')
    axs[0].set_theta_direction(-1)
    sc1 = axs[0].scatter(tilt_radians, filtered_data['Relspeed'], 
                         c=filtered_data['Pitchtype'].map(color_map), s=100)
    axs[0].set_title('Velocity vs. Tilt', fontsize=14)
    axs[0].set_ylim(filtered_data['Relspeed'].min() - 5, filtered_data['Relspeed'].max() + 5)
    axs[0].set_xticks(np.radians(np.arange(0, 360, 30)))
    axs[0].set_xticklabels(['12', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11'])

    # Set the configuration for the second polar plot (Spin Rate vs. Tilt)
    axs[1].set_theta_zero_location('N')
    axs[1].set_theta_direction(-1)
    sc2 = axs[1].scatter(tilt_radians, filtered_data['Spinrate'], 
                         c=filtered_data['Pitchtype'].map(color_map), s=100)
    axs[1].set_title('Spin Rate vs. Tilt', fontsize=14)
    axs[1].set_ylim(filtered_data['Spinrate'].min() - 500, filtered_data['Spinrate'].max() + 500)
    axs[1].set_xticks(np.radians(np.arange(0, 360, 30)))
    axs[1].set_xticklabels(['12', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11'])

    # Add a single legend to the figure
    handles = [plt.Line2D([0], [0], marker='o', color=color_map[pt], markersize=10, linestyle='') 
               for pt in pitch_types]
    fig.legend(handles, pitch_types, title='Pitch Type', bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Add a main title to the figure
    plt.suptitle(f'Polar Plots for {selected_pitcher}', fontsize=16)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    st.pyplot(fig)


# Function to create release plot with mirrored x-axis
def create_release_plot():
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(data=filtered_data, x='Relside', y='Relheight', hue='Pitchtype', palette=color_map, s=100, edgecolor='black')
    
    # Set x-axis limits and invert them to mirror the plot
    ax.set_xlim(4, -4)  # This reverses the x-axis direction
    ax.set_ylim(0, 7)
    
    st.pyplot(fig)

# Function to create break plot
def create_break_plot():
    # Define a custom color palette

    fig, ax = plt.subplots(figsize=(10, 10))
    sns.scatterplot(
        data=filtered_data, 
        x='Horzbreak', 
        y='Inducedvertbreak', 
        hue='Pitchtype', 
        palette=color_map,  # Use custom color map
        s=100, 
        edgecolor='black'
    )
    ax.axvline(0, color='grey', linestyle='--')
    ax.axhline(0, color='grey', linestyle='--')
    ax.set_xlim(-25, 25)
    ax.set_ylim(-25, 25)
    
    pitcher_throws = filtered_data['Pitcherthrows'].iloc[0]
    arm_side_x, glove_side_x = (20, -20) if pitcher_throws == 'Right' else (-20, 20)
    
    ax.text(arm_side_x, -23, 'Arm Side', fontsize=12, verticalalignment='center', horizontalalignment='center',
            bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.5'))
    ax.text(glove_side_x, -23, 'Glove Side', fontsize=12, verticalalignment='center', horizontalalignment='center',
            bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.5'))

    if not filtered_data.empty and 'armangle_prediction' in filtered_data.columns and filtered_data['armangle_prediction'].notna().all():
        avg_horz_break = filtered_data['Horzbreak'].mean()
        avg_arm_angle = filtered_data['armangle_prediction'].mean()
    
        # Convert angle to radians for line direction
        angle_rad = np.radians(avg_arm_angle)
    
        # Determine direction sign based on avg_horz_break
        direction_sign = 1 if avg_horz_break >= 0 else -1
    
        # Use a fixed length for the line
        length = 25  # Adjust as desired
    
        # Calculate end coordinates of the line
        x_end = direction_sign * length * np.cos(angle_rad)
        y_end = length * np.sin(angle_rad)
    
        # Draw the blue dashed line with 50% transparency
        ax.plot([0, x_end], [0, y_end], color='blue', linestyle='--', alpha=0.5)

        if direction_sign > 0:
            x_label = 1
            ha_label = 'left'
        else:
            x_label = -1
            ha_label = 'right'
        
        y_label = -0.5
        ax.text(x_label, y_label, f'Arm Angle = ~ {avg_arm_angle:.1f}°', ha=ha_label, va='top', fontsize=12)


        # Draw a small arc to illustrate the angle
        if direction_sign > 0:
            # Line going right: arc from 0 to avg_arm_angle
            theta1 = 0
            theta2 = avg_arm_angle
        else:
            # Line going left: start from 180° and go backwards by avg_arm_angle
            theta1 = 180 - avg_arm_angle
            theta2 = 180

        # Add an arc at the origin with a small radius to show the angle visually
        arc = Arc((0, 0), width=10, height=10, angle=0, theta1=theta1, theta2=theta2, color='blue', alpha=0.5)
        ax.add_patch(arc)

    st.pyplot(fig)

def create_break_stuff_plot():
    from matplotlib.colors import Normalize
    import matplotlib.cm as cm

    fig, ax = plt.subplots(figsize=(10, 10))
    # Normalize Stuff+ for color mapping
    norm = Normalize(vmin=70, vmax=130)
    cmap = plt.get_cmap('RdBu_r')

    # Scatter plot colored by Stuff+
    sc = ax.scatter(
        filtered_data['Horzbreak'],
        filtered_data['Inducedvertbreak'],
        c=filtered_data['Stuff_plus'],
        cmap=cmap,
        norm=norm,
        s=100,
        edgecolor='black'
    )

    ax.axvline(0, color='grey', linestyle='--')
    ax.axhline(0, color='grey', linestyle='--')
    ax.set_xlim(-25, 25)
    ax.set_ylim(-25, 25)
    
    pitcher_throws = filtered_data['Pitcherthrows'].iloc[0]
    arm_side_x, glove_side_x = (20, -20) if pitcher_throws == 'Right' else (-20, 20)
    
    ax.text(arm_side_x, -23, 'Arm Side', fontsize=12, verticalalignment='center', horizontalalignment='center',
            bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.5'))
    ax.text(glove_side_x, -23, 'Glove Side', fontsize=12, verticalalignment='center', horizontalalignment='center',
            bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.5'))

    if not filtered_data.empty and 'armangle_prediction' in filtered_data.columns and filtered_data['armangle_prediction'].notna().all():
        avg_horz_break = filtered_data['Horzbreak'].mean()
        avg_arm_angle = filtered_data['armangle_prediction'].mean()
    
        # Convert angle to radians for line direction
        angle_rad = np.radians(avg_arm_angle)
    
        # Determine direction sign based on avg_horz_break
        direction_sign = 1 if avg_horz_break >= 0 else -1
    
        # Use a fixed length for the line
        length = 25  # Adjust as desired
    
        # Calculate end coordinates of the line
        x_end = direction_sign * length * np.cos(angle_rad)
        y_end = length * np.sin(angle_rad)
    
        # Draw the blue dashed line with 50% transparency
        ax.plot([0, x_end], [0, y_end], color='blue', linestyle='--', alpha=0.5)

        if direction_sign > 0:
            x_label = 1
            ha_label = 'left'
        else:
            x_label = -1
            ha_label = 'right'
        
        y_label = -0.5
        ax.text(x_label, y_label, f'Arm Angle = ~ {avg_arm_angle:.1f}°', ha=ha_label, va='top', fontsize=12)

        # Draw a small arc to illustrate the angle
        if direction_sign > 0:
            # Line going right: arc from 0 to avg_arm_angle
            theta1 = 0
            theta2 = avg_arm_angle
        else:
            # Line going left: start from 180° and go backwards by avg_arm_angle
            theta1 = 180 - avg_arm_angle
            theta2 = 180

        # Add an arc at the origin with a small radius to show the angle visually
        arc = Arc((0, 0), width=10, height=10, angle=0, theta1=theta1, theta2=theta2, color='blue', alpha=0.5)
        ax.add_patch(arc)

    # Add colorbar for Stuff+
    cbar = plt.colorbar(sc, ax=ax, pad=0.01)
    cbar.set_label(STUFF["colorbar"], fontsize=12)
    cbar.set_ticks([70, 80, 90, 100, 110, 120, 130])

    st.pyplot(fig)

def plot_rolling_stuff_plus():
    """Mean Stuff+ by date and pitch type, as the live app draws it; with the review display switch,
    each point labelled with its pitch count (and, with the small-sample switch, means over fewer
    than MIN_STUFF_N pitches drawn hollow and grey)."""
    if filtered_data.empty:
        st.write("No data available for the selected filters.")
        return
    if not REVIEW_DISPLAY:
        df_grouped = (filtered_data.assign(Date=pd.to_datetime(filtered_data["Date"], errors="coerce"))
                      .groupby(["Date", "Pitchtype"], as_index=False)["Stuff_plus"].mean())
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.lineplot(data=df_grouped, x="Date", y="Stuff_plus", hue='Pitchtype', ax=ax)
        ax.set_title(f"Average {STUFF['table']} by Date for {selected_pitcher}")
        ax.set_xlabel("Date")
        ax.set_ylabel(STUFF["table"])
        ax.set_ylim(60, 125)
        plt.xticks(rotation=45)
        st.pyplot(fig)
        return

    df_temp = filtered_data.assign(Date=pd.to_datetime(filtered_data["Date"], errors="coerce"))
    df_grouped = (df_temp.groupby(["Date", "Pitchtype"], as_index=False)
                  .agg(stuff=("Stuff_plus", "mean"), n=("Stuff_plus", "count")))
    df_grouped = df_grouped[df_grouped["n"] > 0]

    fig, ax = plt.subplots(figsize=(10, 6))
    for pitch_type, g in df_grouped.groupby("Pitchtype"):
        color = color_map.get(pitch_type, "#7f7f7f")
        full = g["n"] >= BLANK_UNDER_N
        ax.plot(g["Date"], g["stuff"], color=color, alpha=0.5)
        ax.scatter(g.loc[full, "Date"], g.loc[full, "stuff"], color=color, label=pitch_type, zorder=3)
        ax.scatter(g.loc[~full, "Date"], g.loc[~full, "stuff"], facecolors="none", edgecolors="grey", zorder=3)
        for date, y, n in zip(g["Date"], g["stuff"], g["n"]):
            ax.annotate(str(n), (date, y), textcoords="offset points", xytext=(0, 6), ha="center",
                        fontsize=8, color=color if n >= BLANK_UNDER_N else "grey")
    ax.legend(title="Pitch type")
    hollow = f"; hollow: under {MIN_STUFF_N}" if BLANK_UNDER_N else ""
    ax.set_title(f"Average {STUFF['table']} by Date for {selected_pitcher} (labels: pitches{hollow})")
    ax.set_xlabel("Date")
    ax.set_ylabel(STUFF["table"])
    # Set static y-axis limits
    ax.set_ylim(60, 125)
    plt.xticks(rotation=45)

    st.pyplot(fig)




def create_confidence_ellipse():
    st.write("### Pitch Command Confidence Ellipse by Pitch Type")
    
    if filtered_data.empty or 'Horzrelangle' not in filtered_data.columns or 'Vertrelangle' not in filtered_data.columns:
        st.warning("Not enough data for Horizontal and Vertical Release Angles to plot confidence ellipse.")
        return
    
    # Filter and group by pitch type
    pitch_types = filtered_data['Pitchtype'].unique()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    for pitch_type in pitch_types:
        pitch_data = filtered_data[filtered_data['Pitchtype'] == pitch_type]
        horz = pitch_data['Horzrelangle'].dropna()
        vert = pitch_data['Vertrelangle'].dropna()
        
        if len(horz) < 2 or len(vert) < 2:
            continue  # Skip if insufficient data for this pitch type
        
        # Calculate Mean and Covariance
        mean = [horz.mean(), vert.mean()]
        cov = np.cov(horz, vert)
        
        # Eigen decomposition for ellipse parameters
        vals, vecs = np.linalg.eigh(cov)
        order = vals.argsort()[::-1]
        vals, vecs = vals[order], vecs[:, order]
        
        theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
        width, height = 2 * np.sqrt(vals)
        
        # Get the color from the pitch type mapping
        color = color_map.get(pitch_type, 'gray')  # Fallback to gray if not in color_map
        
        # Plot each ellipse with matching color and transparency
        ellipse = Ellipse(
            xy=mean, 
            width=width, 
            height=height, 
            angle=theta, 
            edgecolor=color, 
            facecolor=color, 
            lw=2.5, 
            alpha=0.3
        )
        ax.add_patch(ellipse)
        
        # Plot scatter points for pitch type
        ax.scatter(horz, vert, s=30, label=f'{pitch_type}', color=color, alpha=0.7, edgecolor='black')
        ax.scatter(*mean, color='blue', marker='x')
    
    ax.set_xlabel('Horizontal Release Angle')
    ax.set_ylabel('Vertical Release Angle')
    ax.set_xlim(-6, 6)
    ax.set_ylim(-6, 6)
    ax.set_title(f'Confidence Ellipse by Pitch Type for {selected_pitcher}')
    ax.legend()
    ax.grid(True)
    
    st.pyplot(fig)

#############################################
# Ideal Pitch Locations Page
#############################################
def plot_ideal_pitch_locations():
    """
    Simulate and display ideal pitch locations using the rv_with_plateloc.joblib model.
    The model expects these features:
      ["start_speed", "spin_rate", "extension", "az", "ax", "x0", "z0", "PX", "PZ"]

    This function:
      1. Renames raw columns to the model-ready names.
      2. Maps plate location columns (PlateLocSide/PlateLocHeight) to PX/PZ.
      3. Lets the user select one pitch type from filtered_data.
      4. Builds a grid over (PX, PZ) using median values (from filtered_data for the selected pitch type)
         for the other features.
      5. Predicts outcomes on this grid using the model and displays a heatmap.
    """
    if candidate_models.enabled(candidate_models.COPY_SWITCH):  # copy switch; SERVING.md
        st.write(f"## {candidate_models.LOCATION_TITLE}")
        st.caption(candidate_models.LOCATION_CAPTION)
    else:
        st.write("## Ideal Pitch Locations")

    # Compute the average 'relside' per pitcher and assign pitcher_hand
    filtered_data["pitcher_hand"] = np.where(filtered_data["Pitcherthrows"].eq("Left"), "L", "R")

    # Candidate b surface (SERVING.md): per-pitch b inputs built as the model was scored, before
    # the renames below and from the raw release height.
    models = load_models()
    cand = None
    if "rv_b" in models and not filtered_data.empty:
        src = (filtered_data.assign(Relheight=filtered_data["relheight_uncleaned"])
               if "relheight_uncleaned" in filtered_data.columns else filtered_data)
        cand = candidate_models.rv_inputs(src, pitch_model.stuff_features(
            src, filtered_data["Pitch_shape_ref"], filtered_data["Pitch_shape"]))
    
    
    # --- STEP 1: Map Raw Columns to Engineered Feature Names (if not already mapped) ---
    if "start_speed" not in filtered_data.columns:
        filtered_data.rename(columns={
            "Relspeed":           "start_speed",
            "Spinrate":           "spin_rate",
            "Extension":          "extension",
            "Relheight":          "z0",
            "Relside":            "x0",
            "Horzbreak":          "ax",
            "Inducedvertbreak":   "az"
        }, inplace=True)
    
    # Map plate location columns.
    if "PX" not in filtered_data.columns and "Platelocside" in filtered_data.columns:
        filtered_data["PX"] = filtered_data["Platelocside"]
    if "PZ" not in filtered_data.columns and "Platelocheight" in filtered_data.columns:
        filtered_data["PZ"] = filtered_data["Platelocheight"]
    
    # --- STEP 2: Check for Data Availability ---
    if filtered_data.empty:
        st.write("No data available for simulation.")
        return

    # Multiply x0, ax, and PX by -1 for rows where pitcher_hand is "L"
    filtered_data.loc[filtered_data["pitcher_hand"] == "L", ["x0", "ax", "PX"]] *= -1

    filtered_data["z0"] = filtered_data["z0"] * 12
    # TrackMan RelSide (ft) is the negative of the TruMedia RelX (in) the model trained on
    filtered_data["x0"] = -filtered_data["x0"] * 12

    # --- STEP 3: Let the User Select a Single Pitch Type ---
    available_pitch_types = filtered_data["Pitchtype"].dropna().unique().tolist()
    if not available_pitch_types:
        st.write("No pitchtype data available.")
        return

    selected_pitch_type = st.selectbox(
        "Select Pitch Type to Simulate",
        options=available_pitch_types
    )

    # --- STEP 4: Define Plate Location Grid Parameters ---
    st.write("#### Adjust Plate Location Grid")
    px_min  = -2
    px_max  = 2
    px_step = 0.05
    pz_min  = 0.5
    pz_max  = 4.5
    pz_step = 0.05

    # --- STEP 5: Load the Model ---
    rv_model = load_models()["rv"]

    # The model requires these features:
    # Make sure required_features includes "same_side"
    # Ensure required_features includes "same_side"
    required_features = [
        "start_speed", "spin_rate", "extension",
        "az", "ax", "x0", "z0", "PX", "PZ", "same_side"
    ]
    
    def simulate_pitch_grid(pitch_type):
        """
        For the given pitch type, compute median values (from filtered_data)
        for all features (except PX, PZ, and same_side), build a grid over PX and PZ,
        then split the grid into two versions (same_side=1 and same_side=0) and predict.
        """
        sub = filtered_data[filtered_data["Pitchtype"] == pitch_type]
        if sub.empty:
            return pd.DataFrame(), pd.DataFrame()
        if cand is not None:
            physics = cand.loc[sub.index, candidate_models.PHYSICS].median().to_dict()
            if not np.isfinite(list(physics.values())).all():
                return pd.DataFrame(), pd.DataFrame()
            px_values = np.arange(px_min, px_max + px_step, px_step)
            pz_values = np.arange(pz_min, pz_max + pz_step, pz_step)
            mix = candidate_models.count_mix(sub)
            return tuple(candidate_models.location_surface(models["rv_b"], physics, mix, px_values, pz_values, s)
                         for s in (1, 0))
        # Exclude "same_side" for computing medians
        features_for_medians = [f for f in required_features if f != "same_side"]
        medians = sub[features_for_medians].median(numeric_only=True).to_dict()
    
        # Create grid arrays for PX and PZ.
        px_values = np.arange(px_min, px_max + px_step, px_step)
        pz_values = np.arange(pz_min, pz_max + pz_step, pz_step)
        grid_rows = []
        for px in px_values:
            for pz in pz_values:
                row = medians.copy()
                row["PX"] = px
                row["PZ"] = pz
                row["Pitchtype"] = pitch_type  # for reference
                grid_rows.append(row)
        grid_df = pd.DataFrame(grid_rows)
    
        # Split into same-side and opposite-side versions
        df_same = grid_df.copy()
        df_opposite = grid_df.copy()
        df_same["same_side"] = 1
        df_opposite["same_side"] = 0
    
        # Predict on both versions
        df_same["run_value"] = rv_model.predict(df_same[required_features])
        df_opposite["run_value"] = rv_model.predict(df_opposite[required_features])
        return df_same, df_opposite
    
    # --- Calling Code ---
    df_same, df_opposite = simulate_pitch_grid(selected_pitch_type)
    if df_same.empty or df_opposite.empty:
        st.write("No data available for the selected pitch type.")
        return
    
    # Assign pitcher_hand from filtered_data to each simulation grid
    pitcher_hand_value = filtered_data["pitcher_hand"].iloc[0]
    df_same["pitcher_hand"] = pitcher_hand_value
    df_opposite["pitcher_hand"] = pitcher_hand_value
    
 
    # Flip PX for left-handed pitchers in both grids
    df_same.loc[df_same["pitcher_hand"] == "L", "PX"] *= -1
    df_opposite.loc[df_opposite["pitcher_hand"] == "L", "PX"] *= -1

    
    # Retrieve pitcher's hand and compute its opposite.
    pitcher_hand = filtered_data["pitcher_hand"].iloc[0]
    opposite_hand = "R" if pitcher_hand == "L" else "L"
    
        # Set the continuous color range from -0.1 to 0.1.
    norm = Normalize(vmin=-0.1, vmax=0.1)
    
    # Plot both heatmaps side by side using scatterplots.
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # Plot same-side data
    sns.scatterplot(data=df_same, x="PX", y="PZ", hue="run_value",
                    palette="RdBu_r", ax=axes[0], hue_norm=norm)
    axes[0].invert_yaxis()  # so higher PZ values are at the top
    axes[0].set_title(f"Vs. {pitcher_hand}HH")
    
    # Plot opposite-side data
    sns.scatterplot(data=df_opposite, x="PX", y="PZ", hue="run_value",
                    palette="RdBu_r", ax=axes[1], hue_norm=norm)
    axes[1].invert_yaxis()
    axes[1].set_title(f"Vs. {opposite_hand}HH")
    
    # Add the strike zone rectangle and home plate polygon.
    plate_vertices = [(-0.83, 0.1), (0.83, 0.1), (0.65, 0.25), (0, 0.5), (-0.65, 0.25)]
    for ax in axes:
        ax.add_patch(Rectangle((-0.83, 1.5), 1.66, 2.1, edgecolor='black', facecolor='none'))
        plate = Polygon(plate_vertices, closed=True, linewidth=1, edgecolor='k', facecolor='none')
        ax.add_patch(plate)
        ax.set_xlim(-2.5, 2.5)
        ax.set_ylim(0, 5)
    
    plt.tight_layout()
    st.pyplot(fig)



# ------------------------------------------------------------------
# 1) FUNCTION TO CALCULATE PITCH METRICS (Grouped by Pitcher,Pitchtype)
# ------------------------------------------------------------------
def calculate_pitch_metrics(pitcher_data):
    """
    Calculate pitch metrics so each row is (Pitcher, Pitchtype).
    We keep the same logic, but replace .value_counts() with a groupby
    on ['Pitcher','Pitchtype'].
    """

    # We now group on both Pitcher and Pitchtype, so each row in the final DF
    # corresponds to that unique combination.
    pitcher_data = pitcher_data.copy()

    grouped = pitcher_data.groupby(['Pitcherabbrevname', 'Pitchtype'])

    # Count total pitches in each (Pitcher,Pitchtype)
    pitch_type_counts = grouped.size().rename('Count')
    index_template = pitch_type_counts.index

    # List of columns to average
    avg_cols = [
        'Relspeed', 'Spinrate', 'Inducedvertbreak', 'Horzbreak',
        'Relheight', 'Relside', 'Extension', 'Vertapprangle', 'Horzapprangle'
    ]

    # Stuff+ mean with its pitch count and the model's xRV/100; NaN when Stuff+ is absent
    if 'Stuff_plus' in pitcher_data.columns:
        stuff_n = grouped['Stuff_plus'].count().rename('Stuff+ n').reindex(index_template)
        stuff_plus_mean = grouped['Stuff_plus'].mean().round(1).rename(STUFF["table"]).reindex(index_template)
        xrv_mean = grouped['xRV_100'].mean().round(2).rename('xRV/100').reindex(index_template)
    else:
        stuff_n = pd.Series(0, index=index_template, name='Stuff+ n')
        stuff_plus_mean = pd.Series(np.nan, index=index_template, name=STUFF["table"])
        xrv_mean = pd.Series(np.nan, index=index_template, name='xRV/100')

    # Mean of the listed columns, grouped by (Pitcher,Pitchtype)
    pitch_type_averages = grouped[avg_cols].mean().round(1).reindex(index_template)

    # Ensure the relevant columns are Boolean
    for col in ['Whiff', 'Swing', 'Strike', 'Inzone']:
        pitcher_data[col] = pitcher_data[col].astype(bool)

    # -------------------
    # STRIKE %
    # -------------------
    # 1) Identify "strikes"
    # Identify strikes using the 'Strike' column
    strikes = pitcher_data[pitcher_data['Strike']]
    # Count strikes by (Pitcher, Pitchtype)
    strikes_count = strikes.groupby(['Pitcherabbrevname', 'Pitchtype']).size()
    # Compute strike percentage
    strike_percentages = (strikes_count / pitch_type_counts * 100).rename('Strike %').round(1).reindex(index_template, fill_value=0)

    # -------------------
    # WHIFF %
    # -------------------
    # Compute whiff percentage as: (Number of whiffs) / (Number of swings) * 100
    swinging_strikes = pitcher_data[pitcher_data['Whiff']].groupby(['Pitcherabbrevname', 'Pitchtype']).size()
    total_swings = pitcher_data[pitcher_data['Swing']].groupby(['Pitcherabbrevname', 'Pitchtype']).size()
    whiff_percentages = (swinging_strikes / total_swings * 100).rename('Whiff %').round(1).reindex(index_template, fill_value=0)
    
    # -------------------
    # INZONE %
    # -------------------
    # Compute in-zone percentage as: (Number of in-zone pitches) / (Total pitches) * 100
    in_zone_counts = pitcher_data[pitcher_data['Inzone']].groupby(['Pitcherabbrevname', 'Pitchtype']).size()
    in_zone_percentage = (in_zone_counts / pitch_type_counts * 100).rename('InZone %').round(1).reindex(index_template, fill_value=0)
    
    # -------------------
    # INZONE WHIFF %
    # -------------------
    # Compute in-zone whiff percentage as: (Number of whiffs in-zone) / (Number of swings in-zone) * 100
    in_zone_swinging_strikes = pitcher_data[(pitcher_data['Inzone']) & (pitcher_data['Whiff'])].groupby(['Pitcherabbrevname', 'Pitchtype']).size()
    in_zone_swings = pitcher_data[(pitcher_data['Inzone']) & (pitcher_data['Swing'])].groupby(['Pitcherabbrevname', 'Pitchtype']).size()
    in_zone_whiff_percentages = (in_zone_swinging_strikes / in_zone_swings * 100).rename('InZone Whiff %').round(1).reindex(index_template, fill_value=0)
    
    # -------------------
    # CHASE %
    # -------------------
    # Here we define 'Chase %' as the percentage of out-of-zone swings.
    out_zone_swings = pitcher_data[(~pitcher_data['Inzone']) & (pitcher_data['Swing'])].groupby(['Pitcherabbrevname', 'Pitchtype']).size()
    total_out_zone_pitches = pitcher_data[~pitcher_data['Inzone']].groupby(['Pitcherabbrevname', 'Pitchtype']).size()
    chase_percentage = (out_zone_swings / total_out_zone_pitches * 100).rename('Chase %').round(1).reindex(index_template, fill_value=0)
    # -------------------
    # xWHIFF %
    # -------------------
    if 'xWhiff' in pitcher_data.columns:
        # Multiply by 100 to get a percentage
        xwhiff_percentages = (
            grouped['xWhiff'].mean() * 100
        ).rename('xWhiff %').round(1).reindex(index_template)
    else:
        xwhiff_percentages = pd.Series(np.nan, index=index_template, name='xWhiff %')

    # -------------------
    # MAX VELO
    # -------------------
    max_velocity = grouped['Relspeed'].max().rename('Max velo').round(1).reindex(index_template)

  
    # -------------------
    # COMPLOC %
    # -------------------
    comp_data = pitcher_data[pitcher_data['Comploc']]
    comp_counts = comp_data.groupby(['Pitcherabbrevname', 'Pitchtype']).size()
    comploc_percentage = (
        comp_counts / pitch_type_counts * 100
    ).rename('CompLoc %').round(1).reindex(index_template, fill_value=0)



    # -----------------------
    # FINAL DATAFRAME JOIN
    # -----------------------
    metrics_df = (
        pitch_type_counts.to_frame()
        .join(stuff_n)
        .join(stuff_plus_mean)
        .join(xrv_mean)
        .join(max_velocity)
        .join(pitch_type_averages)
        .join(strike_percentages)
        .join(xwhiff_percentages)
        .join(whiff_percentages)
        .join(in_zone_percentage)
        .join(comploc_percentage)
        .join(in_zone_whiff_percentages)
        .join(chase_percentage)
        .fillna(0)
    )

    # Rename columns for clarity
    metrics_df.columns = [
        'P',           # # of Pitches
        'Stuff+ n',    # pitches with a Stuff+ grade
        STUFF["table"],  # Mean Stuff+
        'xRV/100',     # Mean expected run value per 100 pitches (batter view)
        'Max velo',
        'AVG velo',
        'Spinrate',
        'IVB',
        'HB',
        'yRel',
        'xRel',
        'Ext.',
        'VAA',
        'HAA',
        'Strike %',
        'xWhiff%',
        'Whiff %',
        'InZone %',
        'CompLoc%',
        'InZone Whiff %',
        'Chase %'
    ]
    if candidate_models.enabled():  # a type with no xWhiff on any pitch shows "-", not 0.0; SERVING.md
        metrics_df.loc[xwhiff_percentages.isna(), 'xWhiff%'] = np.nan
    metrics_df['Stuff+ n'] = metrics_df['Stuff+ n'].astype(int)
    thin = metrics_df['Stuff+ n'] < BLANK_UNDER_N  # small-sample switch only; SERVING.md
    metrics_df.loc[thin, [STUFF["table"], 'xRV/100']] = np.nan

    return metrics_df


# ------------------------------------------------------------------
# 2) FUNCTION TO DISPLAY PITCH METRICS IN STREAMLIT
# ------------------------------------------------------------------
def display_pitch_metrics():
    """
    Displays a table with the grouped-by (Pitcher, Pitchtype) metrics
    for whatever subset of data is in 'filtered_data'.
    """
    if filtered_data.empty:
        st.write("No data available for the selected filters.")
        return

    # Calculate the metrics on the subset data
    metrics_df = calculate_pitch_metrics(filtered_data)

    # Style the DataFrame for better readability
    styled_df = (
        metrics_df
        .style
        .format(precision=1, na_rep="-")
        .set_properties(**{'width': '10px'})  # Adjust as needed
    )

    st.write(f"### Pitch Metrics for {selected_pitcher}")
    st.dataframe(styled_df, width="stretch")

   

# Function to display raw data
def display_raw_data():
    st.write(f"### Raw Data for {selected_pitcher}")
    st.dataframe(filtered_data.rename(columns={"Stuff_plus": STUFF["raw"]}))

def generate_pitch_reports_page():
    st.write("#### Pitch Reports")
    from pitcher_reports import generate_reports
    generate_reports(filtered_data)  # Call the function with the filtered dataset


# -------------------------------
# NEW PLOTTING FUNCTION: Rolling 3-Pitch Averages of Stuff+
# -------------------------------
def plot_rolling_3_pitch_averages(df):
    """
    Produces two separate plots, averaging metrics by groups of 10 pitches (PitcherPitchNo intervals).

    Process:
    1. Group pitches into bins of 10: <=10, 11-20, 21-30, etc.
    2. Aggregate by computing mean Stuff_plus and Relspeed per pitch type for each bin.
    3. Generate plots for each aggregated metric.
    """
    import pandas as pd
    import matplotlib.pyplot as plt
    import streamlit as st

    required_cols = ["Stuff_plus", "PitcherPitchNo", "Pitchtype", "Pitcher", "Relspeed"]
    if df.empty or not all(col in df.columns for col in required_cols):
        st.write("Required columns not found or no data available.")
        return

    df_temp = df.copy()

    # Define pitch group intervals (10-pitch increments)
    df_temp["PitchGroup"] = ((df_temp["PitcherPitchNo"] - 1) // 10 + 1) * 10

    # Aggregate means per group
    df_agg = df_temp.groupby(["Pitcher", "Pitchtype", "PitchGroup"], as_index=False).agg({
        "Stuff_plus": "mean",
        "Relspeed": "mean"
    })

    pitcher_name = df["Pitcher"].iloc[0] if "Pitcher" in df.columns else "Selected Pitcher"

    # Plot Stuff_plus
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    for pitch_type in df_agg['Pitchtype'].dropna().unique():
        df_plot = df_agg[df_agg['Pitchtype'] == pitch_type].sort_values("PitchGroup")
        ax1.plot(df_plot["PitchGroup"], df_plot["Stuff_plus"], marker="o", label=pitch_type)
    ax1.set_title(f"Avg Stuff+ by Pitch Count for {pitcher_name}")
    ax1.set_xlabel("Pitch Count")
    ax1.set_ylabel("Average Stuff+")
    ax1.legend(title="Pitch Type")

    # Plot Relspeed
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    for pitch_type in df_agg['Pitchtype'].dropna().unique():
        df_plot = df_agg[df_agg['Pitchtype'] == pitch_type].sort_values("PitchGroup")
        ax2.plot(df_plot["PitchGroup"], df_plot["Relspeed"], marker="o", label=pitch_type)
    ax2.set_title(f"Avg Relspeed by Pitch Count for {pitcher_name}")
    ax2.set_xlabel("Pitch Count")
    ax2.set_ylabel("Average Relspeed")
    ax2.legend(title="Pitch Type")

    st.pyplot(fig1)
    st.pyplot(fig2)











def display_pitch_classification():
    """Model pitch types, confidence, and the pitches the classifier is unsure about."""
    d = filtered_data
    flagged = d[d["Low_confidence"].fillna(False).astype(bool)]
    st.write(f"### Pitch classification for {selected_pitcher}")
    if REVIEW_DISPLAY or pitch_model.rule_iii():  # the live caption would misdescribe rule iii; SERVING.md
        rule = ("the shown class has the highest log-probability after a fixed per-class offset"
                if pitch_model.rule_iii() else "the shown class has the highest probability")
        st.caption("Pitch types come from a spline multinomial logit trained on operator-tagged TrackMan "
                   f"pitches: {rule}, then classes are split into shapes per pitcher. Pitches whose shown class "
                   "has probability under 0.6 are flagged for a second look and also graded as the second type. "
                   f"{STUFF['table']}: mean 100, SD 10 within each pitch type on 17,031 2025 pitches. "
                   "xRV/100: the same model's expected run value per 100 pitches, batter view "
                   "(lower favors the pitcher), on one scale for every pitch type.")
    else:
        st.caption("Pitch types come from a spline multinomial logit trained on operator-tagged TrackMan "
                   "pitches, then split into shapes per pitcher. Pitches whose top class probability is "
                   "under 0.6 are flagged for a second look.")
    summary = (d.groupby("Pitchtype")
                 .agg(Pitches=("Pitchtype", "size"), Mean_confidence=("Pitch_confidence", "mean"),
                      Flagged=("Low_confidence", "sum"), Velo=("Relspeed", "mean"),
                      IVB=("Inducedvertbreak", "mean"), HB=("Horzbreak", "mean"),
                      Stuff_n=("Stuff_plus", "count"), Stuff_plus=("Stuff_plus", "mean"),
                      xRV_100=("xRV_100", "mean"))
                 .round(2).sort_values("Pitches", ascending=False))
    summary.loc[summary["Stuff_n"] < BLANK_UNDER_N, ["Stuff_plus", "xRV_100"]] = np.nan
    summary = summary.rename(columns={"Stuff_n": "Stuff+ n", "Stuff_plus": STUFF["classification"],
                                      "xRV_100": "xRV/100"})
    st.dataframe(summary, width="stretch")
    st.write(f"{len(flagged)} of {len(d)} pitches flagged ({len(flagged) / max(len(d), 1):.1%}).")
    if not flagged.empty and not REVIEW_DISPLAY:  # the live table
        cols = [c for c in ["Date", "Pitcherabbrevname", "Pitchtype", "Taggedpitchtype", "Pitch_confidence",
                            "Relspeed", "Spinrate", "Inducedvertbreak", "Horzbreak"] if c in flagged.columns]
        st.dataframe(flagged[cols].sort_values("Pitch_confidence"), width="stretch")
    elif not flagged.empty:  # review display: second type and its grades
        cols = [c for c in ["Date", "Pitcherabbrevname", "Pitchtype", "Pitch_confidence", "Stuff_plus", "xRV_100",
                            "Pitchtype_2", "Pitch_confidence_2", "Stuff_plus_2", "xRV_100_2", "Taggedpitchtype",
                            "Relspeed", "Spinrate", "Inducedvertbreak", "Horzbreak"] if c in flagged.columns]
        st.dataframe(flagged[cols].sort_values("Pitch_confidence").round(2).rename(columns={
            "Pitchtype": "Shown type", "Pitch_confidence": "Shown prob.", "Stuff_plus": "Stuff+ as shown",
            "xRV_100": "xRV/100 as shown", "Pitchtype_2": "Second type", "Pitch_confidence_2": "Second prob.",
            "Stuff_plus_2": "Stuff+ as second", "xRV_100_2": "xRV/100 as second"}), width="stretch")
    sl = d[d["Pitchtype"].isin(["slider", "sweeper"])]
    if "Batterside" in sl.columns and "Pitcherthrows" in sl.columns:
        sl = sl[sl["Batterside"].isin(["Left", "Right"])]
        if not sl.empty:
            sl = sl.assign(Batter=np.where(sl["Batterside"].eq(sl["Pitcherthrows"]), "same hand", "opposite hand"))
            split = (sl.groupby(["Pitchtype", "Batter"])
                       .agg(Pitches=("Pitchtype", "size"), Swings=("Swing", "sum"), Whiffs=("Whiff", "sum"),
                            Stuff_n=("Stuff_plus", "count"), Stuff_plus=("Stuff_plus", "mean"),
                            xRV_100=("xRV_100", "mean")))
            split["Whiff %"] = 100 * split["Whiffs"] / split["Swings"].where(split["Swings"] > 0)
            split.loc[split["Stuff_n"] < BLANK_UNDER_N, ["Stuff_plus", "xRV_100"]] = np.nan
            st.write("#### Slider and sweeper by batter hand")
            st.dataframe(split.round(2).rename(columns={"Stuff_n": "Stuff+ n", "Stuff_plus": STUFF["classification"],
                                                        "xRV_100": "xRV/100"}), width="stretch")
    fig, ax = plt.subplots(figsize=(8, 8))
    sns.scatterplot(data=d, x="Horzbreak", y="Inducedvertbreak", hue="Pitchtype", palette=color_map,
                    s=60, edgecolor="black", ax=ax)
    if not flagged.empty:
        ax.scatter(flagged["Horzbreak"], flagged["Inducedvertbreak"], marker="x", c="black", s=60,
                   label="low confidence")
        ax.legend()
    ax.axvline(0, color="grey", linestyle="--")
    ax.axhline(0, color="grey", linestyle="--")
    ax.set_title("Movement by model pitch type, low-confidence pitches marked")
    st.pyplot(fig)


@st.cache_data(show_spinner="Comparing the loaded file with the training data")
def diagnostics(path: str) -> pd.DataFrame:
    return monitoring.run_checks(monitoring.read_trackman(path), load_models(), monitoring.load_reference())


SEVERITY = {"alert": 0, "warn": 1, "ok": 2}


def display_diagnostics():
    """The whole loaded file against the data the classifier and Stuff+ were trained on."""
    ref = monitoring.load_reference()
    c, s = ref["classifier"], ref["stuff"]
    t = diagnostics(DATA_PATH)
    st.write(f"### Loaded file vs training data: {monitoring.overall(t)}")
    cand = ""
    if candidate_models.enabled():  # the candidates' count, platoon and location inputs; SERVING.md
        r = ref["candidates"]
        cand = (f" Candidate inputs ({', '.join(candidate_models.CONTEXT_INPUTS)}): {r['n_pitches']:,} pitches, "
                f"{r['n_pitchers']} pitchers of the same 2025 TruMedia export, count parse corrected; their "
                "Training column is this reference, not the candidates' training rows.")
    st.caption(f"Loaded file: {len(df):,} pitches, {df['Pitcherabbrevname'].nunique()} pitchers. "
               f"Classifier training: {c['n_pitches']:,} tagged pitches, {c['n_pitchers']} pitchers, "
               f"{c['dates'][0]} to {c['dates'][1]}, team codes {', '.join(c['teams'])}. "
               f"Stuff+ scale reference: {s['n_pitches']:,} pitches, {s['n_pitchers']} pitchers.{cand}")
    st.caption(monitoring.rule_note())  # which label rule (PITCHER_APP_RULE_III) the class checks use
    if t.empty:
        st.info(f"No checks ran: the file lacks {', '.join(monitoring.missing_columns(monitoring.read_trackman(DATA_PATH))) or 'scoreable pitches'}.")
        return
    st.write(" | ".join(f"{k}: {v}" for k, v in t["Status"].value_counts().items()))
    st.dataframe(pd.DataFrame([
        ("share outside training p1 to p99, per input", monitoring.RANGE_WARN, monitoring.RANGE_ALERT),
        ("PSI per input (10 training-decile bins)", monitoring.PSI_WARN, monitoring.PSI_ALERT),
        ("predicted class mix, total variation distance", monitoring.CLASS_TVD_WARN, monitoring.CLASS_TVD_ALERT),
        ("low-confidence rate minus training", monitoring.LOWCONF_WARN, monitoring.LOWCONF_ALERT),
        ("AutoPitchType disagreement minus training", monitoring.AUTO_WARN, monitoring.AUTO_ALERT),
        ("share of pitches from team codes not in training", monitoring.UNSEEN_TEAM_WARN, monitoring.UNSEEN_TEAM_ALERT),
    ], columns=["Check", "warn above", "alert above"]), hide_index=True, width="stretch")
    st.caption(f"Checks on fewer than {monitoring.MIN_MONITOR_N} pitches show their n instead of a status.")
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
    for group, g in t.groupby("Group", sort=False):
        st.write(f"#### {group}")
        g = g.assign(Loaded=g["Loaded"].map(fmt), Training=g["Training"].map(fmt),
                     order=g["Status"].map(SEVERITY).fillna(3)).sort_values("order", kind="stable")
        st.dataframe(g.drop(columns=["Group", "order"]), hide_index=True, width="stretch")


# Streamlit Page Navigation
st.sidebar.title("Navigation")
pages = {
    
    "Pitch Metric AVG Table": display_pitch_metrics,
    "Pitch Classification": display_pitch_classification,
    # "Post-Series Report": generate_pitch_reports_page,  # Add this,
    # "NEW Stuff and Velo throughout game": lambda: plot_rolling_3_pitch_averages(filtered_data),
    "Pitch Locations - RHH/LHH": plot_pitch_locations,

    "Break Plot - Movement Profile": create_break_plot,
    "Break Plot - Stuff+": create_break_stuff_plot,  # ← ADD THIS 
    "Release Plot - Tipping pitches?": create_release_plot,
    "Release Angles - Command Analysis": create_confidence_ellipse,
    "Stuff+ Over Time": plot_rolling_stuff_plus,  # ← ADD THIS
    "Tilt Plots": create_polar_plots,
    (candidate_models.LOCATION_TITLE if candidate_models.enabled(candidate_models.COPY_SWITCH)
     else "Ideal Pitch Locations"): plot_ideal_pitch_locations,
    "Raw Data": display_raw_data,
    "Data Diagnostics": display_diagnostics,
}
selected_page = st.sidebar.radio("Select Plot", list(pages.keys()))
STUFF_PAGES = {"Pitch Metric AVG Table", "Pitch Classification", "Break Plot - Stuff+", "Stuff+ Over Time"}

# Display selected plot
st.title(f"{selected_page}")
if candidate_models.enabled(candidate_models.LABEL_SWITCH) and selected_page in STUFF_PAGES:
    st.caption(candidate_models.STUFF_CREDIT)
try:
    pages[selected_page]()
except Exception as exc:  # thin or partial data: explain instead of a traceback
    st.warning(f"This view could not be drawn for the current selection ({type(exc).__name__}: {exc}).")
