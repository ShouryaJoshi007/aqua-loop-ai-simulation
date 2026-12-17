
"""
AquaLoop AI — simplified 24-hour data-centre cooling simulation
Version 1.0

This is an illustrative, assumption-driven engineering model.
It is NOT a validated digital twin or measured data from a real facility.
All assumptions are exposed below so they can be replaced with measured data.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

SEED = 42
rng = np.random.default_rng(SEED)

# ----------------------------
# 1. Simulation configuration
# ----------------------------
DT_H = 5 / 60                 # five-minute interval in hours
STEPS_PER_DAY = 24 * 60 // 5
IT_RATED_KW = 100             # nominal IT capacity
STORAGE_CAP_KWH_TH = 250      # usable thermal-storage capacity
STORAGE_MAX_CHARGE_KW = 55
STORAGE_MAX_DISCHARGE_KW = 55
DRY_COOLER_RATED_KW = 130
SERVER_THERMAL_CAPACITY_KWH_PER_C = 18
GPU_TEMP_INITIAL_C = 32.0
GPU_TEMP_LIMIT_C = 85.0
BACKUP_CAPACITY_KW = 150

# Simplified water factors; must be replaced with site-specific engineering data.
EVAP_WATER_L_PER_KWH_TH = 1.8

# ----------------------------
# 2. Synthetic historical data
# ----------------------------
def make_day(day_number, rng):
    """Create a plausible synthetic workload and ambient-temperature profile."""
    rows = []
    daily_phase = rng.normal(0, 1.8)
    workload_phase = rng.normal(0, 0.08)
    for k in range(STEPS_PER_DAY):
        hour = k * 5 / 60

        # Outdoor temperature: cooler overnight, warmer afternoon.
        ambient = 28 + 9.0 * np.sin(2 * np.pi * (hour - 9) / 24) + daily_phase
        ambient += rng.normal(0, 0.45)

        # IT demand: variable daily cycle plus bounded random variation.
        utilisation = 0.75 + 0.35 * np.sin(2 * np.pi * (hour - 7) / 24)
        utilisation += workload_phase + rng.normal(0, 0.045)
        utilisation = np.clip(utilisation, 0.48, 1.12)
        it_kw = IT_RATED_KW * utilisation

        rows.append((day_number, hour, ambient, it_kw))
    return pd.DataFrame(rows, columns=["day", "hour", "ambient_c", "it_kw"])

history = pd.concat([make_day(d, rng) for d in range(30)], ignore_index=True)
test_day = make_day(30, rng).reset_index(drop=True)

# ----------------------------
# 3. Train one-hour-ahead ML predictor
# ----------------------------
def add_features(df):
    x = df.copy()
    x["hour_sin"] = np.sin(2 * np.pi * x["hour"] / 24)
    x["hour_cos"] = np.cos(2 * np.pi * x["hour"] / 24)
    x["load_lag_1"] = x["it_kw"].shift(1)
    x["load_lag_6"] = x["it_kw"].shift(6)
    x["load_mean_12"] = x["it_kw"].rolling(12).mean()
    x["ambient_lag_1"] = x["ambient_c"].shift(1)
    # Target: mean IT load over the next hour (12 five-minute steps).
    x["target_next_hour"] = x["it_kw"].shift(-1).rolling(12).mean().shift(-11)
    return x.dropna().reset_index(drop=True)

train_features = add_features(history)
feature_cols = [
    "hour_sin", "hour_cos", "ambient_c", "ambient_lag_1",
    "load_lag_1", "load_lag_6", "load_mean_12"
]
model = RandomForestRegressor(
    n_estimators=160, max_depth=12, min_samples_leaf=3,
    random_state=SEED, n_jobs=-1
)
model.fit(train_features[feature_cols], train_features["target_next_hour"])

# For the test day, build a rolling prediction using observed past load values.
def predict_next_hour_series(day_df, model):
    preds = []
    loads = list(day_df["it_kw"].values)
    amb = list(day_df["ambient_c"].values)
    for i in range(len(day_df)):
        if i < 12:
            preds.append(float(day_df.loc[i, "it_kw"]))
            continue
        hour = float(day_df.loc[i, "hour"])
        feat = pd.DataFrame([{
            "hour_sin": np.sin(2*np.pi*hour/24),
            "hour_cos": np.cos(2*np.pi*hour/24),
            "ambient_c": amb[i],
            "ambient_lag_1": amb[i-1],
            "load_lag_1": loads[i-1],
            "load_lag_6": loads[i-6],
            "load_mean_12": np.mean(loads[i-12:i])
        }])
        preds.append(float(model.predict(feat[feature_cols])[0]))
    return np.array(preds)

test_day["predicted_next_hour_kw"] = predict_next_hour_series(test_day, model)
valid = test_day.index >= 12
forecast_mae = mean_absolute_error(
    test_day.loc[valid, "it_kw"].rolling(12).mean().shift(-11).dropna(),
    test_day.loc[valid, "predicted_next_hour_kw"].iloc[:-11]
) if valid.sum() > 20 else np.nan

# ----------------------------
# 4. Engineering sub-models
# ----------------------------
def dry_cooler_capacity(ambient_c):
    """
    Simplified dry-cooler capacity curve.
    Capacity is full at or below 25 C and falls in a straight line to
    zero at 40 C. This is a modelling assumption, not a manufacturer
    performance curve.
    """
    fraction = np.clip((40.0 - ambient_c) / 15.0, 0.0, 1.0)
    return DRY_COOLER_RATED_KW * fraction

def baseline_cooling(it_kw, ambient_c):
    """Conventional evaporative cooling baseline."""
    cop = np.clip(5.0 - 0.055 * (ambient_c - 25.0), 2.7, 5.8)
    removed_kw = min(it_kw, BACKUP_CAPACITY_KW)
    cooling_electric_kw = removed_kw / cop + 1.5
    freshwater_l = removed_kw * DT_H * EVAP_WATER_L_PER_KWH_TH
    residual_kw = max(0.0, it_kw - removed_kw)
    return removed_kw, cooling_electric_kw, freshwater_l, 0.0, residual_kw

def simulate_hybrid(day_df, predictive=False):
    """
    B: fixed-rule hybrid cooling, freshwater evaporative backup.
    C: forecast-assisted hybrid cooling, reclaimed-water backup.

    Both use the same dry cooler and storage hardware. The predictive
    controller changes storage target/charging decisions using the
    Random Forest next-hour load forecast.

    Note: C uses a forecast plus simple threshold rules. It is not the
    full multi-objective model predictive controller described in the paper.
    """
    storage = 0.0
    gpu_temp = GPU_TEMP_INITIAL_C
    records = []

    for i, row in day_df.iterrows():
        it_kw = float(row["it_kw"])
        ambient = float(row["ambient_c"])
        forecast = float(row["predicted_next_hour_kw"])
        dry_cap = dry_cooler_capacity(ambient)

        # Heat rejected directly by the dry cooler to meet current IT load.
        dry_to_it = min(it_kw, dry_cap)
        deficit = max(0.0, it_kw - dry_to_it)
        surplus = max(0.0, dry_cap - it_kw)

        # Controller determines desired storage reserve.
        if predictive:
            # Reserve more storage when predicted demand is high.
            high_future_demand = forecast > 88.0 or ambient > 31.0
            target_soc = 0.98 if high_future_demand else 0.55
            charge_limit = STORAGE_MAX_CHARGE_KW
            discharge_limit = STORAGE_MAX_DISCHARGE_KW
        else:
            # Fixed rule: charge to 55% when spare dry-cooling capacity exists.
            target_soc = 0.55
            charge_limit = 28.0
            discharge_limit = 40.0

        target_energy = target_soc * STORAGE_CAP_KWH_TH

        # If current cooling is short, discharge storage.
        storage_discharge_kw = 0.0
        if deficit > 0:
            storage_discharge_kw = min(
                deficit, discharge_limit, storage / DT_H
            )
            storage -= storage_discharge_kw * DT_H
        remaining = max(0.0, deficit - storage_discharge_kw)

        # Use backup cooling for any remaining deficit.
        backup_kw = min(remaining, BACKUP_CAPACITY_KW)
        unmet_kw = max(0.0, remaining - backup_kw)

        # Charge storage only from dry-cooler capacity left after current load.
        storage_charge_kw = 0.0
        if surplus > 0 and storage < target_energy:
            storage_charge_kw = min(
                surplus,
                charge_limit,
                (target_energy - storage) / DT_H
            )
            storage += storage_charge_kw * DT_H

        # Fan/pump power approximations, stated as explicit assumptions.
        fan_kw = 0.018 * (dry_to_it + storage_charge_kw)
        pump_kw = 1.2 + 0.012 * it_kw
        backup_electric_kw = backup_kw / 4.0  # assumed backup COP = 4
        cooling_electric_kw = fan_kw + pump_kw + backup_electric_kw

        # B consumes freshwater for backup; C uses reclaimed water.
        # This is an assumption, so C shows zero freshwater by construction.
        backup_water_l = backup_kw * DT_H * EVAP_WATER_L_PER_KWH_TH
        if predictive:
            freshwater_l, reclaimed_l = 0.0, backup_water_l
        else:
            freshwater_l, reclaimed_l = backup_water_l, 0.0

        # First-order server thermal response. The target GPU temperature
        # depends on the coolant supply temperature, which rises with outdoor
        # temperature and falls with stored and back-up cooling.
        storage_fraction = storage / STORAGE_CAP_KWH_TH
        backup_fraction = backup_kw / max(deficit, 1e-6) if deficit > 0 else 0.0
        coolant_supply_c = ambient + 5.0 - 5.0 * storage_fraction - 6.0 * backup_fraction
        target_gpu_temp = coolant_supply_c + 0.38 * it_kw
        gpu_temp += 0.35 * (target_gpu_temp - gpu_temp)
        gpu_temp = max(20.0, gpu_temp)

        records.append({
            "it_kw": it_kw,
            "ambient_c": ambient,
            "dry_capacity_kw": dry_cap,
            "storage_kwh_th": storage,
            "storage_charge_kw": storage_charge_kw,
            "storage_discharge_kw": storage_discharge_kw,
            "backup_kw": backup_kw,
            "unmet_cooling_kw": unmet_kw,
            "gpu_temp_c": gpu_temp,
            "cooling_electric_kw": cooling_electric_kw,
            "freshwater_l": freshwater_l,
            "reclaimed_water_l": reclaimed_l
        })

    return pd.DataFrame(records)

# Run all three configurations on the same test-day workload/weather.
A_rows = []
for _, row in test_day.iterrows():
    removed, elec, fresh, reclaimed, residual = baseline_cooling(
        float(row["it_kw"]), float(row["ambient_c"])
    )
    A_rows.append({
        "it_kw": row["it_kw"],
        "ambient_c": row["ambient_c"],
        # Simplified: A uses a fixed relationship with IT load, not the coolant
        # model used in B and C, so A is not directly comparable on temperature.
        "gpu_temp_c": 18.0 + 0.38 * float(row["it_kw"]),
        "cooling_electric_kw": elec,
        "freshwater_l": fresh,
        "reclaimed_water_l": reclaimed,
        "storage_kwh_th": 0.0,
        "unmet_cooling_kw": residual
    })
A = pd.DataFrame(A_rows)
B = simulate_hybrid(test_day, predictive=False)
C = simulate_hybrid(test_day, predictive=True)

# ----------------------------
# 5. Summary metrics
# ----------------------------
def summarize(name, df):
    return {
        "Configuration": name,
        "Freshwater_L_day": df["freshwater_l"].sum(),
        "Reclaimed_water_L_day": df["reclaimed_water_l"].sum(),
        "Cooling_electricity_kWh_day": df["cooling_electric_kw"].sum() * DT_H,
        "Maximum_GPU_temperature_C": df["gpu_temp_c"].max(),
        "Minutes_above_85C": int((df["gpu_temp_c"] > GPU_TEMP_LIMIT_C).sum() * 5),
        "Unmet_cooling_kWh_th": df["unmet_cooling_kw"].sum() * DT_H,
        "Peak_storage_kWh_th": df["storage_kwh_th"].max()
    }

summary = pd.DataFrame([
    summarize("A — Conventional evaporative", A),
    summarize("B — Hybrid fixed-rule", B),
    summarize("C — AquaLoop predictive", C)
])

# Add freshwater reduction relative to conventional baseline.
baseline_water = summary.loc[0, "Freshwater_L_day"]
summary["Freshwater_reduction_vs_A_pct"] = (
    (baseline_water - summary["Freshwater_L_day"]) / baseline_water * 100
)

# ----------------------------
# 6. Export time-series and summary
# ----------------------------
time = np.arange(STEPS_PER_DAY) * 5 / 60
combined = pd.DataFrame({
    "hour": time,
    "it_kw": test_day["it_kw"],
    "ambient_c": test_day["ambient_c"],
    "predicted_next_hour_kw": test_day["predicted_next_hour_kw"],
    "A_gpu_temp_c": A["gpu_temp_c"],
    "B_gpu_temp_c": B["gpu_temp_c"],
    "C_gpu_temp_c": C["gpu_temp_c"],
    "A_freshwater_l_per_step": A["freshwater_l"],
    "B_freshwater_l_per_step": B["freshwater_l"],
    "C_freshwater_l_per_step": C["freshwater_l"],
    "B_storage_kwh_th": B["storage_kwh_th"],
    "C_storage_kwh_th": C["storage_kwh_th"],
    "B_cooling_electric_kw": B["cooling_electric_kw"],
    "C_cooling_electric_kw": C["cooling_electric_kw"]
})

# Save CSVs in the current working directory.
summary.to_csv("aqualoop_summary.csv", index=False)
combined.to_csv("aqualoop_timeseries.csv", index=False)

# ----------------------------
# 7. Create research figures
# ----------------------------
plt.figure(figsize=(10, 5))
plt.plot(time, test_day["ambient_c"], label="Outdoor temperature (°C)")
plt.plot(time, test_day["it_kw"], label="IT heat load (kW)")
plt.xlabel("Hour of day")
plt.ylabel("Temperature / Power")
plt.title("Simulated environmental conditions and IT workload")
plt.legend()
plt.tight_layout()
plt.savefig("figure1_workload_weather.png", dpi=180)
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(time, A["gpu_temp_c"], label="A — Conventional")
plt.plot(time, B["gpu_temp_c"], label="B — Hybrid fixed-rule")
plt.plot(time, C["gpu_temp_c"], label="C — AquaLoop predictive")
plt.axhline(GPU_TEMP_LIMIT_C, linestyle="--", label="Illustrative 85°C limit")
plt.xlabel("Hour of day")
plt.ylabel("Modelled GPU temperature (°C)")
plt.title("GPU temperature comparison")
plt.legend()
plt.tight_layout()
plt.savefig("figure2_gpu_temperature.png", dpi=180)
plt.show()

plt.figure(figsize=(8, 5))
plt.bar(summary["Configuration"], summary["Freshwater_L_day"])
plt.ylabel("Freshwater consumption (L/day)")
plt.title("Daily freshwater consumption by configuration")
plt.xticks(rotation=12, ha="right")
plt.tight_layout()
plt.savefig("figure3_freshwater.png", dpi=180)
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(time, B["storage_kwh_th"], label="B — Fixed-rule storage")
plt.plot(time, C["storage_kwh_th"], label="C — Predictive storage")
plt.xlabel("Hour of day")
plt.ylabel("Stored thermal capacity (kWh-th)")
plt.title("Thermal-storage state of charge")
plt.legend()
plt.tight_layout()
plt.savefig("figure4_storage.png", dpi=180)
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(time, A["cooling_electric_kw"], label="A — Conventional")
plt.plot(time, B["cooling_electric_kw"], label="B — Hybrid fixed-rule")
plt.plot(time, C["cooling_electric_kw"], label="C — AquaLoop predictive")
plt.xlabel("Hour of day")
plt.ylabel("Cooling electrical demand (kW)")
plt.title("Cooling-system electrical demand")
plt.legend()
plt.tight_layout()
plt.savefig("figure5_cooling_electricity.png", dpi=180)
plt.show()

print("\nFORECAST MODEL MAE (approximate one-hour-ahead load prediction):", round(forecast_mae, 2), "kW")
print("\nSUMMARY RESULTS")
print(summary.round(2).to_string(index=False))
