"""Model channel definitions: names, order, and physical units.

The order of IN_CH/OUT_CH is load-bearing — it must match the order the
checkpoints were trained with. Do not reorder.
"""

PL_LEVS = [850, 500, 200]  # hPa

# Coarse (0.25 deg) input channels, surface (8): u10, v10, t2m, sp, ssrd, strd, tp, lsm.
SFC_CH = ["u10", "v10", "t2m", "sp", "ssrd", "strd", "tp", "lsm"]

# Coarse input channels, pressure-level, in the trained order: u/v/z/t/q at
# 850 and 500 hPa (interleaved by variable), then u/v/z/t/q at 200 hPa.
PL_CH = ["u850", "u500", "v850", "v500", "z850", "z500", "t850", "t500", "q850", "q500",
         "u200", "v200", "z200", "t200", "q200"]

# Surface specific humidity, derived from 2 m dewpoint and surface pressure.
Q_CH = ["q"]

IN_CH = SFC_CH + PL_CH + Q_CH  # 8 + 15 + 1 = 24
INVARIANT_CH = ["elev_mean", "lsm_mean"]  # 1/32 deg static fields

# High-resolution (1/32 deg, ~3.5 km) output channels (6). NOTE: "sp" in the
# OUTPUT is mean sea-level pressure; "sp" in the input is surface pressure.
OUT_CH = ["2t", "10u", "10v", "sp", "q", "tp"]

# Physical units. tp is stored internally as log10(1+mm/hr) for model I/O but
# converted back to mm/hr before being written to output files, so both the
# input and output tp are listed here in the natural unit a user sees.
UNITS = {
    "u10": "m/s", "v10": "m/s", "t2m": "K", "sp": "Pa", "ssrd": "W/m2", "strd": "W/m2",
    "tp": "mm/hr", "lsm": "0-1 (land fraction)", "q": "kg/kg",
    "2t": "K", "10u": "m/s", "10v": "m/s",
    "elev_mean": "m", "lsm_mean": "0-1 (land fraction)",
}
for _v in PL_CH:
    UNITS[_v] = {"u": "m/s", "v": "m/s", "z": "m2/s2", "t": "K", "q": "kg/kg"}[_v[0]]

# Output variable -> the coarse input channel of the same physical quantity.
# (The output "sp" is mean sea-level pressure; there is no input counterpart.)
INPUT_MATCH = {"2t": "t2m", "10u": "u10", "10v": "v10", "q": "q", "tp": "tp"}
