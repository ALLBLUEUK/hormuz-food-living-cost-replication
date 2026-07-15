# GLORIA shock-targeting indices (164 regions, 124 sectors). Generated 2026-06-17.
# energy oil26/gas27/refined64; HS31 fertilizer urea65/other_64 66/DAP67/other_65 68.
const GULF = [8, 20, 75, 76, 88, 118, 129, 133]
const GULF_CORE = [8, 75, 76, 88, 129, 133]
const GULF_EU = [20, 118]
const EU27 = [12, 15, 19, 42, 43, 44, 47, 53, 54, 56, 57, 65, 69, 71, 74, 79, 94, 95, 96, 103, 114, 125, 127, 130, 142, 143, 144]
const ASIA_ALL = [5, 8, 10, 13, 18, 20, 27, 28, 34, 60, 68, 72, 73, 75, 76, 78, 81, 82, 83, 85, 86, 87, 88, 89, 90, 93, 104, 105, 109, 116, 118, 119, 120, 123, 129, 133, 136, 145, 148, 149, 150, 158, 160]
const ROW = [1, 2, 3, 4, 6, 7, 9, 11, 14, 16, 17, 21, 22, 23, 24, 25, 26, 29, 30, 31, 32, 33, 35, 36, 37, 38, 39, 40, 41, 45, 46, 48, 49, 50, 51, 52, 55, 58, 59, 61, 62, 63, 64, 66, 67, 70, 77, 80, 84, 91, 92, 97, 98, 99, 100, 101, 102, 106, 107, 108, 110, 111, 112, 113, 115, 117, 121, 122, 124, 126, 128, 131, 132, 134, 135, 137, 138, 139, 140, 141, 146, 147, 151, 152, 153, 154, 155, 156, 157, 159, 161, 162, 163, 164]
const SRC_OTHER = [75, 78]
const SRC_LONG = [8, 76, 88, 129, 133]
const RESP_SHORT = [34, 44, 57, 59, 73, 82, 87, 157]
const RESP_ML = [34, 73, 82, 87, 157]
const ENERGY_SECTORS = [26, 27, 64]                          # oil, gas, refined petro
# fertilizer chain the Gulf ships through Hormuz: HS31 (urea65/other66/DAP67/other68)
# PLUS the split-out Gulf-dominated upstream inputs ammonia(70, HS28) + sulfur(38, HS25).
# These were excluded before by blindly following the paper's pre-split HS27+HS31 — wrong,
# since the whole point of splitting ammonia/sulfur was to shock them (Gulf 24.5%/47.2%).
const FERT_SECTORS   = [38, 65, 66, 67, 68, 70]
const CORE_ENERGY_FERT = [26, 27, 38, 64, 65, 66, 67, 68, 70]
