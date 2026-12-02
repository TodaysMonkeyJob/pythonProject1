# Type-2 corridor on the V2 hierarchy (V2-6 / TOD-62, extension)

`corridor: it2` in `config/fuzzy/v2/hierarchy.yaml` (shipped: off — the article's result is type-1). Every input term becomes an interval type-2 set with its sloped edges moved by ±δ of the input (TOD-45 construction), a rule fires in [min of the lower memberships, min of the upper ones], Karnik–Mendel centre-of-sets type reduction gives [y_l, y_r]; a node fed by a lower node takes half the lower corridor as its δ. δ comes from the sensor accuracy (an unmeasured error is 0, never invented).

Inputs: x_as = 0.05, d_as = 0.0, x_ir = 0.4, d_ir = 0.1, x_pm25 = 0.1, d_pm25 = 0.0

δ: x_ir ± 0.04, x_pm25 ± 0.012

| Node | Value | Term | Corridor [y_l, y_r] | Width | Widened by |
| -- | -- | -- | -- | -- | -- |
| r_as | 0.1922 | M | [0.1922, 0.1922] | 0 | — |
| r_ir | 0.524 | H | [0.4852, 0.5645] | 0.0793 | C_g / C_g^cr (δ 0.04) |
| r_pm25 | 0.2678 | M | [0.2559, 0.2796] | 0.0238 | C_g / C_g^cr (δ 0.012) |
| r1 | 0.6077 | H | [0.5681, 0.6566] | 0.0885 | R_AS АБО R_IR (δ 0.0397), R_PM2.5 (δ 0.0177) |
