# Data files in `numerics/data`

All files are NumPy archives (`numpy.load(path, allow_pickle=True)`). Row counts
and array shapes below were read from the files themselves.

## Central sweeps: `central_d*.npz`

Produced by `../fast_sweep.py` (basis convention of `../bases.py`, linear
programs of `../fast_tnr.py` with HiGHS tolerances 1e-10). Each file stores the
run parameters as a JSON string in `meta` (`json.loads(str(z["meta"]))`: seed,
dimension, number of random configurations `N`, mode, basis convention,
anchor-time count, time range, block size, code hash, row count).

| file | d | random configurations | anchor configurations | rows | mode |
|---|---|---|---|---|---|
| `central_d2.npz` | 2 | 20 000 | 540 | 20 540 | central |
| `central_d3.npz` | 3 | 100 000 | 720 | 100 720 | central |
| `central_d4.npz` | 4 | 20 000 | 900 | 20 900 | central |
| `central_d3_full.npz` | 3 | 100 000 | 720 | 100 720 | hierarchy (adds `TSR`, `TER_ppt`) |

`central_d3_full.npz` contains the same configurations as `central_d3.npz`
(identical `idx`, `rho`, `TNR_theta`, bit for bit) from a separate run with a
different block size; it therefore doubles as a reproducibility check.

The configuration with index `idx` depends only on `(seed, idx)` through
`numpy.random.default_rng([seed, idx])` (seed 20260916), so rows with the same
`idx` in different files of the same `d` are the same configuration.

Configuration ensemble:

* state: 35% pure (Haar), 25% rank 2 (Ginibre d x 2), 40% full rank (Ginibre d x d);
  labels `pure`, `mixed2`, `mixedfull`;
* channel: uniformly from `amp`, `phase`, `depol` (kappa = 1); d = 3 through
  `lib.py` (closed form, |2> is the ground state of `amp`), other d through
  `lib_dgen.py` (master equation, ground state |0>);
* time: log-uniform in [0.02, 6];
* anchors (indices >= N): the maximally mixed state I/d and the basis states
  |0>, ..., |d-1>, each at 60 random times for each of the three channels.

Arrays (all of length = rows, except `rho` and `meta`):

| array | type / shape | meaning |
|---|---|---|
| `idx` | int64 | configuration index (join key between files) |
| `label` | str | `pure`, `mixed2`, `mixedfull`, `I/d`, `\|k>` |
| `channel` | str | `amp`, `phase`, `depol` |
| `t` | float64 | channel time (kappa t) |
| `rho` | complex128, (rows, d, d) | input state rho_A |
| `TNR_fixed` | float64 | TNR in the fixed scheme: Alice and Bob measure in the eigenbasis of rho_A and its Fourier MUB |
| `TNR_theta` | float64 | TNR in the output-adapted scheme: Alice as above, Bob in the eigenbasis of Theta = E(rho_A - 1/d) and its Fourier MUB |
| `half_V_NSIT` | float64 | (1/2) V_NSIT = (1/2) \|\|sum_a E(Z_a rho Z_a) - sum_a E(F_a rho F_a)\|\|_1 on the rho-adapted pair (`lib.nsit_violation`) |
| `half_theta_norm` | float64 | (1/2) \|\|Theta\|\|_1 = (1/2) \|\|E(rho_A - 1/d)\|\|_1; equals `half_V_NSIT` to 2e-15 |
| `half_V_monitor` | float64 | (1/2) max_x \|\|sum_a E(Pi_{a\|x} rho Pi_{a\|x}) - E(rho)\|\|_1; equals `half_V_NSIT` to 2e-15 |
| `half_backaction_before` | float64 | (1/2) \|\|rho_A - 1/d\|\|_1 (back-action before the channel) |
| `purity` | float64 | tr rho^2 |
| `C_l1` | float64 | l1 coherence in the computational basis |
| `TSR` | float64 | (only `central_d3_full.npz`) temporal steering robustness (SDP on the assemblage); independent of Bob's basis |
| `TER_ppt` | float64 | (only `central_d3_full.npz`) TER^sep via PPT on the Choi state; depends on the channel only |
| `meta` | str (JSON), shape () | run parameters, see above |

Facts checked on these files:

* 0 <= TNR <= (d-1)/d and 0 <= (1/2) V_NSIT <= (d-1)/d.
* `TNR_theta >= half_V_NSIT` up to solver tolerance: smallest difference
  -2.4e-15 (d = 3), -1.2e-15 (d = 2), -7.7e-11 (d = 4); equality
  (|difference| < 1e-6) in 100% of the rows.
* `TNR_fixed < half_V_NSIT` in 66.1% (d = 3), 65.2% (d = 2), 63.4% (d = 4) of
  the rows.
* `half_V_NSIT <= half_backaction_before` in 100% of the rows.
* In `central_d3_full.npz`: `TSR >= TNR_theta` everywhere up to SDP tolerance
  (smallest difference -5.2e-8), equality in 87.4% of the rows;
  `TER_ppt < TSR` in 22.0% of the rows (`TER_ppt` is channel-only and does not
  majorise `TSR` pointwise).

## Monte-Carlo sweeps: `MC_d*.npz`

Produced by `../fast_sweep_published.py`. One row per configuration (state,
channel, time); `label`, `channel`, `t` as above, plus the columns listed in the
table. Shapes are `(rows,)` for every array.

| file | rows | arrays |
|---|---|---|
| `MC_d2_full_adapted.npz` | 1 000 180 | `label`, `channel`, `t`, `TER_ppt`, `TSR`, `TNR`, `V_NSIT`, `purity`, `C_l1` |
| `MC_d3_full_adapted.npz` | 1 000 720 | same as `MC_d2_full_adapted.npz` |
| `MC_d4_full_adapted.npz` | 1 000 180 | same as `MC_d2_full_adapted.npz` |
| `MC_d5_full_adapted.npz` | 56 300 | same as `MC_d2_full_adapted.npz` (array order differs) |
| `MC_d3_tnr_adapted.npz` | 1 000 720 | `label`, `channel`, `t`, `TNR`, `purity`, `C_l1` |
| `MC_d5_tnr_adapted.npz` | 100 180 | `label`, `channel`, `t`, `TNR`, `purity`, `C_l1` |
| `MC_d3_shortt.npz` | 200 720 | `label`, `channel`, `t`, `TNR`, `purity`, `C_l1` |

`TER_ppt`, `TSR`, `purity`, `C_l1` have the same meaning as in the central
sweeps; `V_NSIT` is the no-intervention monitor without the factor 1/2
(`half_V_monitor` = `V_NSIT`/2 in the central files). The basis convention of
these runs is described in the docstring of `../fast_sweep_published.py`.

## Resource-optimal edge: `edge_fdi.npz`

Produced by `../make_edge_fdi.py` (see its docstring for the construction and
the run command). d = 3. Eighty-one channel times (`[0]` followed by `linspace(0.001, 8, 80)`), all arrays of shape `(81,)`:

| array | meaning |
|---|---|
| `ts` | time grid |
| `T_amp`, `F_amp` | amplitude damping: maximum over the probe family of T = TNR, and the channel's device-independent fidelity F_DI |
| `T_phase`, `F_phase` | the same for phase damping |
| `T_depol`, `F_depol` | the same for depolarizing noise |

## Basis-rule comparison

`MC_d3_tnr_canonical.npz` holds the same 1 000 720 configurations as
`MC_d3_tnr_adapted.npz` (same seed, same columns), recomputed with
`fast_sweep_published.py --d 3 --mode tnr --N 1000000 --convention canonical`.
`conventions_d3.json` is the output of `compare_conventions.py` for this pair.
